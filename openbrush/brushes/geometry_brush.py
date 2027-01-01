"""Port of Assets/Scripts/Brushes/GeometryBrush.cs.

GeometryBrush implements the knot-based deferred geometry builder shared by
Flat/Thick/Tube/Spray/MidpointSpray/Particles brushes.  A few Unity-only
interaction points are made explicit and deterministic here:

* ``m_CurrentSketchTimeSeconds`` is the settable stand-in for
  ``App.Instance.CurrentSketchTime`` (default 0.0).  Unless ``SetSketchTime``
  has been called explicitly, ``Pointer`` replay updates it from each
  replayed control point's ``m_TimestampMs``.
* ``m_DecayDeltaTime`` is the settable stand-in for Unity's ``Time.deltaTime``
  used by preview decay (default one deterministic 60 Hz frame).
* ``m_ForceDeterministicBirthTimeForExport`` defaults to True, matching the
  export configuration in OPENBRUSH; birth timestamps for Midpoint/particles
  are 0.0 unless disabled, in which case they are derived from the knot
  timestamp via ``SketchTimeToLevelLoadTime``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..geometry_pool import GeometryPool, MeshData, VertexLayout
from ..math3d import Color32, Quat, TrTransform, Vec2, Vec3, Vec4
from ..stroke import ControlPoint
from .base import BaseBrushScript, METERS_TO_UNITS


@dataclass
class Knot:
    """Value-type port of GeometryBrush.Knot (copy explicitly when duplicating)."""

    point: ControlPoint = field(default_factory=ControlPoint)
    smoothedPos: Vec3 = field(default_factory=lambda: Vec3.zero)
    smoothedPressure: float = 0.0
    length: float = 0.0
    qFrame: Quat = field(default_factory=lambda: Quat(0.0, 0.0, 0.0, 0.0))
    nRight: Vec3 = field(default_factory=lambda: Vec3.zero)
    nSurface: Vec3 = field(default_factory=lambda: Vec3.zero)
    iTri: int = 0
    iVert: int = 0
    nTri: int = 0
    nVert: int = 0
    startsGeometry: bool = False
    endsGeometry: bool = False

    @property
    def HasGeometry(self) -> bool:
        return self.nVert > 0

    @property
    def Frame(self) -> Optional[Quat]:
        return self.qFrame if self.HasGeometry else None

    def copy(self) -> "Knot":
        return Knot(
            point=self.point.copy(),
            smoothedPos=self.smoothedPos,
            smoothedPressure=self.smoothedPressure,
            length=self.length,
            qFrame=self.qFrame,
            nRight=self.nRight,
            nSurface=self.nSurface,
            iTri=self.iTri,
            iVert=self.iVert,
            nTri=self.nTri,
            nVert=self.nVert,
            startsGeometry=self.startsGeometry,
            endsGeometry=self.endsGeometry,
        )


class GeometryBrush(BaseBrushScript):
    """Base class for knot-based geometry brushes."""

    # Distance for pressure to lerp to ~90% of its instantaneous value (meters).
    kPressureSmoothWindowMeters_PS = 0.20

    def __init__(
        self,
        b_can_batch: bool,
        upper_bound_verts_per_knot: int,
        b_double_sided: bool,
        b_smooth_positions: bool = True,
    ):
        super().__init__(b_can_batch=b_can_batch)
        self.m_bDoubleSided = bool(b_double_sided)
        self.NS = 2 if b_double_sided else 1
        self.m_UpperBoundVertsPerKnot = self.NS * int(upper_bound_verts_per_knot)
        self.m_knots: List[Knot] = []
        self.m_SoftVertexLimit = 9000
        self.m_bSmoothPositions = bool(b_smooth_positions)
        self.m_bM11Compatibility = False
        self.m_geometry: Optional[GeometryPool] = None
        self.m_CachedNumVerts = 0
        self.m_CachedNumTris = 0
        self.m_FirstChangedControlPoint: Optional[int] = None
        self.mesh_data: Optional[MeshData] = None

        # Deterministic Unity-environment stand-ins (see module docstring).
        self.m_CurrentSketchTimeSeconds: float = 0.0
        self.m_DecayDeltaTime: float = 1.0 / 60.0
        self.m_ForceDeterministicBirthTimeForExport: bool = True
        self.m_SketchStartTimeSeconds: float = 0.0
        self._sketch_time_explicit: bool = False

    # ------------------------------------------------------------------
    # Deterministic clock helpers
    # ------------------------------------------------------------------
    def SetSketchTime(self, seconds: float):
        self.m_CurrentSketchTimeSeconds = float(seconds)
        self._sketch_time_explicit = True

    set_sketch_time = SetSketchTime

    def SketchTimeToLevelLoadTime(self, sketch_time_seconds: float) -> float:
        return float(sketch_time_seconds) - self.m_SketchStartTimeSeconds

    sketch_time_to_level_load_time = SketchTimeToLevelLoadTime

    def GetKnotCreationTimeSinceLevelLoad(self, knot: Knot) -> float:
        if self.m_ForceDeterministicBirthTimeForExport:
            return 0.0
        return float(
            self.SketchTimeToLevelLoadTime(knot.point.m_TimestampMs * 0.001)
        )

    get_knot_creation_time_since_level_load = GetKnotCreationTimeSinceLevelLoad

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def NumVerts(self) -> int:
        if self.m_geometry is not None:
            return self.m_geometry.NumVerts
        return self.m_CachedNumVerts

    @NumVerts.setter
    def NumVerts(self, value: int):
        if self.m_geometry is not None:
            self.m_geometry.NumVerts = value
        else:
            self.m_CachedNumVerts = int(value)

    @property
    def NumTris(self) -> int:
        if self.m_geometry is not None:
            return self.m_geometry.NumTriIndices
        return self.m_CachedNumTris

    @NumTris.setter
    def NumTris(self, value: int):
        if self.m_geometry is not None:
            self.m_geometry.NumTriIndices = value
        else:
            self.m_CachedNumTris = int(value)

    # ------------------------------------------------------------------
    # Knot invariants / decay helpers
    # ------------------------------------------------------------------
    def CheckKnotInvariants(self):
        if len(self.m_knots) == 0:
            raise AssertionError("Invariant 0")
        k0 = self.m_knots[0]
        if not (k0.iTri == 0 and k0.iVert == 0):
            raise AssertionError("Invariant 0")
        if not (k0.nTri == 0 and k0.nVert == 0):
            raise AssertionError("Invariant 0b")
        for i in range(1, len(self.m_knots)):
            prev = self.m_knots[i - 1]
            cur = self.m_knots[i]
            if not (prev.iTri <= cur.iTri):
                raise AssertionError(f"starts before prev at {i}")
            if not (cur.iTri <= prev.iTri + prev.nTri):
                raise AssertionError(f"non-contiguous at {i}")
            if not (cur.iTri + cur.nTri >= prev.iTri + prev.nTri):
                raise AssertionError(f"shorten at {i}")
            if not (prev.iVert <= cur.iVert):
                raise AssertionError(f"starts before prev at {i}")
            if not (cur.iVert <= prev.iVert + prev.nVert):
                raise AssertionError(f"non-contiguous at {i}")
            if not (cur.iVert + cur.nVert >= prev.iVert + prev.nVert):
                raise AssertionError(f"shorten at {i}")

    check_knot_invariants = CheckKnotInvariants

    def RemoveInitialKnots(self, knotsToShift: int):
        if knotsToShift == 0:
            return
        del self.m_knots[:knotsToShift]
        if self.m_FirstChangedControlPoint is not None:
            self.m_FirstChangedControlPoint = max(
                self.m_FirstChangedControlPoint - knotsToShift, 1
            )

        k0 = self.m_knots[0]
        vertShift = k0.iVert + k0.nVert
        triShift = k0.iTri + k0.nTri
        k0.iVert = 0
        k0.nVert = 0
        k0.iTri = 0
        k0.nTri = 0
        self.m_knots[0] = k0
        for k in range(1, len(self.m_knots)):
            dupe = self.m_knots[k].copy()
            dupe.iVert = self.m_knots[k].iVert - vertShift
            dupe.iTri = self.m_knots[k].iTri - triShift
            self.m_knots[k] = dupe
        self.CheckKnotInvariants()
        self.m_geometry.shift_forward(vertShift, triShift)

    remove_initial_knots = RemoveInitialKnots

    # ------------------------------------------------------------------
    # GeometryBrush API
    # ------------------------------------------------------------------
    def ControlPointsChanged(self, iKnot: int):
        raise NotImplementedError

    def DistanceFromKnot(self, knotIndex: int, pos: Vec3) -> float:
        return (pos - self.m_knots[knotIndex].point.m_Pos).magnitude

    distance_from_knot = DistanceFromKnot

    # ------------------------------------------------------------------
    # BaseBrushScript override API
    # ------------------------------------------------------------------
    def AlwaysRebuildPreviewBrush(self) -> bool:
        return True

    def GetNumUsedVerts(self) -> int:
        return self.NumVerts

    get_num_used_verts = GetNumUsedVerts

    def IsOutOfVerts(self) -> bool:
        LAST_VALID_INDEX = 0xFFFE
        return (
            (self.GetNumUsedVerts() + self.m_UpperBoundVertsPerKnot) - 1
            > LAST_VALID_INDEX
        )

    is_out_of_verts = IsOutOfVerts

    def ShouldCurrentLineEnd(self) -> bool:
        return self.IsOutOfVerts() or self.NumVerts > self.m_SoftVertexLimit

    def ShouldDiscard(self) -> bool:
        return self.GetNumUsedVerts() <= 0

    should_discard = ShouldDiscard

    def ResetBrushForPreview(self, localPointerXf: TrTransform):
        super().ResetBrushForPreview(localPointerXf)
        self.m_knots.clear()
        pos = localPointerXf.translation
        ori = localPointerXf.rotation
        knot = Knot(
            point=ControlPoint(
                m_Pos=pos, m_Orient=ori, m_Pressure=1.0, m_TimestampMs=0
            ),
            length=0.0,
            smoothedPos=pos,
        )
        self.m_knots.append(knot)
        self.m_knots.append(knot.copy())

    reset_brush_for_preview = ResetBrushForPreview

    def SetDoubleSided(self, desc) -> None:
        if desc.m_RenderBackfaces and not self.m_bDoubleSided:
            self.m_bDoubleSided = True
            self.NS *= 2
            self.m_UpperBoundVertsPerKnot *= 2
        elif (not desc.m_RenderBackfaces) and self.m_bDoubleSided:
            self.m_bDoubleSided = False
            self.NS //= 2
            self.m_UpperBoundVertsPerKnot //= 2

    set_double_sided = SetDoubleSided

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_bM11Compatibility = bool(desc.m_M11Compatibility)
        self.m_geometry = GeometryPool.allocate()

        self.m_knots.clear()
        pos = localPointerXf.translation
        ori = localPointerXf.rotation
        knot = Knot(
            point=ControlPoint(
                m_Pos=pos, m_Orient=ori, m_Pressure=1.0, m_TimestampMs=0
            ),
            length=0.0,
            smoothedPos=pos,
        )
        self.m_knots.append(knot)
        self.m_knots.append(knot.copy())

    init_brush = InitBrush

    def DebugGetGeometry(self):
        geom = self.m_geometry
        nVerts = geom.NumVerts
        if geom.Layout.texcoord0.size == 2:
            uv0s = geom.m_Texcoord0.v2
        else:
            uv0s = None
        return (geom.m_Vertices, nVerts, uv0s, geom.m_Tris, geom.NumTriIndices)

    debug_get_geometry = DebugGetGeometry

    def FinalizeSolitaryBrush(self):
        mesh = self.m_geometry.to_mesh_data()
        self.m_CachedNumVerts = self.m_geometry.NumVerts
        self.m_CachedNumTris = self.m_geometry.NumTriIndices
        GeometryPool.free(self.m_geometry)
        self.m_geometry = None
        self.mesh_data = mesh
        return mesh

    finalize_solitary_brush = FinalizeSolitaryBrush

    def _flush_pending_control_points(self) -> bool:
        if self.m_geometry is None or not self.m_geometry.verify_sizes():
            return False
        if self.m_FirstChangedControlPoint is not None:
            self.ControlPointsChanged(self.m_FirstChangedControlPoint)
            self.m_FirstChangedControlPoint = None
        return True

    def ApplyChangesToVisuals(self):
        if not self._flush_pending_control_points():
            return
        self.mesh_data = self.m_geometry.to_mesh_data()

    apply_changes_to_visuals = ApplyChangesToVisuals

    def UpdatePositionImpl(self, pos: Vec3, ori: Quat, pressure: float) -> bool:
        assert len(self.m_knots) >= 2
        iUpdate = len(self.m_knots) - 1
        updated = self.m_knots[iUpdate]
        updated.point.m_Pos = pos
        updated.point.m_Orient = ori
        updated.point.m_Pressure = pressure
        updated.point.m_TimestampMs = max(
            0, int(self.m_CurrentSketchTimeSeconds * 1000.0)
        )
        updated.smoothedPos = pos
        if iUpdate < 2:
            initialPressure = (
                0.0 if (self.m_bM11Compatibility or self.m_PreviewMode) else pressure
            )
            initialKnot = self.m_knots[0]
            initialKnot.point.m_Pressure = initialPressure
            initialKnot.smoothedPressure = initialPressure
            self.m_knots[0] = initialKnot
        elif self.m_bSmoothPositions:
            middle = self.m_knots[iUpdate - 1]
            v0 = self.m_knots[iUpdate - 2].point.m_Pos
            v1 = middle.point.m_Pos
            v2 = pos
            middle.smoothedPos = (v0 + 2.0 * v1 + v2) / 4.0
            self.m_knots[iUpdate - 1] = middle
        if self.m_bSmoothPositions:
            self.ApplySmoothing(self.m_knots[iUpdate - 1], updated)
        else:
            updated.smoothedPressure = updated.point.m_Pressure
        self.m_knots[iUpdate] = updated

        if self.m_FirstChangedControlPoint is not None:
            self.m_FirstChangedControlPoint = min(
                self.m_FirstChangedControlPoint, iUpdate
            )
        else:
            self.m_FirstChangedControlPoint = iUpdate

        lastLength = self.DistanceFromKnot(iUpdate - 1, updated.point.m_Pos)
        keep = lastLength > self.GetSpawnInterval(updated.smoothedPressure)
        if keep:
            dupe = updated.copy()
            dupe.iVert = updated.iVert + updated.nVert
            dupe.nVert = 0
            dupe.iTri = updated.iTri + updated.nTri
            dupe.nTri = 0
            self.m_knots.append(dupe)
        return keep

    update_position_impl = UpdatePositionImpl

    # ------------------------------------------------------------------
    # Geometry-creation helpers
    # ------------------------------------------------------------------
    def SetTri(self, iTri: int, iVert: int, tp: int, vp0: int, vp1: int, vp2: int):
        tris = self.m_geometry.m_Tris
        i = (iTri + tp * self.NS) * 3
        tris[i] = iVert + vp0 * self.NS
        tris[i + 1] = iVert + vp1 * self.NS
        tris[i + 2] = iVert + vp2 * self.NS
        if self.m_bDoubleSided:
            tris[i + 3] = iVert + vp2 * self.NS + 1
            tris[i + 4] = iVert + vp1 * self.NS + 1
            tris[i + 5] = iVert + vp0 * self.NS + 1

    set_tri = SetTri

    def SetVert(
        self,
        iVert: int,
        vp: int,
        v: Vec3,
        n: Vec3,
        c: Color32,
        alpha: float,
    ):
        alpha_byte = int(alpha * 255.0)
        if alpha_byte < 0:
            alpha_byte = 0
        elif alpha_byte > 255:
            alpha_byte = 255
        col = c if alpha_byte == c.a else Color32(c.r, c.g, c.b, alpha_byte)
        i = iVert + vp * self.NS
        geom = self.m_geometry
        geom.m_Vertices[i] = v
        geom.m_Normals[i] = n
        geom.m_Colors[i] = col
        if self.m_bDoubleSided:
            geom.m_Vertices[i + 1] = v
            geom.m_Normals[i + 1] = -n
            geom.m_Colors[i + 1] = col

    set_vert = SetVert

    def SetUv0(self, iVert: int, vp: int, data):
        i = iVert + vp * self.NS
        txc = self.m_geometry.m_Texcoord0
        if isinstance(data, Vec4):
            txc.v4[i] = data
            if self.m_bDoubleSided:
                txc.v4[i + 1] = data
        else:
            txc.v2[i] = data
            if self.m_bDoubleSided:
                txc.v2[i + 1] = data

    set_uv0 = SetUv0

    def SetUv1(self, iVert: int, vp: int, data):
        i = iVert + vp * self.NS
        txc = self.m_geometry.m_Texcoord1
        if isinstance(data, Vec4):
            txc.v4[i] = data
            if self.m_bDoubleSided:
                txc.v4[i + 1] = data
        else:
            txc.v3[i] = data
            if self.m_bDoubleSided:
                txc.v3[i + 1] = data

    set_uv1 = SetUv1

    def SetTangent(self, iVert: int, vp: int, tangent: Vec3, w: float = 1.0):
        i = iVert + vp * self.NS
        geom = self.m_geometry
        normal = geom.m_Normals[i]
        dot = tangent.x * normal.x + tangent.y * normal.y + tangent.z * normal.z
        ox = tangent.x - dot * normal.x
        oy = tangent.y - dot * normal.y
        oz = tangent.z - dot * normal.z
        m = math.sqrt(ox * ox + oy * oy + oz * oz)
        if m > 1e-5:
            ox /= m
            oy /= m
            oz /= m
        else:
            ox = oy = oz = 0.0
        geom.m_Tangents[i] = Vec4(ox, oy, oz, w)
        if self.m_bDoubleSided:
            geom.m_Tangents[i + 1] = Vec4(ox, oy, oz, -w)

    set_tangent = SetTangent

    def ResizeGeometry(self):
        k = self.m_knots[-1]
        nVerts = k.iVert + k.nVert
        self.m_geometry.NumVerts = nVerts
        nTris = k.iTri + k.nTri
        self.m_geometry.NumTriIndices = nTris * 3

    resize_geometry = ResizeGeometry

    def BruteForceRecomputeTangents(self, iKnot0: int, uvs: List[Vec2]):
        geom = self.m_geometry
        iTriIndex = self.m_knots[iKnot0].iTri * 3
        while iTriIndex < geom.NumTriIndices:
            iv0 = geom.m_Tris[iTriIndex]
            iv1 = geom.m_Tris[iTriIndex + 1]
            iv2 = geom.m_Tris[iTriIndex + 2]
            vS, vT = self.ComputeST(geom.m_Vertices, uvs, 0, iv0, iv1, iv2)
            self.SetTangent(0, iv0, vS)
            self.SetTangent(0, iv1, vS)
            self.SetTangent(0, iv2, vS)
            iTriIndex += 3

    brute_force_recompute_tangents = BruteForceRecomputeTangents

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------
    def ApplySmoothing(self, prev: Knot, next_knot: Knot):
        distance = Vec3.distance(prev.point.m_Pos, next_knot.point.m_Pos)
        pressure_smooth_window = (
            0.1 if self.m_bM11Compatibility else self.kPressureSmoothWindowMeters_PS
        )
        window = (
            pressure_smooth_window * METERS_TO_UNITS * self.POINTER_TO_LOCAL
        )
        k = math.pow(0.1, distance / window)
        next_knot.smoothedPressure = (
            k * prev.smoothedPressure
            + (1.0 - k) * next_knot.point.m_Pressure
        )

    apply_smoothing = ApplySmoothing


__all__ = ["Knot", "GeometryBrush"]
