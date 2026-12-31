"""Port of Assets/Scripts/Brushes/SliceBrush.cs."""

from __future__ import annotations

from ..geometry_pool import Semantic, TexcoordInfo, VertexLayout
from ..math3d import Color32, Quat, TrTransform, Vec3, compute_minimal_rotation_frame
from .base import METERS_TO_UNITS, UNITS_TO_METERS
from .geometry_brush import GeometryBrush, Knot


class SliceBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/SliceBrush.cs.

    Each control point emits a quad whose normal is the direction of motion,
    with U, V in [0, 1] and W storing stroke length in meters.
    """

    PREFAB_CLASS = "SliceBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/SliceBrush.cs"

    kMinimumMove_PS = 5e-4 * METERS_TO_UNITS
    kVertsInQuad = 4
    kSolidMinLengthMeters_PS = 0.0001
    kSolidAspectRatio = 0.2

    def __init__(self):
        # C# passes upperBoundVertsPerKnot: kVertsInQuad * 2, bDoubleSided: true
        # (effective upper bound = 16), yet its AppendVert/AppendTri emit
        # single-sided 4-vert/2-tri quads directly. Use b_double_sided=False
        # with upper_bound_verts_per_knot=16 to match both invariants.
        super().__init__(
            b_can_batch=True,
            upper_bound_verts_per_knot=self.kVertsInQuad * 2 * 2,
            b_double_sided=False,
        )
        self._opaque_color_cache = None

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_geometry.Layout = self.GetVertexLayout(desc)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            texcoord0=TexcoordInfo(3, Semantic.Unspecified),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            self.kSolidMinLengthMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
            + self.PressuredSize(pressure01) * self.kSolidAspectRatio
        )

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        start = iKnot0 - 1 if self.m_knots[iKnot0 - 1].HasGeometry else iKnot0
        self.OnChanged_FrameKnots(start)
        self.OnChanged_MakeGeometry(start)
        self.ResizeGeometry()

    control_points_changed = ControlPointsChanged

    def OnChanged_FrameKnots(self, iKnot0: int) -> None:
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            shouldBreak = False
            vMove = cur.point.m_Pos - prev.point.m_Pos
            cur.length = vMove.magnitude

            if cur.length < self.kMinimumMove_PS * self.POINTER_TO_LOCAL:
                shouldBreak = True
            else:
                nTangent = vMove / cur.length
                if prev.HasGeometry:
                    cur.qFrame = compute_minimal_rotation_frame(
                        nTangent, prev.qFrame, cur.point.m_Orient
                    )
                else:
                    _nRight, nUp = self.ComputeSurfaceFrameNew(
                        Vec3.zero, nTangent, cur.point.m_Orient
                    )
                    cur.qFrame = Quat.look_rotation(nTangent, nUp)

            if shouldBreak:
                cur.qFrame = Quat(0.0, 0.0, 0.0, 0.0)

            cur.nTri = cur.nVert = 0 if shouldBreak else 1
            self.m_knots[iKnot] = cur
            prev = cur

    def OnChanged_MakeGeometry(self, iKnot0: int) -> None:
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            cur.iTri = prev.iTri + prev.nTri
            cur.iVert = prev.iVert + prev.nVert

            if cur.HasGeometry:
                cur.nVert = 0
                cur.nTri = 0

                rt = cur.qFrame * Vec3.right
                up = cur.qFrame * Vec3.up
                fwd = cur.qFrame * Vec3.forward

                isStart = not prev.HasGeometry
                if isStart:
                    halfSize = self.PressuredSize(prev.smoothedPressure) * 0.5
                    w0 = 0.0
                    self.MakeQuad(cur, prev.point.m_Pos, halfSize, up, rt, fwd, w0)
                else:
                    cur.iVert -= 4
                    cur.nVert += 4
                    w0 = self.m_geometry.m_Texcoord0.v3[cur.iVert].z

                halfSize = self.PressuredSize(cur.smoothedPressure) * 0.5
                w1 = w0 + cur.length * UNITS_TO_METERS
                self.MakeQuad(cur, cur.point.m_Pos, halfSize, up, rt, fwd, w1)

            self.m_knots[iKnot] = cur
            prev = cur

    def MakeQuad(
        self,
        k: Knot,
        center: Vec3,
        halfSize: float,
        up: Vec3,
        rt: Vec3,
        fwd: Vec3,
        w: float,
    ) -> None:
        up = up * halfSize
        rt = rt * halfSize
        self.AppendVert(k, center - rt - up, fwd, rt, 0.0, 0.0, w)
        self.AppendVert(k, center - rt + up, fwd, rt, 0.0, 1.0, w)
        self.AppendVert(k, center + rt + up, fwd, rt, 1.0, 1.0, w)
        self.AppendVert(k, center + rt - up, fwd, rt, 1.0, 0.0, w)
        self.AppendTri(k, 0, 1, 2)
        self.AppendTri(k, 2, 3, 0)

    def AppendVert(
        self,
        k: Knot,
        pos: Vec3,
        n: Vec3,
        tan: Vec3,
        u: float,
        v: float,
        w: float,
    ) -> None:
        c = self.m_Color
        if c.a == 255:
            color = c
        else:
            cache = self._opaque_color_cache
            if cache is not None and cache[0] is c:
                color = cache[1]
            else:
                color = Color32(c.r, c.g, c.b, 255)
                self._opaque_color_cache = (c, color)
        uvw = Vec3(u, v, w)
        i = k.iVert + k.nVert
        k.nVert += 1
        geom = self.m_geometry
        if i == len(geom.m_Vertices):
            geom.m_Vertices.append(pos)
            geom.m_Colors.append(color)
            geom.m_Normals.append(n)
            geom.m_Texcoord0.v3.append(uvw)
        else:
            geom.m_Vertices[i] = pos
            geom.m_Colors[i] = color
            geom.m_Normals[i] = n
            geom.m_Texcoord0.v3[i] = uvw

    def AppendTri(self, k: Knot, t0: int, t1: int, t2: int) -> None:
        i = (k.iTri + k.nTri) * 3
        k.nTri += 1
        tris = self.m_geometry.m_Tris
        v0 = k.iVert + t0
        v1 = k.iVert + t2
        v2 = k.iVert + t1
        if i == len(tris):
            tris.extend((v0, v1, v2))
        else:
            tris[i + 0] = v0
            tris[i + 1] = v1
            tris[i + 2] = v2


__all__ = ["SliceBrush"]
