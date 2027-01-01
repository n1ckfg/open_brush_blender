"""Port of Assets/Scripts/Brushes/QuadStripBrush.cs."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from ..geometry_pool import (
    MeshData,
    Semantic,
    TexcoordInfo,
    VertexLayout,
    _pack_color32,
    _pack_vec2,
    _pack_vec3,
    _pack_vec4,
)
from ..math3d import Color, Color32, HSLColor, Quat, TrTransform, Vec2, Vec3, Vec4, lerp
from .base import BaseBrushScript, METERS_TO_UNITS, UNITS_TO_METERS
from .master_brush import MasterBrush

try:
    from .._cy_accel import quad_strip_append_leading_quad_cy as _qs_append_cy
except ImportError:
    _qs_append_cy = None


class QuadStripBrush(BaseBrushScript):
    """Base class of brushes that draw flat ribbons of connected quads.

    Vertex ordering for each front quad::

                 0--1  4
        trailing |,' ,'|  leading
                 2  3--5

    Double-sided brushes interleave each front quad with its mirrored back quad:
    Q0 P0 Q1 P1 ...
    """

    kPressureSmoothWindowMeters_PS = 0.20
    kSolidMinLengthMeters_PS = 0.0015
    kMinimumMoveLengthMeters_PS = 5e-4
    kSolidAspectRatio = 0.2
    _track_vertices: bool = False

    def __init__(self, b_can_batch: bool = True):
        super().__init__(b_can_batch=b_can_batch)
        self.m_Geometry: Optional[MasterBrush] = None
        self.m_LastFacing = Vec3.zero
        self.m_LastQuadCenter = Vec3.zero
        self.m_LastQuadForward = Vec3.zero
        self.m_LastQuadRight = Vec3.zero
        self.m_LastQuadNormal = Vec3.zero
        self.m_LastSegmentLengthSolids = 0
        self.m_LastSpawnPressure = 0.0
        self.m_LastSizeShrink = 0.0
        self.m_NumQuads = 0
        self.m_LeadingQuadIndex = 0
        self.m_InitialQuadIndex = 0
        self.m_AllowStripBreak = True
        self.m_LeadingSegmentInitialQuadIndex: Optional[int] = None
        self._backface_color_cache: Optional[Tuple[Tuple[Color32, float], Color32]] = None
        self.mesh_data: Optional[MeshData] = None

    # ------------------------------------------------------------------
    # BaseBrushScript override API
    # ------------------------------------------------------------------
    @property
    def Stride(self) -> int:
        return 6 * (2 if self.m_EnableBackfaces else 1)

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            self.kSolidMinLengthMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
            + self.PressuredSize(pressure01) * self.kSolidAspectRatio
        )

    get_spawn_interval = GetSpawnInterval

    def GetNumUsedVerts(self) -> int:
        nQuadsPerSolid = 2 if self.m_EnableBackfaces else 1

        if self.m_LeadingSegmentInitialQuadIndex is None:
            iLeadingSegmentLength = 0
        else:
            iLeadingSegmentLength = (
                self.m_LeadingQuadIndex - self.m_LeadingSegmentInitialQuadIndex
            )

        iSolidAdjustmentAmount = 1
        if iLeadingSegmentLength == 0:
            iSolidAdjustmentAmount = 0
            if self.m_LastSegmentLengthSolids == 1:
                iSolidAdjustmentAmount = -1
        elif iLeadingSegmentLength == nQuadsPerSolid:
            iSolidAdjustmentAmount = -1

        iQuadAdjustmentAmount = iSolidAdjustmentAmount * nQuadsPerSolid
        return (self.m_LeadingQuadIndex + iQuadAdjustmentAmount) * 6

    get_num_used_verts = GetNumUsedVerts

    def AlwaysRebuildPreviewBrush(self) -> bool:
        return True

    def ResetBrushForPreview(self, localPointerXf: TrTransform):
        super().ResetBrushForPreview(localPointerXf)
        nQuadsPerSolid = 2 if self.m_EnableBackfaces else 1
        self.m_Geometry.Reset((self.m_LeadingQuadIndex + nQuadsPerSolid) * 6)
        self.m_Geometry.VertexLayout = self.GetVertexLayout(self.m_Desc)
        self.m_LeadingQuadIndex = 0
        self.m_InitialQuadIndex = 0
        self.m_LastQuadRight = Vec3.zero

    reset_brush_for_preview = ResetBrushForPreview

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_Geometry = MasterBrush(track_vertices=self._track_vertices)
        self.m_Geometry.VertexLayout = self.GetVertexLayout(desc)
        self.m_LastQuadRight = Vec3.zero
        self.m_NumQuads = self.m_Geometry.NumVerts // 6
        self._backface_color_cache = None

    init_brush = InitBrush

    def DebugGetGeometry(self):
        n_verts = self.GetNumUsedVerts()
        return (
            self.m_Geometry.m_Vertices,
            n_verts,
            self.m_Geometry.m_UVs,
            self.m_Geometry.m_Tris,
            n_verts,
        )

    def GetVertexLayout(self, desc) -> VertexLayout:
        layout = VertexLayout()
        layout.uv0Size = 2
        layout.uv0Semantic = Semantic.XyIsUv
        layout.uv1Size = 0
        layout.bUseNormals = True
        layout.bUseColors = True
        layout.bUseTangents = True
        return layout

    get_vertex_layout = GetVertexLayout

    def FinalizeSolitaryBrush(self):
        geom = self.m_Geometry
        n = self.GetNumUsedVerts()
        if n < 0:
            n = 0
        n_tris = n  # identity indices, one index per vertex

        layout = geom.VertexLayout or self.GetVertexLayout(self.m_Desc)
        vertices = _pack_vec3(geom.m_Vertices, 0, n)
        normals = _pack_vec3(geom.m_Normals, 0, n)
        if layout.texcoord0.size == 3:
            uv0 = _pack_vec3(geom.m_UVWs, 0, n)
        else:
            uv0 = _pack_vec2(geom.m_UVs, 0, n)
        colors = _pack_color32(geom.m_Colors, 0, n)
        tangents = _pack_vec4(geom.m_Tangents, 0, n)
        tris = np.arange(n_tris, dtype=np.int32)
        if n_tris % 3 != 0:
            # In practice n is always a multiple of 6; keep shape valid regardless.
            pad = (-n_tris) % 3
            tris = np.concatenate([tris, np.zeros(pad, dtype=np.int32)])
        triangles = tris.reshape(-1, 3)

        mesh = MeshData(
            vertices=vertices,
            triangles=triangles,
            layout=layout,
            normals=normals,
            colors=colors,
            tangents=tangents,
            uv0=uv0,
        )
        mesh.recalculate_bounds()
        self.mesh_data = mesh
        return mesh

    finalize_solitary_brush = FinalizeSolitaryBrush

    def ShouldDiscard(self) -> bool:
        return self.GetNumUsedVerts() <= 0

    should_discard = ShouldDiscard

    # ------------------------------------------------------------------
    # Geometry assembly
    # ------------------------------------------------------------------
    def AppendLeadingQuad(
        self,
        bGenerateNew: bool,
        opacity01: float,
        vCenter: Vec3,
        vForward: Vec3,
        vNormal: Vec3,
        vRight: Vec3,
        rMasterBrush: MasterBrush,
    ) -> int:
        aVerts = rMasterBrush.m_Vertices
        aNorms = rMasterBrush.m_Normals
        aColors = rMasterBrush.m_Colors

        stride = self.Stride
        if _qs_append_cy is not None:
            alpha = int(max(0.0, min(1.0, opacity01)) * 255.0)
            cColor = (
                self.m_Color
                if alpha == self.m_Color.a
                else Color32(self.m_Color.r, self.m_Color.g, self.m_Color.b, alpha)
            )
            hue_shift = self.m_Desc.m_BackfaceHueShift
            has_hue_shift = bool(self.m_EnableBackfaces and hue_shift != 0)
            if has_hue_shift:
                key = (self.m_Color, hue_shift)
                cache = self._backface_color_cache
                if cache is not None and cache[0] == key:
                    backColor = cache[1]
                else:
                    hsl = HSLColor.from_color32(self.m_Color)
                    hsl.hue_degrees = hsl.hue_degrees + hue_shift
                    backColor = hsl.to_color().to_color32()
                    self._backface_color_cache = (key, backColor)
            else:
                backColor = cColor
            new_lead, earliest, need_uv = _qs_append_cy(
                aVerts,
                aNorms,
                aColors,
                self.m_LeadingQuadIndex,
                self.m_InitialQuadIndex,
                self.m_LastSegmentLengthSolids,
                stride,
                self.m_EnableBackfaces,
                bGenerateNew,
                cColor,
                backColor,
                has_hue_shift,
                vCenter,
                vForward,
                vNormal,
                vRight,
                self.m_LastQuadCenter,
                self.m_LastQuadForward,
                self.m_LastQuadRight,
            )
            self.m_LeadingQuadIndex = new_lead
            if need_uv >= 0:
                self.UpdateUVsForQuad(need_uv)
            return earliest

        iVertIndex = self.m_LeadingQuadIndex * 6
        self._position_quad(aVerts, iVertIndex, vCenter, vForward, vRight)
        for i in range(6):
            aNorms[iVertIndex + i] = vNormal

        earliestChangedQuad = self.m_LeadingQuadIndex

        alpha = int(max(0.0, min(1.0, opacity01)) * 255.0)
        cColor = (
            self.m_Color
            if alpha == self.m_Color.a
            else Color32(self.m_Color.r, self.m_Color.g, self.m_Color.b, alpha)
        )
        cLastColor = (
            aColors[iVertIndex - stride + 4]
            if (iVertIndex - stride >= 0)
            else cColor
        )

        aColors[iVertIndex] = cLastColor
        aColors[iVertIndex + 1] = cColor
        aColors[iVertIndex + 2] = cLastColor
        aColors[iVertIndex + 3] = cLastColor
        aColors[iVertIndex + 4] = cColor
        aColors[iVertIndex + 5] = cColor

        self.m_LeadingQuadIndex += 1

        if self.m_EnableBackfaces:
            iCurrVertIndex = self.m_LeadingQuadIndex * 6
            self.CreateDuplicateQuad(
                aVerts, aNorms, self.m_LeadingQuadIndex, vNormal
            )

            hue_shift = self.m_Desc.m_BackfaceHueShift
            if hue_shift == 0:
                backColor = cColor
                lastBackColor = cLastColor
            else:
                key = (self.m_Color, hue_shift)
                cache = self._backface_color_cache
                if cache is not None and cache[0] == key:
                    backColor = cache[1]
                else:
                    hsl = HSLColor.from_color32(self.m_Color)
                    hsl.hue_degrees = hsl.hue_degrees + hue_shift
                    backColor = hsl.to_color().to_color32()
                    self._backface_color_cache = (key, backColor)
                lastBackColor = (
                    aColors[iCurrVertIndex - stride + 4]
                    if (iCurrVertIndex - stride >= 0)
                    else backColor
                )

            aColors[iCurrVertIndex] = lastBackColor
            aColors[iCurrVertIndex + 1] = lastBackColor
            aColors[iCurrVertIndex + 2] = backColor
            aColors[iCurrVertIndex + 3] = lastBackColor
            aColors[iCurrVertIndex + 4] = backColor
            aColors[iCurrVertIndex + 5] = backColor

            self.m_LeadingQuadIndex += 1

        # Walk backward and smooth out previous quads.
        iStripLength = self.m_LeadingQuadIndex
        iSegmentLength = self.m_LeadingQuadIndex - self.m_InitialQuadIndex
        if self.m_EnableBackfaces:
            iStripLength //= 2
            iSegmentLength //= 2

        if iStripLength > 1:
            iIndexingOffset = 2 if self.m_EnableBackfaces else 1

            iBackQuadIndex = self.m_LeadingQuadIndex - (3 * iIndexingOffset)
            iBackQuadVert = iBackQuadIndex * 6

            iMidQuadIndex = self.m_LeadingQuadIndex - (2 * iIndexingOffset)
            iMidQuadVert = iMidQuadIndex * 6

            iFrontQuadIndex = self.m_LeadingQuadIndex - iIndexingOffset
            iFrontQuadVert = iFrontQuadIndex * 6

            if iSegmentLength == 1:
                self._position_quad(
                    aVerts,
                    iMidQuadVert,
                    self.m_LastQuadCenter,
                    self.m_LastQuadForward,
                    self.m_LastQuadRight,
                )
                earliestChangedQuad = min(earliestChangedQuad, iMidQuadIndex)

                if iStripLength > 2 and self.m_LastSegmentLengthSolids > 1:
                    self._fuse_quads(
                        aVerts, aNorms, iBackQuadVert, iMidQuadVert, bGenerateNew
                    )
                    if self.m_EnableBackfaces:
                        self._make_consistent_backside_quad(
                            aVerts, aNorms, iBackQuadVert
                        )
                elif bGenerateNew and self.m_LastSegmentLengthSolids == 1:
                    self._position_quad(
                        aVerts,
                        iMidQuadVert,
                        self.m_LastQuadCenter,
                        Vec3.zero,
                        Vec3.zero,
                    )
                if self.m_EnableBackfaces:
                    self._make_consistent_backside_quad(
                        aVerts, aNorms, iMidQuadVert
                    )

            elif iSegmentLength == 2:
                self._fuse_quads(
                    aVerts, aNorms, iMidQuadVert, iFrontQuadVert, bGenerateNew
                )
                if self.m_EnableBackfaces:
                    self._make_consistent_backside_quad(
                        aVerts, aNorms, iMidQuadVert
                    )
                    self._make_consistent_backside_quad(
                        aVerts, aNorms, iFrontQuadVert
                    )

            else:
                for i in range(6):
                    aVerts[iMidQuadVert + i] = (
                        aVerts[iBackQuadVert + i] + aVerts[iFrontQuadVert + i]
                    ) * 0.5
                self._fuse_quads(
                    aVerts, aNorms, iBackQuadVert, iMidQuadVert, bGenerateNew
                )
                self._fuse_quads(
                    aVerts, aNorms, iMidQuadVert, iFrontQuadVert, bGenerateNew
                )
                if self.m_EnableBackfaces:
                    self._make_consistent_backside_quad(
                        aVerts, aNorms, iBackQuadVert
                    )
                    self._make_consistent_backside_quad(
                        aVerts, aNorms, iMidQuadVert
                    )
                    self._make_consistent_backside_quad(
                        aVerts, aNorms, iFrontQuadVert
                    )
                self.UpdateUVsForQuad(iMidQuadIndex)

        return earliestChangedQuad

    append_leading_quad = AppendLeadingQuad

    def _position_quad(
        self,
        aVerts: List[Vec3],
        iVertIndex: int,
        vCenter: Vec3,
        vForward: Vec3,
        vRight: Vec3,
    ):
        aVerts[iVertIndex] = vCenter - vForward - vRight
        aVerts[iVertIndex + 1] = vCenter + vForward - vRight
        aVerts[iVertIndex + 2] = vCenter - vForward + vRight
        aVerts[iVertIndex + 3] = vCenter - vForward + vRight
        aVerts[iVertIndex + 4] = vCenter + vForward - vRight
        aVerts[iVertIndex + 5] = vCenter + vForward + vRight

    def _make_consistent_backside_quad(
        self, aVerts: List[Vec3], aNorms: List[Vec3], iFrontsideVertIndex: int
    ):
        f = iFrontsideVertIndex
        b = iFrontsideVertIndex + 6
        aVerts[b] = aVerts[f]
        aVerts[b + 1] = aVerts[f + 2]
        aVerts[b + 2] = aVerts[f + 1]
        aVerts[b + 3] = aVerts[f + 3]
        aVerts[b + 4] = aVerts[f + 5]
        aVerts[b + 5] = aVerts[f + 4]
        aNorms[b] = -aNorms[f]
        aNorms[b + 1] = -aNorms[f + 2]
        aNorms[b + 2] = -aNorms[f + 1]
        aNorms[b + 3] = -aNorms[f + 3]
        aNorms[b + 4] = -aNorms[f + 5]
        aNorms[b + 5] = -aNorms[f + 4]

    def _fuse_quads(
        self,
        aVerts: List[Vec3],
        aNorms: List[Vec3],
        iBackQuadVertIndex: int,
        iFrontQuadVertIndex: int,
        alterBackQuad: bool,
    ):
        if alterBackQuad:
            vTopPos = (
                aVerts[iBackQuadVertIndex + 1] + aVerts[iFrontQuadVertIndex]
            ) * 0.5
            vBottomPos = (
                aVerts[iBackQuadVertIndex + 5] + aVerts[iFrontQuadVertIndex + 2]
            ) * 0.5
        else:
            vTopPos = aVerts[iBackQuadVertIndex + 1]
            vBottomPos = aVerts[iBackQuadVertIndex + 5]

        aVerts[iBackQuadVertIndex + 1] = vTopPos
        aVerts[iBackQuadVertIndex + 4] = vTopPos
        aVerts[iBackQuadVertIndex + 5] = vBottomPos
        aVerts[iFrontQuadVertIndex] = vTopPos
        aVerts[iFrontQuadVertIndex + 2] = vBottomPos
        aVerts[iFrontQuadVertIndex + 3] = vBottomPos

        if alterBackQuad:
            vNormalAvg = Vec3.slerp(
                aNorms[iBackQuadVertIndex + 1],
                aNorms[iFrontQuadVertIndex],
                0.5,
            ).normalized
        else:
            vNormalAvg = aNorms[iBackQuadVertIndex + 1]

        aNorms[iBackQuadVertIndex + 1] = vNormalAvg
        aNorms[iBackQuadVertIndex + 4] = vNormalAvg
        aNorms[iBackQuadVertIndex + 5] = vNormalAvg
        aNorms[iFrontQuadVertIndex] = vNormalAvg
        aNorms[iFrontQuadVertIndex + 2] = vNormalAvg
        aNorms[iFrontQuadVertIndex + 3] = vNormalAvg

    def _get_smoothed_pressure(self, pressure01: float, pos: Vec3) -> float:
        if self.m_PreviewMode:
            return pressure01
        if self.m_LeadingQuadIndex == 0:
            return pressure01
        distanceM = Vec3.distance(self.m_LastSpawnPos, pos) * UNITS_TO_METERS
        windowM = self.kPressureSmoothWindowMeters_PS * self.POINTER_TO_LOCAL
        k = math.pow(0.1, distanceM / windowM)
        return k * self.m_LastSpawnPressure + (1.0 - k) * pressure01

    def ApplyChangesToVisuals(self):
        # The Python port keeps the working arrays on MasterBrush and converts
        # them to MeshData in FinalizeSolitaryBrush; flushing is a no-op unless
        # overridden by UV variants.
        pass

    apply_changes_to_visuals = ApplyChangesToVisuals

    def UpdatePositionImpl(self, vPos: Vec3, ori: Quat, fPressure: float) -> bool:
        rMasterBrush = self.m_Geometry

        fSmoothedPressure = self._get_smoothed_pressure(fPressure, vPos)
        fSpawnInterval = self.GetSpawnInterval(fSmoothedPressure)

        vFacing = vPos - self.m_LastSpawnPos
        moveLength = vFacing.magnitude
        if moveLength < (
            self.kMinimumMoveLengthMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
        ):
            return False
        vFacing = vFacing / moveLength

        bGenerateNewQuad = moveLength >= fSpawnInterval
        iNumQuadsPer = 2 if self.m_EnableBackfaces else 1

        vPreferredRight = (
            Vec3.cross(ori * Vec3.forward, vFacing)
            if self.m_Desc.m_BackIsInvisible
            else self.m_LastQuadRight.normalized
        )
        vRight, vSurfaceNormal = self.ComputeSurfaceFrameNew(
            vPreferredRight, vFacing, ori
        )

        if not bGenerateNewQuad:
            fRatio = moveLength / fSpawnInterval
            vFacing = Vec3.slerp(self.m_LastFacing, vFacing, fRatio)

        pressuredSize = self.PressuredSize(fSmoothedPressure) - self.m_LastSizeShrink

        vQuadCenter = (vPos + self.m_LastSpawnPos) * 0.5
        vQuadForward = vFacing * moveLength * 0.5
        vQuadRight = vRight * pressuredSize * 0.5
        iPrevInitialIndex = self.m_InitialQuadIndex
        sizeShrink = self.m_LastSizeShrink

        bIsBreak = False
        if self.m_AllowStripBreak and not self.m_PreviewMode:
            segmentLength = self.m_LeadingQuadIndex - self.m_InitialQuadIndex
            if segmentLength >= iNumQuadsPer:
                dotRight = Vec3.dot(
                    self.m_LastQuadForward,
                    vQuadCenter + vQuadRight - self.m_LastQuadCenter,
                )
                dotLeft = Vec3.dot(
                    self.m_LastQuadForward,
                    vQuadCenter - vQuadRight - self.m_LastQuadCenter,
                )
                if (
                    Vec3.dot(
                        self.m_LastQuadForward,
                        vQuadCenter - self.m_LastSpawnPos,
                    )
                    <= 0
                ):
                    bIsBreak = True
                    self.UpdateUVsForSegment(
                        self.m_InitialQuadIndex,
                        self.m_LeadingQuadIndex,
                        pressuredSize,
                    )
                    self.m_InitialQuadIndex = self.m_LeadingQuadIndex
                elif (dotLeft < 0 and dotRight > 0) or (
                    dotLeft > 0 and dotRight < 0
                ):
                    vEndPointLeft = self.m_LastQuadCenter - self.m_LastQuadRight
                    vEndPointRight = self.m_LastQuadCenter + self.m_LastQuadRight
                    if dotLeft < 0:
                        moveLength = (
                            vQuadCenter + vQuadRight - vEndPointRight
                        ).magnitude
                        vQuadRight = vQuadCenter - vEndPointLeft
                    else:
                        moveLength = (
                            vQuadCenter - vQuadRight - vEndPointLeft
                        ).magnitude
                        vQuadRight = vEndPointRight - vQuadCenter
                    newPressuredSize = 2.0 * vQuadRight.magnitude
                    sizeShrink = self.m_LastSizeShrink + (
                        pressuredSize - newPressuredSize
                    )
                    pressuredSize = newPressuredSize
                    vPreferredForward = vQuadCenter - self.m_LastSpawnPos
                    vQuadForward = Vec3.cross(
                        vQuadRight, Vec3.cross(vPreferredForward, vQuadRight)
                    )
                    vQuadForward = (
                        vQuadForward.normalized
                        * (vQuadCenter - self.m_LastQuadCenter).magnitude
                        * 0.5
                    )
                elif bGenerateNewQuad:
                    sizeShrink = self.m_LastSizeShrink - min(
                        self.m_LastSizeShrink, 1.0 * moveLength
                    )

        iPrevLeadingIndex = self.m_LeadingQuadIndex
        earliestQuad = self.AppendLeadingQuad(
            bGenerateNewQuad,
            self.PressuredOpacity(fSmoothedPressure),
            vQuadCenter,
            vQuadForward,
            vSurfaceNormal,
            vQuadRight,
            rMasterBrush,
        )

        self.UpdateUVs(
            min(iPrevInitialIndex, earliestQuad),
            self.m_LeadingQuadIndex,
            pressuredSize,
        )

        if bGenerateNewQuad:
            self.m_LastFacing = vFacing
            self.m_LastQuadCenter = vQuadCenter
            self.m_LastQuadForward = vQuadForward
            self.m_LastQuadRight = vQuadRight
            self.m_LastQuadNormal = vSurfaceNormal
            self.m_LastSegmentLengthSolids = (
                self.m_LeadingQuadIndex - self.m_InitialQuadIndex
            ) // iNumQuadsPer
            self.m_LastSpawnPressure = fSmoothedPressure
            self.m_LastSizeShrink = sizeShrink
            self.m_LeadingSegmentInitialQuadIndex = None
        else:
            self.m_LeadingSegmentInitialQuadIndex = self.m_InitialQuadIndex
            self.m_InitialQuadIndex = iPrevInitialIndex
            self.m_LeadingQuadIndex = iPrevLeadingIndex

        return bGenerateNewQuad

    update_position_impl = UpdatePositionImpl

    def IsOutOfVerts(self) -> bool:
        iIndexingOffset = 2 if self.m_EnableBackfaces else 1
        return self.m_LeadingQuadIndex >= self.m_NumQuads - iIndexingOffset

    is_out_of_verts = IsOutOfVerts

    # ------------------------------------------------------------------
    # QuadStripBrush API for subclasses
    # ------------------------------------------------------------------
    def UpdateUVsForQuad(self, iQuadIndex: int):
        raise NotImplementedError

    def UpdateUVsForSegment(
        self, iSegmentBack: int, iSegmentFront: int, size: float
    ):
        raise NotImplementedError

    def UpdateUVs(self, iQuad0: int, iQuad1: int, size: float):
        raise NotImplementedError

    def SolidLength(self, aVerts: List[Vec3], iSolid: int) -> float:
        quadsPerSolid = 2 if self.m_EnableBackfaces else 1
        iVert = iSolid * quadsPerSolid * 6
        lengthA = Vec3.distance(aVerts[iVert], aVerts[iVert + 1])
        lengthB = Vec3.distance(aVerts[iVert + 3], aVerts[iVert + 5])
        return lerp(lengthA, lengthB, 0.5)

    solid_length = SolidLength

    def QuadLength(self, aVerts: List[Vec3], iQuad: int) -> float:
        quadsPerSolid = 2 if self.m_EnableBackfaces else 1
        return self.SolidLength(aVerts, iQuad // quadsPerSolid)

    quad_length = QuadLength
