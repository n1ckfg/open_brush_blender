"""Ports of the QuadStripBrush UV variants.

* QuadStripBrushDistanceUV.cs
* QuadStripBrushStretchUV.cs
* QuadStripUnitizedUVBrush.cs
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..geometry_pool import Semantic, TexcoordInfo, VertexLayout
from ..math3d import Color32, TrTransform, Vec2, Vec3
from .base import METERS_TO_UNITS
from .master_brush import WriteTrackedList
from .quad_strip import QuadStripBrush

try:
    from .._cy_accel import (
        quad_strip_distance_uv_segment_cy as _qs_dist_uv_cy,
        quad_strip_stretch_uv_flush_cy as _qs_stretch_flush_cy,
        quad_strip_unitized_uv_cy as _qs_unitized_uv_cy,
    )
except ImportError:
    _qs_dist_uv_cy = None
    _qs_stretch_flush_cy = None
    _qs_unitized_uv_cy = None


def _clamp_byte(v: float) -> int:
    iv = int(v)
    if iv < 0:
        return 0
    if iv > 255:
        return 255
    return iv


class _UVRequest:
    __slots__ = ("back", "front")

    def __init__(self):
        self.back = -1
        self.front = -1

    @property
    def is_valid(self) -> bool:
        return self.back != -1

    def clear(self):
        self.back = -1
        self.front = -1

    def set(self, back: int, front: int):
        self.back = back
        self.front = front


# ----------------------------------------------------------------------
# QuadStripBrushDistanceUV
# ----------------------------------------------------------------------
class QuadStripBrushDistanceUV(QuadStripBrush):
    kOpacityFadeDistanceMeters_PS = 0.025

    def __init__(self, b_can_batch: bool = True):
        super().__init__(b_can_batch=b_can_batch)
        self._tangent_request = _UVRequest()

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self._tangent_request.clear()

    init_brush = InitBrush

    def ResetBrushForPreview(self, localPointerXf: TrTransform):
        super().ResetBrushForPreview(localPointerXf)
        self._tangent_request.clear()

    reset_brush_for_preview = ResetBrushForPreview

    def UpdateUVsForSegment(self, iQuad0: int, iQuad1: int, size: float):
        rMasterBrush = self.m_Geometry
        fadeDistance = (
            self.kOpacityFadeDistanceMeters_PS
            * METERS_TO_UNITS
            * self.POINTER_TO_LOCAL
        )
        if _qs_dist_uv_cy is not None:
            _qs_dist_uv_cy(
                rMasterBrush.m_Vertices,
                rMasterBrush.m_UVs,
                rMasterBrush.m_Colors,
                self.m_rng,
                iQuad0,
                iQuad1,
                size,
                fadeDistance,
                self.m_Desc.m_TileRate,
                int(self.m_Desc.m_TextureAtlasV),
                self.m_EnableBackfaces,
            )
            self._lazy_update_tangents_for_segment(iQuad0, iQuad1)
            return

        stride = self.Stride
        quadsPerSolid = 2 if self.m_EnableBackfaces else 1
        iSolid0 = iQuad0 // quadsPerSolid
        iSolid1 = iQuad1 // quadsPerSolid

        # Update UVs for the newest solid plus the two before it.
        for iSolid in range(max(iSolid0, iSolid1 - 3), iSolid1):
            iVert = iSolid * stride
            if iSolid == iSolid0:
                random01 = self.m_rng.In01(iSolid0 * stride)
                prevU = random01
                numV = int(self.m_Desc.m_TextureAtlasV)
                iAtlas = int(random01 * 3331) % numV
                prevV0 = iAtlas / float(numV)
                prevV1 = (iAtlas + 1) / float(numV)
            else:
                prevU = rMasterBrush.m_UVs[iVert - stride + 4].x
                prevV0 = rMasterBrush.m_UVs[iVert - stride + 4].y
                prevV1 = rMasterBrush.m_UVs[iVert - stride + 5].y
            length = self.SolidLength(rMasterBrush.m_Vertices, iSolid)
            nextU = prevU + self.m_Desc.m_TileRate * (length / size)

            rMasterBrush.m_UVs[iVert + 0] = Vec2(prevU, prevV0)
            rMasterBrush.m_UVs[iVert + 2] = Vec2(prevU, prevV1)
            rMasterBrush.m_UVs[iVert + 3] = Vec2(prevU, prevV1)
            rMasterBrush.m_UVs[iVert + 1] = Vec2(nextU, prevV0)
            rMasterBrush.m_UVs[iVert + 4] = Vec2(nextU, prevV0)
            rMasterBrush.m_UVs[iVert + 5] = Vec2(nextU, prevV1)
            if self.m_EnableBackfaces:
                self.MirrorQuadFace(rMasterBrush.m_UVs, iVert)

            prevU = nextU

        # Update opacity for segment.
        totalDist = 0.0
        for iSolid in range(iSolid1 - 1, iSolid0 - 1, -1):
            leadingA = _clamp_byte(255 * min(1.0, totalDist / fadeDistance))
            totalDist += self.SolidLength(rMasterBrush.m_Vertices, iSolid)
            trailingA = _clamp_byte(255 * min(1.0, totalDist / fadeDistance))
            if iSolid == iSolid0:
                trailingA = 0

            iVert = iSolid * stride
            colors = rMasterBrush.m_Colors
            last_key = None
            last_col = None
            for idx in (iVert + 0, iVert + 2, iVert + 3):
                c = colors[idx]
                if c.a != trailingA:
                    key = (c.r, c.g, c.b)
                    if key != last_key:
                        last_key = key
                        last_col = Color32(c.r, c.g, c.b, trailingA)
                    colors[idx] = last_col
            last_key = None
            last_col = None
            for idx in (iVert + 1, iVert + 4, iVert + 5):
                c = colors[idx]
                if c.a != leadingA:
                    key = (c.r, c.g, c.b)
                    if key != last_key:
                        last_key = key
                        last_col = Color32(c.r, c.g, c.b, leadingA)
                    colors[idx] = last_col
            if self.m_EnableBackfaces:
                self.MirrorQuadFace(colors, iVert)

            if iSolid != iSolid0:
                if rMasterBrush.m_Colors[iVert - 6 + 5].a == trailingA:
                    break

        self._lazy_update_tangents_for_segment(iQuad0, iQuad1)

    update_uvs_for_segment = UpdateUVsForSegment

    def ApplyChangesToVisuals(self):
        self._flush_update_tangent_request()
        super().ApplyChangesToVisuals()

    apply_changes_to_visuals = ApplyChangesToVisuals

    def _lazy_update_tangents_for_segment(self, iQuad0: int, iQuad1: int):
        req = self._tangent_request
        if req.is_valid and req.back != iQuad0:
            self._flush_update_tangent_request()
        if req.is_valid:
            iQuad1 = max(iQuad1, req.front)
        req.set(iQuad0, iQuad1)

    def _flush_update_tangent_request(self):
        rMasterBrush = self.m_Geometry
        req = self._tangent_request
        if not req.is_valid:
            return
        quadsPerSolid = 2 if self.m_EnableBackfaces else 1
        iSolid0 = req.back // quadsPerSolid
        iSolid1 = req.front // quadsPerSolid
        req.clear()

        self.ComputeTangentSpaceForQuads(
            rMasterBrush.m_Vertices,
            rMasterBrush.m_UVs,
            rMasterBrush.m_Normals,
            rMasterBrush.m_Tangents,
            self.Stride,
            iSolid0 * self.Stride,
            iSolid1 * self.Stride,
        )
        if self.m_EnableBackfaces:
            for iSolid in range(iSolid0, iSolid1):
                self.MirrorTangents(rMasterBrush.m_Tangents, iSolid * self.Stride)

    def UpdateUVs(self, iQuad0: int, iQuad1: int, size: float):
        self.UpdateUVsForSegment(self.m_InitialQuadIndex, iQuad1, size)

    update_uvs = UpdateUVs

    def UpdateUVsForQuad(self, iQuadIndex: int):
        pass

    update_uvs_for_quad = UpdateUVsForQuad


# ----------------------------------------------------------------------
# QuadStripBrushStretchUV
# ----------------------------------------------------------------------
class QuadStripBrushStretchUV(QuadStripBrush):
    _track_vertices = True

    def __init__(self, b_can_batch: bool = True):
        super().__init__(b_can_batch=b_can_batch)
        self.m_StoreWidthInTexcoord0Z = False
        self.m_QuadLengths: List[float] = []
        self._uv_request = _UVRequest()
        # (first, end) quad range whose m_QuadLengths were current at the last
        # UpdateUVs call; see _first_stale_quad.
        self._lengths_valid: Optional[Tuple[int, int]] = None

    def InitBrush(self, desc, localPointerXf: TrTransform):
        sw = getattr(desc, "m_StoreWidthInTexcoord0Z", None)
        if sw is None:
            sw = getattr(desc, "store_width_in_texcoord0z", False)
        self.m_StoreWidthInTexcoord0Z = bool(sw)
        super().InitBrush(desc, localPointerXf)
        self.m_QuadLengths = [0.0] * self.m_NumQuads
        self._uv_request.clear()
        self._lengths_valid = None

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        layout = VertexLayout()
        layout.bUseColors = True
        layout.bUseNormals = True
        layout.bUseTangents = True
        layout.uv0Size = 3 if self.m_StoreWidthInTexcoord0Z else 2
        layout.uv0Semantic = (
            Semantic.XyIsUvZIsDistance
            if self.m_StoreWidthInTexcoord0Z
            else Semantic.XyIsUv
        )
        layout.uv1Size = 0
        return layout

    get_vertex_layout = GetVertexLayout

    def UpdateUVsForQuad(self, iQuadIndex: int):
        rMasterBrush = self.m_Geometry
        fQuadLength = self.QuadLength(rMasterBrush.m_Vertices, iQuadIndex)
        self.m_QuadLengths[iQuadIndex] = fQuadLength
        if self.m_EnableBackfaces:
            self.m_QuadLengths[iQuadIndex + 1] = fQuadLength

    update_uvs_for_quad = UpdateUVsForQuad

    def UpdateUVsForSegment(
        self, iSegmentBack: int, iSegmentFront: int, size: float
    ):
        req = self._uv_request
        if req.is_valid and req.back != iSegmentBack:
            self.FlushUpdateUVRequest()
        if req.is_valid:
            iSegmentFront = max(iSegmentFront, req.front)
        req.set(iSegmentBack, iSegmentFront)

    update_uvs_for_segment = UpdateUVsForSegment

    def ApplyChangesToVisuals(self):
        self.FlushUpdateUVRequest()
        super().ApplyChangesToVisuals()

    apply_changes_to_visuals = ApplyChangesToVisuals

    def FlushUpdateUVRequest(self):
        rMasterBrush = self.m_Geometry
        req = self._uv_request
        if not req.is_valid:
            return
        iSegmentBack = req.back
        iSegmentFront = req.front
        req.clear()

        if _qs_stretch_flush_cy is not None:
            _qs_stretch_flush_cy(
                rMasterBrush.m_Vertices,
                rMasterBrush.m_UVs,
                rMasterBrush.m_UVWs,
                rMasterBrush.m_Normals,
                rMasterBrush.m_Tangents,
                self.m_QuadLengths,
                self.m_rng,
                iSegmentBack,
                iSegmentFront,
                int(self.m_Desc.m_TextureAtlasV),
                self.m_EnableBackfaces,
                self.m_StoreWidthInTexcoord0Z,
            )
            return

        quadsPerSolid = 2 if self.m_EnableBackfaces else 1
        numSolids = (iSegmentFront - iSegmentBack) // quadsPerSolid

        random01 = self.m_rng.In01(iSegmentBack * 6)
        numV = int(self.m_Desc.m_TextureAtlasV)
        iAtlas = int(random01 * numV)
        fYStart = iAtlas / float(numV)
        fYEnd = (iAtlas + 1) / float(numV)

        fSegmentLength = 0.0
        for iSolid in range(numSolids):
            fSegmentLength += self.m_QuadLengths[
                iSegmentBack + (iSolid * quadsPerSolid)
            ]
        if fSegmentLength == 0:
            fSegmentLength = 1.0

        fRunningLength = 0.0
        for iSolid in range(numSolids):
            iQuadIndex = iSegmentBack + (iSolid * quadsPerSolid)
            iVertIndex = iQuadIndex * 6
            thisSolidLength = self.m_QuadLengths[iQuadIndex]
            fXStart = fRunningLength / fSegmentLength
            fXEnd = (fRunningLength + thisSolidLength) / fSegmentLength
            fRunningLength += thisSolidLength

            rMasterBrush.m_UVs[iVertIndex] = Vec2(fXStart, fYStart)
            rMasterBrush.m_UVs[iVertIndex + 1] = Vec2(fXEnd, fYStart)
            rMasterBrush.m_UVs[iVertIndex + 2] = Vec2(fXStart, fYEnd)
            rMasterBrush.m_UVs[iVertIndex + 3] = Vec2(fXStart, fYEnd)
            rMasterBrush.m_UVs[iVertIndex + 4] = Vec2(fXEnd, fYStart)
            rMasterBrush.m_UVs[iVertIndex + 5] = Vec2(fXEnd, fYEnd)

            if self.m_StoreWidthInTexcoord0Z:
                for i in range(6):
                    uv = rMasterBrush.m_UVs[iVertIndex + i]
                    rMasterBrush.m_UVWs[iVertIndex + i] = Vec3(uv.x, uv.y, 0.0)

        self.ComputeTangentSpaceForQuads(
            rMasterBrush.m_Vertices,
            rMasterBrush.m_UVs,
            rMasterBrush.m_Normals,
            rMasterBrush.m_Tangents,
            quadsPerSolid * 6,
            iSegmentBack * 6,
            iSegmentFront * 6,
        )

        if self.m_StoreWidthInTexcoord0Z:
            for iSolid in range(numSolids):
                iQuadIndex = iSegmentBack + (iSolid * quadsPerSolid)
                iVertIndex = iQuadIndex * 6
                width = (
                    rMasterBrush.m_Vertices[iVertIndex + 0]
                    - rMasterBrush.m_Vertices[iVertIndex + 2]
                ).magnitude
                for i in range(6):
                    uvw = rMasterBrush.m_UVWs[iVertIndex + i]
                    rMasterBrush.m_UVWs[iVertIndex + i] = Vec3(uvw.x, uvw.y, width)

        if self.m_EnableBackfaces:
            for iSolid in range(numSolids):
                iQuadIndex = iSegmentBack + (iSolid * quadsPerSolid)
                iVertIndex = iQuadIndex * 6
                if self.m_StoreWidthInTexcoord0Z:
                    self.MirrorQuadFace(rMasterBrush.m_UVWs, iVertIndex)
                else:
                    self.MirrorQuadFace(rMasterBrush.m_UVs, iVertIndex)
                self.MirrorTangents(rMasterBrush.m_Tangents, iVertIndex)

    flush_update_uv_request = FlushUpdateUVRequest

    def UpdateUVs(self, iQuad0: int, iQuad1: int, size: float):
        iNumQuadsPer = 2 if self.m_EnableBackfaces else 1
        # Unity recomputes every quad length from the segment start on each
        # new point, which is quadratic in stroke length. Lengths depend only
        # on vertex positions, so quads whose vertices were not written since
        # the last call keep their length; the result is identical.
        for i in range(self._first_stale_quad(iQuad0, iNumQuadsPer), iQuad1, iNumQuadsPer):
            self.UpdateUVsForQuad(i)
        self._lengths_valid = (iQuad0, iQuad1)
        self.UpdateUVsForSegment(self.m_InitialQuadIndex, iQuad1, size)

    def _first_stale_quad(self, iQuad0: int, step: int) -> int:
        """First quad on the ``iQuad0 + k * step`` grid whose length may be out of date.

        A grid quad ``i`` is skipped only if it was computed in the previous
        call's range and every vertex its length reads lies below the lowest
        vertex written since. ``QuadLength(i)`` reads quad ``(i // step) * step``,
        which is at most ``i``, so ``i < written // 6`` is enough.
        """
        take = getattr(self.m_Geometry.m_Vertices, "take_min_written", None)
        written = take() if take is not None else 0
        valid = self._lengths_valid
        if take is None or valid is None:
            return iQuad0
        lo, hi = valid
        if iQuad0 < lo or (iQuad0 - lo) % step:
            return iQuad0
        limit = min(hi, written // 6)
        if limit <= iQuad0:
            return iQuad0
        return iQuad0 + ((limit - iQuad0 + step - 1) // step) * step

    update_uvs = UpdateUVs

    def FinalizeSolitaryBrush(self):
        self.FlushUpdateUVRequest()
        return super().FinalizeSolitaryBrush()

    finalize_solitary_brush = FinalizeSolitaryBrush


# ----------------------------------------------------------------------
# QuadStripUnitizedUVBrush
# ----------------------------------------------------------------------
class QuadStripUnitizedUVBrush(QuadStripBrush):
    _track_vertices = True

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self._uvs_valid = None
        # Tangents read normals too, so track writes to them for this brush.
        geom = self.m_Geometry
        if not isinstance(geom.m_Normals, WriteTrackedList):
            geom.m_Normals = WriteTrackedList(geom.m_Normals)

    init_brush = InitBrush

    def UpdateUVs(self, iQuad0: int, iQuad1: int, size: float):
        # Unity rewrites UVs and tangents from the segment start on each new
        # point, which is quadratic in stroke length. The pass is resumed at
        # the first solid whose inputs changed instead; see _first_stale_solid.
        rMasterBrush = self.m_Geometry
        quadsPerSolid = 2 if self.m_EnableBackfaces else 1
        iStart = self._first_stale_solid(iQuad0, iQuad1, quadsPerSolid)
        self._uvs_valid = (iQuad0, iQuad1)
        if _qs_unitized_uv_cy is not None:
            _qs_unitized_uv_cy(
                rMasterBrush.m_Vertices,
                rMasterBrush.m_UVs,
                rMasterBrush.m_Normals,
                rMasterBrush.m_Tangents,
                iQuad0,
                iQuad1,
                iStart,
                self.m_EnableBackfaces,
            )
            return

        for iQuad in range(iStart, iQuad1, quadsPerSolid):
            iIndex = iQuad * 6
            rMasterBrush.m_UVs[iIndex] = Vec2(0.0, 1.0)
            rMasterBrush.m_UVs[iIndex + 1] = Vec2(1.0, 1.0)
            rMasterBrush.m_UVs[iIndex + 2] = Vec2(0.0, 0.0)
            rMasterBrush.m_UVs[iIndex + 3] = Vec2(0.0, 0.0)
            rMasterBrush.m_UVs[iIndex + 4] = Vec2(1.0, 1.0)
            rMasterBrush.m_UVs[iIndex + 5] = Vec2(1.0, 0.0)

        self.ComputeTangentSpaceForQuads(
            rMasterBrush.m_Vertices,
            rMasterBrush.m_UVs,
            rMasterBrush.m_Normals,
            rMasterBrush.m_Tangents,
            quadsPerSolid * 6,
            iQuad0 * 6,
            iQuad1 * 6,
            iStart=iStart * 6,
        )

        if self.m_EnableBackfaces:
            # The first recomputed solid also rewrites the leading edge of the
            # one before it, so that one's back face is mirrored again too.
            for iQuad in range(max(iQuad0, iStart - quadsPerSolid), iQuad1, quadsPerSolid):
                iIndex = iQuad * 6
                self.MirrorQuadFace(rMasterBrush.m_UVs, iIndex)
                self.MirrorTangents(rMasterBrush.m_Tangents, iIndex)

    def _first_stale_solid(self, iQuad0: int, iQuad1: int, step: int) -> int:
        """First solid on the ``iQuad0 + k * step`` grid that must be recomputed.

        Solid ``i`` (quads ``i .. i + step - 1``) can keep its UVs and tangents
        if the previous pass covered it with the same start (the tangent sign
        ``w`` chains from the first solid) and none of its vertices or normals
        were written since. The last solid is always redone: its leading edge
        depends on whether another solid follows.
        """
        geom = self.m_Geometry
        takes = [getattr(a, "take_min_written", None) for a in (geom.m_Vertices, geom.m_Normals)]
        written = min(t() if t is not None else 0 for t in takes)
        valid = getattr(self, "_uvs_valid", None)
        last = iQuad0 + max(0, (iQuad1 - iQuad0 - 1) // step) * step
        if valid is None or None in takes or valid[0] != iQuad0:
            return iQuad0
        limit = min(valid[1], written // 6 - step + 1)
        if limit <= iQuad0:
            return iQuad0
        first = iQuad0 + ((limit - iQuad0 + step - 1) // step) * step
        return min(first, last)

    update_uvs = UpdateUVs

    def UpdateUVsForQuad(self, iQuadIndex: int):
        pass

    update_uvs_for_quad = UpdateUVsForQuad

    def UpdateUVsForSegment(self, iSegmentBack: int, iSegmentFront: int, size: float):
        pass

    update_uvs_for_segment = UpdateUVsForSegment


__all__ = [
    "QuadStripBrushDistanceUV",
    "QuadStripBrushStretchUV",
    "QuadStripUnitizedUVBrush",
]
