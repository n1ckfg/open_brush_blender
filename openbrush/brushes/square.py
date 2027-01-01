"""Ports of SquareBrush.cs, Square3DPrintBrush.cs, and PrintableBrush.cs."""

from __future__ import annotations

import math
from typing import Optional

from ..geometry_pool import Semantic, TexcoordInfo, VertexLayout
from ..math3d import Color, Color32, DEG2RAD, Quat, RAD2DEG, TrTransform, Vec2, Vec3, clamp, lerp, sign
from .base import METERS_TO_UNITS
from .geometry_brush import GeometryBrush, Knot

_HALF_UV = Vec2(0.5, 0.5)


class SquareBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/SquareBrush.cs."""

    PREFAB_CLASS = "SquareBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/SquareBrush.cs"

    BBR_B = 0
    BBR_R = 1
    BTL_T = 2
    BTL_L = 3
    BTR_T = 4
    BTR_R = 5
    BBL_B = 6
    BBL_L = 7
    FBR_B = 8
    FBR_R = 9
    FTL_T = 10
    FTL_L = 11
    FTR_T = 12
    FTR_R = 13
    FBL_B = 14
    FBL_L = 15

    kSolidMinLengthMeters_PS = 0.002
    kMinMoveLengthMeters_PS = 5e-4
    kBreakAngleScalar = 2.0
    kSolidAspectRatio = 0.2
    kCrossSectionAspectRatio = 0.375

    def __init__(self):
        super().__init__(
            b_can_batch=True,
            upper_bound_verts_per_knot=8,
            b_double_sided=False,
        )
        self._opaque_color_cache = None

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_geometry.Layout = self.GetVertexLayout(desc)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            texcoord0=TexcoordInfo(2, Semantic.Unspecified),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            self.kSolidMinLengthMeters_PS * self.POINTER_TO_LOCAL * METERS_TO_UNITS
            + self.PressuredSize(pressure01) * self.kSolidAspectRatio
        )

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        self.OnChanged_FrameKnots(iKnot0)
        self.ResizeGeometry()
        start = iKnot0 - 1 if self.m_knots[iKnot0 - 1].HasGeometry else iKnot0
        self.OnChanged_MakeGeometry(start)

    control_points_changed = ControlPointsChanged

    def OnChanged_FrameKnots(self, iKnot0: int) -> None:
        minMove = self.kMinMoveLengthMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            shouldBreak = False
            vMove = cur.point.m_Pos - prev.point.m_Pos
            cur.length = vMove.magnitude

            if cur.length < minMove:
                shouldBreak = True
                nMove = Vec3.zero
            else:
                nMove = vMove / cur.length

            if not shouldBreak:
                vPreferredRight = (
                    Vec3.cross(cur.point.m_Orient * Vec3.forward, nMove)
                    if self.m_Desc.m_BackIsInvisible
                    else prev.nRight
                )
                cur.nRight, cur.nSurface = self.ComputeSurfaceFrameNew(
                    vPreferredRight, nMove, cur.point.m_Orient
                )

                if prev.HasGeometry and iKnot >= 2:
                    ps = self.PressuredSize(cur.smoothedPressure)
                    if ps > 0.0:
                        fWidthHeightRatio = cur.length / ps
                        fBreakAngle = (
                            math.atan(fWidthHeightRatio) * RAD2DEG * self.kBreakAngleScalar
                        )
                    else:
                        fBreakAngle = 90.0 * self.kBreakAngleScalar
                    vPrevMove = prev.point.m_Pos - self.m_knots[iKnot - 2].point.m_Pos
                    if Vec3.angle(vPrevMove, vMove) > fBreakAngle:
                        shouldBreak = True

            if shouldBreak:
                cur.nRight = Vec3.zero
                cur.nSurface = Vec3.zero
                cur.startsGeometry = False
                cur.endsGeometry = False

                if prev.HasGeometry and not prev.endsGeometry:
                    prev.endsGeometry = True
                    prev.nTri += 2
                    self.m_knots[iKnot - 1] = prev

                cur.iTri = prev.iTri + prev.nTri
                cur.iVert = prev.iVert + prev.nVert
                cur.nTri = 0
                cur.nVert = 0
            else:
                if prev.HasGeometry and prev.endsGeometry:
                    prev.endsGeometry = False
                    prev.nTri -= 2
                    self.m_knots[iKnot - 1] = prev

                cur.startsGeometry = not prev.HasGeometry
                cur.endsGeometry = False
                cur.nVert = 16
                cur.nTri = 8
                cur.iTri = prev.iTri + prev.nTri
                if cur.startsGeometry:
                    cur.iVert = prev.iVert + prev.nVert
                    cur.nTri += 2
                else:
                    cur.iVert = prev.iVert + prev.nVert - 8

            self.m_knots[iKnot] = cur
            prev = cur

        if prev.HasGeometry and not prev.endsGeometry:
            prev.endsGeometry = True
            prev.nTri += 2
            self.m_knots[len(self.m_knots) - 1] = prev

    def OnChanged_MakeGeometry(self, iKnot0: int) -> None:
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            if cur.HasGeometry:
                nTri = 0
                # Top quads
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BTR_T, self.BTL_T, self.FTR_T); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.FTR_T, self.BTL_T, self.FTL_T); nTri += 1
                # Right quads
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BTR_R, self.FTR_R, self.BBR_R); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BBR_R, self.FTR_R, self.FBR_R); nTri += 1
                # Left quads
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BBL_L, self.FBL_L, self.BTL_L); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BTL_L, self.FBL_L, self.FTL_L); nTri += 1
                # Bottom quads
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BBL_B, self.BBR_B, self.FBL_B); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.FBL_B, self.BBR_B, self.FBR_B); nTri += 1

                if cur.startsGeometry:
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.BTR_R, self.BBR_R, self.BTL_L); nTri += 1
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.BTL_L, self.BBR_R, self.BBL_L); nTri += 1
                if cur.endsGeometry:
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.FTR_R, self.FTL_L, self.FBR_R); nTri += 1
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.FBR_R, self.FTL_L, self.FBL_L); nTri += 1

                if cur.startsGeometry:
                    size = self.PressuredSize(prev.smoothedPressure)
                    halfR = cur.nRight * (size / 2.0)
                    halfU = cur.nSurface * ((size / 2.0) * self.kCrossSectionAspectRatio)
                    p = prev.point.m_Pos
                    self.MySetVert(cur.iVert, self.BBR_B, p - halfU + halfR, -cur.nSurface)
                    self.MySetVert(cur.iVert, self.BBR_R, p - halfU + halfR, cur.nRight)
                    self.MySetVert(cur.iVert, self.BTL_T, p + halfU - halfR, cur.nSurface)
                    self.MySetVert(cur.iVert, self.BTL_L, p + halfU - halfR, -cur.nRight)
                    self.MySetVert(cur.iVert, self.BTR_T, p + halfU + halfR, cur.nSurface)
                    self.MySetVert(cur.iVert, self.BTR_R, p + halfU + halfR, cur.nRight)
                    self.MySetVert(cur.iVert, self.BBL_B, p - halfU - halfR, -cur.nSurface)
                    self.MySetVert(cur.iVert, self.BBL_L, p - halfU - halfR, -cur.nRight)

                size = self.PressuredSize(cur.smoothedPressure)
                halfR = cur.nRight * (size / 2.0)
                halfU = cur.nSurface * ((size / 2.0) * self.kCrossSectionAspectRatio)
                p = cur.point.m_Pos
                self.MySetVert(cur.iVert, self.FBR_B, p - halfU + halfR, -cur.nSurface)
                self.MySetVert(cur.iVert, self.FBR_R, p - halfU + halfR, cur.nRight)
                self.MySetVert(cur.iVert, self.FTL_T, p + halfU - halfR, cur.nSurface)
                self.MySetVert(cur.iVert, self.FTL_L, p + halfU - halfR, -cur.nRight)
                self.MySetVert(cur.iVert, self.FTR_T, p + halfU + halfR, cur.nSurface)
                self.MySetVert(cur.iVert, self.FTR_R, p + halfU + halfR, cur.nRight)
                self.MySetVert(cur.iVert, self.FBL_B, p - halfU - halfR, -cur.nSurface)
                self.MySetVert(cur.iVert, self.FBL_L, p - halfU - halfR, -cur.nRight)

            prev = cur

    def MySetVert(self, iVert: int, vp: int, v: Vec3, n: Vec3) -> None:
        i = iVert + vp * self.NS
        geom = self.m_geometry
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
        geom.m_Vertices[i] = v
        geom.m_Normals[i] = n
        geom.m_Colors[i] = color
        geom.m_Texcoord0.v2[i] = _HALF_UV


class _Square3DGeometryBasis:
    def __init__(
        self,
        knot: Knot,
        brush: "Square3DPrintBrush",
        manually_set_stroke_tangent: Optional[Vec3] = None,
    ):
        self.nStrokeTangent = (
            manually_set_stroke_tangent
            if manually_set_stroke_tangent is not None
            else (knot.qFrame * Vec3.forward)
        )
        rt = knot.point.m_Orient * Vec3.right
        fwd = knot.point.m_Orient * Vec3.forward
        normal = knot.point.m_Orient * Vec3.up

        self.strokeInlineWithPlaneNormal = Vec3.dot(self.nStrokeTangent, normal) > 0.0
        if self.strokeInlineWithPlaneNormal:
            self.nCrossSectionNormal = normal
            self.nCrossSectionTangentWidth = rt
            self.nCrossSectionTangentThickness = -fwd
        else:
            self.nCrossSectionNormal = -normal
            self.nCrossSectionTangentWidth = rt
            self.nCrossSectionTangentThickness = fwd

        half = brush.PressuredSize(knot.smoothedPressure) * 0.5
        self.widthVectorToEdge = self.nCrossSectionTangentWidth * half
        self.widthVectorToBevel = self.widthVectorToEdge * brush.m_bevelRatio
        self.thicknessVectorToEdge = self.nCrossSectionTangentThickness * half
        self.thicknessVectorToBevel = self.thicknessVectorToEdge * brush.m_bevelRatio
        self.capNormalOffset = self.nStrokeTangent * min(
            1.0 - brush.m_bevelRatio, brush.kMaxCapForwardRatio
        )


class Square3DPrintBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/Square3DPrintBrush.cs."""

    PREFAB_CLASS = "Square3DPrintBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/Square3DPrintBrush.cs"

    kRingDenseDistanceMeters_LS = 0.005
    kRingSparseDistanceMeters_LS = 0.1
    kMaxCapForwardRatio = 0.01
    kMinDistKnotsMeters_LS = 0.003
    kSwingBreakValue = 0.940
    kTwistBreakValue = 0.940
    kIndicatorPlaneBreakValue = 0.0087
    kNumCapVerts = 4
    kMaxBevelVerts = 10

    kDefaultBevelSize = 0.01
    kDefaultBevelVerts = 2
    kDefaultTesselation = 1.0
    kDefaultTransparency = 255

    def __init__(self, b_can_batch: bool = True):
        super().__init__(
            b_can_batch=b_can_batch,
            upper_bound_verts_per_knot=2 * 4 * self.kMaxBevelVerts,
            b_double_sided=False,
        )
        self.m_bevelRatio: float = 0.99
        self.m_bevelVerts: int = self.kDefaultBevelVerts
        self.m_tessellation: float = self.kDefaultTesselation
        self.m_transparency: int = self.kDefaultTransparency
        self.m_debugShowSurfaceOrientation: bool = False

    @property
    def m_vertsPerRing(self) -> int:
        return 4 * self.m_bevelVerts

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_geometry.Layout = self.GetVertexLayout(desc)
        self.m_bevelRatio = 1.0 - self.kDefaultBevelSize
        self.m_bevelVerts = self.kDefaultBevelVerts
        self.m_tessellation = self.kDefaultTesselation
        self.m_transparency = self.kDefaultTransparency
        self.m_debugShowSurfaceOrientation = bool(desc.m_debugShowSurfaceOrientation)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            bUseColors=True,
            bUseNormals=False,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        ringDistMetres_LS = lerp(
            self.kRingSparseDistanceMeters_LS,
            self.kRingDenseDistanceMeters_LS,
            self.m_tessellation,
        )
        minKnotDistMetres_PS = 0.001
        maxKnotDistMetres_PS = 0.05
        ringDistMin_LS = minKnotDistMetres_PS * self.POINTER_TO_LOCAL * METERS_TO_UNITS
        ringDistMax_LS = maxKnotDistMetres_PS * self.POINTER_TO_LOCAL * METERS_TO_UNITS
        ringDist_LS = ringDistMetres_LS * METERS_TO_UNITS
        return clamp(ringDist_LS, ringDistMin_LS, ringDistMax_LS)

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        start = iKnot0 - 1 if self.m_knots[iKnot0 - 1].HasGeometry else iKnot0
        if self.OnChanged_FrameKnots(start):
            start = max(1, start - 1)
        self.OnChanged_MakeGeometry(start)
        self.ResizeGeometry()

    control_points_changed = ControlPointsChanged

    def OnChanged_FrameKnots(self, iKnot0: int) -> bool:
        initialKnotContainsBreak = False
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            vStroke = cur.smoothedPos - prev.smoothedPos
            cur.length = vStroke.magnitude

            prevPlaneNormal = prev.point.m_Orient * Vec3.up
            prevPlaneTangent = prev.point.m_Orient * Vec3.right
            curPlaneNormal = cur.point.m_Orient * Vec3.up
            curPlaneTangent = cur.point.m_Orient * Vec3.right

            closeToPrev = cur.length < self.kMinDistKnotsMeters_LS * METERS_TO_UNITS
            if closeToPrev or cur.length == 0.0:
                inPlane = True
                curStrokeTangent = Vec3.forward
            else:
                curStrokeTangent = vStroke / cur.length
                curNormalStrokeAlignment = Vec3.dot(curStrokeTangent, curPlaneNormal)
                inPlane = abs(curNormalStrokeAlignment) < self.kIndicatorPlaneBreakValue

            largeSwing = False
            largeTwist = False
            if prev.HasGeometry:
                largeSwing = Vec3.dot(prevPlaneNormal, curPlaneNormal) < self.kSwingBreakValue
                largeTwist = Vec3.dot(prevPlaneTangent, curPlaneTangent) < self.kTwistBreakValue

            if largeSwing or largeTwist or closeToPrev or inPlane:
                if iKnot == iKnot0:
                    initialKnotContainsBreak = True
                cur.qFrame = Quat(0.0, 0.0, 0.0, 0.0)
                cur.nRight = Vec3.zero
                cur.nSurface = Vec3.zero
                cur.nTri = 0
                cur.nVert = 0
            else:
                cur.qFrame = Quat.look_rotation(curStrokeTangent)
                cur.nRight = Vec3.zero
                cur.nSurface = Vec3.zero
                cur.nTri = 1
                cur.nVert = 1

            self.m_knots[iKnot] = cur
            prev = cur
        return initialKnotContainsBreak

    def OnChanged_MakeGeometry(self, iKnot0: int) -> None:
        self.m_Color = Color32(self.m_Color.r, self.m_Color.g, self.m_Color.b, self.m_transparency)
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            cur.iTri = prev.iTri + prev.nTri
            cur.iVert = prev.iVert + prev.nVert

            if cur.HasGeometry:
                cur.nVert = 0
                cur.nTri = 0
                curBasis = _Square3DGeometryBasis(cur, self)
                isStart = not prev.HasGeometry
                isEnd = self.IsPenultimate(iKnot)
                isFlip = self.AlignmentParityReverses(cur, prev)

                if isStart:
                    startCap = 0
                    ring0 = startCap + self.kNumCapVerts
                    self.AddStartCapVerts(cur, prev.smoothedPos, curBasis)
                    self.AddStartCapTris(cur, startCap)
                    self.AddRingVerts(cur, prev.smoothedPos, curBasis)
                    self.AddCapToRingTris(cur, ring0, startCap)
                    self.AddRingVerts(cur, cur.smoothedPos, curBasis)
                    self.AddMiddleRingTris(cur, ring0)
                    if isEnd:
                        ring1 = ring0 + self.m_vertsPerRing
                        endCap = ring1 + self.m_vertsPerRing
                        self.AddEndCapVerts(cur, cur.smoothedPos, curBasis)
                        self.AddCapToRingTris(cur, ring1, endCap)
                        self.AddEndCapTris(cur, endCap)
                else:
                    sharedRing = 0
                    cur.iVert -= self.m_vertsPerRing
                    cur.nVert += self.m_vertsPerRing
                    if isFlip:
                        prevBasis = _Square3DGeometryBasis(
                            prev, self, manually_set_stroke_tangent=curBasis.nStrokeTangent
                        )
                        self.AddRingFaceTris(cur, sharedRing, True)
                        self.AddRingVerts(cur, prev.smoothedPos, prevBasis)
                        ring0 = sharedRing + self.m_vertsPerRing
                        self.AddRingVerts(cur, cur.smoothedPos, curBasis)
                        self.AddMiddleRingTris(cur, ring0)
                        if isEnd:
                            ring1 = ring0 + self.m_vertsPerRing
                            endCap = ring1 + self.m_vertsPerRing
                            self.AddEndCapVerts(cur, cur.smoothedPos, curBasis)
                            self.AddCapToRingTris(cur, ring1, endCap)
                            self.AddEndCapTris(cur, endCap)
                    else:
                        self.AddRingVerts(cur, cur.smoothedPos, curBasis)
                        self.AddMiddleRingTris(cur, sharedRing)
                        if isEnd:
                            ring0 = sharedRing + self.m_vertsPerRing
                            endCap = ring0 + self.m_vertsPerRing
                            self.AddEndCapVerts(cur, cur.smoothedPos, curBasis)
                            self.AddCapToRingTris(cur, ring0, endCap)
                            self.AddEndCapTris(cur, endCap)

            self.m_knots[iKnot] = cur
            prev = cur

    def AddStartCapVerts(self, cur: Knot, pos: Vec3, gb: _Square3DGeometryBasis) -> None:
        self.AppendVertSquare(cur, pos + gb.widthVectorToBevel - gb.thicknessVectorToBevel - gb.capNormalOffset, self.m_Color)
        self.AppendVertSquare(cur, pos - gb.widthVectorToBevel - gb.thicknessVectorToBevel - gb.capNormalOffset, self.m_Color)
        self.AppendVertSquare(cur, pos - gb.widthVectorToBevel + gb.thicknessVectorToBevel - gb.capNormalOffset, self.m_Color)
        self.AppendVertSquare(cur, pos + gb.widthVectorToBevel + gb.thicknessVectorToBevel - gb.capNormalOffset, self.m_Color)

    def AddEndCapVerts(self, cur: Knot, pos: Vec3, gb: _Square3DGeometryBasis) -> None:
        self.AppendVertSquare(cur, pos + gb.widthVectorToBevel - gb.thicknessVectorToBevel + gb.capNormalOffset, self.m_Color)
        self.AppendVertSquare(cur, pos - gb.widthVectorToBevel - gb.thicknessVectorToBevel + gb.capNormalOffset, self.m_Color)
        self.AppendVertSquare(cur, pos - gb.widthVectorToBevel + gb.thicknessVectorToBevel + gb.capNormalOffset, self.m_Color)
        self.AppendVertSquare(cur, pos + gb.widthVectorToBevel + gb.thicknessVectorToBevel + gb.capNormalOffset, self.m_Color)

    def AddRingVerts(self, cur: Knot, pos: Vec3, gb: _Square3DGeometryBasis) -> None:
        c1 = self.m_Color
        c2 = self.m_Color
        if self.m_debugShowSurfaceOrientation:
            c1 = Color.blue.to_color32()
            c2 = Color.red.to_color32()
        self.AddBevelVerts(cur, pos, 360.0, 270.0, gb, c1)
        self.AddBevelVerts(cur, pos, 270.0, 180.0, gb, c1)
        self.AddBevelVerts(cur, pos, 180.0, 90.0, gb, c2)
        self.AddBevelVerts(cur, pos, 90.0, 0.0, gb, c2)

    def AddBevelVerts(
        self,
        cur: Knot,
        pos: Vec3,
        startAngle: float,
        stopAngle: float,
        gb: _Square3DGeometryBasis,
        c: Color32,
    ) -> None:
        midAngle = (startAngle + stopAngle) / 2.0
        bevelOrigin = (
            pos
            + gb.widthVectorToBevel * sign(math.cos(midAngle * DEG2RAD))
            + gb.thicknessVectorToBevel * sign(math.sin(midAngle * DEG2RAD))
        )
        rtInsetOuterDist = (gb.widthVectorToEdge - gb.widthVectorToBevel).magnitude
        upInsetOuterDist = (gb.thicknessVectorToEdge - gb.thicknessVectorToBevel).magnitude
        for i in range(self.m_bevelVerts):
            if self.m_bevelVerts == 1:
                t = 0.5
            else:
                t = i * (1.0 / (self.m_bevelVerts - 1))
            offset = self.EllipseOffset(
                gb.nCrossSectionTangentWidth,
                rtInsetOuterDist,
                gb.nCrossSectionTangentThickness,
                upInsetOuterDist,
                lerp(startAngle, stopAngle, t),
            )
            self.AppendVertSquare(cur, bevelOrigin + offset, c)

    def AddStartCapTris(self, cur: Knot, cap: int) -> None:
        self.AppendTri(cur, cap + 2, cap + 3, cap + 1)
        self.AppendTri(cur, cap + 1, cap + 3, cap + 0)

    def AddEndCapTris(self, cur: Knot, cap: int) -> None:
        self.AppendTri(cur, cap + 1, cap + 0, cap + 2)
        self.AppendTri(cur, cap + 2, cap + 0, cap + 3)

    def AddRingFaceTris(self, cur: Knot, ring: int, cw: bool) -> None:
        if cw:
            for i in range(2, self.m_vertsPerRing):
                self.AppendTri(cur, i + ring, i - 1 + ring, ring)
        else:
            for i in range(1, self.m_vertsPerRing - 1):
                self.AppendTri(cur, i + ring, i + 1 + ring, ring)

    def AddMiddleRingTris(self, cur: Knot, ring: int) -> None:
        vpr = self.m_vertsPerRing
        for i in range(vpr):
            i0 = i + ring
            i1 = (i + 1) % vpr + ring
            j0 = i0 + vpr
            j1 = i1 + vpr
            self.AppendQuad(cur, i1, i0, j0, j1)

    def AddCapToRingTris(self, cur: Knot, ring: int, cap: int) -> None:
        starting = ring > cap
        n = self.m_bevelVerts
        numCorners = 4
        for i in range(numCorners):
            inner = cap + i
            fanStart0 = ring + i * n
            fanEnd0 = fanStart0 + (n - 1)
            inner1 = cap + (i + 1) % numCorners
            fanStart1 = ring + ((i + 1) % numCorners) * n
            if starting:
                self.AppendFan(cur, inner, fanStart0, fanEnd0)
                self.AppendQuad(cur, inner, fanEnd0, fanStart1, inner1)
            else:
                self.AppendFan(cur, inner, fanEnd0, fanStart0)
                self.AppendQuad(cur, fanEnd0, inner, inner1, fanStart1)

    def AppendQuad(self, cur: Knot, v0: int, v1: int, v2: int, v3: int) -> None:
        self.AppendTri(cur, v0, v1, v3)
        self.AppendTri(cur, v3, v1, v2)

    def AppendFan(self, cur: Knot, pivot: int, start: int, end: int) -> None:
        numTris = abs(end - start)
        dv = 1 if end > start else -1
        for i in range(numTris):
            v0 = start + i * dv
            v1 = v0 + dv
            self.AppendTri(cur, pivot, v0, v1)

    @staticmethod
    def EllipseOffset(rt: Vec3, halfRt: float, up: Vec3, halfUp: float, theta: float) -> Vec3:
        rad = DEG2RAD * theta
        return rt * (halfRt * math.cos(rad)) + up * (halfUp * math.sin(rad))

    def AppendVertSquare(self, k: Knot, v: Vec3, c: Color32) -> None:
        i = k.iVert + k.nVert
        k.nVert += 1
        geom = self.m_geometry
        if i == len(geom.m_Vertices):
            geom.m_Vertices.append(v)
            geom.m_Colors.append(c)
        else:
            geom.m_Vertices[i] = v
            geom.m_Colors[i] = c

    def AppendTri(self, k: Knot, t0: int, t1: int, t2: int) -> None:
        i = (k.iTri + k.nTri) * 3
        k.nTri += 1
        tris = self.m_geometry.m_Tris
        v0 = k.iVert + t0
        v1 = k.iVert + t1
        v2 = k.iVert + t2
        if i == len(tris):
            tris.extend((v0, v1, v2))
        else:
            tris[i + 0] = v0
            tris[i + 1] = v1
            tris[i + 2] = v2

    def IsPenultimate(self, iKnot: int) -> bool:
        return iKnot + 1 == len(self.m_knots) or not self.m_knots[iKnot + 1].HasGeometry

    @staticmethod
    def AlignmentParityReverses(cur: Knot, prev: Knot) -> bool:
        prev_n = prev.point.m_Orient * Vec3.up
        prev_t = prev.qFrame * Vec3.forward
        cur_n = cur.point.m_Orient * Vec3.up
        cur_t = cur.qFrame * Vec3.forward
        return (Vec3.dot(prev_n, prev_t) > 0.0) ^ (Vec3.dot(cur_n, cur_t) > 0.0)


class PrintableBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/PrintableBrush.cs."""

    PREFAB_CLASS = "PrintableBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/PrintableBrush.cs"

    BR = 0
    BL = 1
    BT = 2
    BB = 3
    FR = 4
    FL = 5
    FT = 6
    FB = 7

    kSolidMinLengthMeters_PS = 0.002
    kMinMoveLengthMeters_PS = 5e-4
    kBreakAngleScalar = 2.0
    kSolidAspectRatio = 0.2
    kCrossSectionAspectRatio = 0.375
    kInitialEnvelope = 0.8
    kFinalEnvelope = 0.3

    def __init__(self):
        super().__init__(
            b_can_batch=True,
            upper_bound_verts_per_knot=4,
            b_double_sided=False,
        )
        self.m_UseEnvelope: bool = False
        self._opaque_color_cache = None

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_geometry.Layout = self.GetVertexLayout(desc)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            texcoord0=TexcoordInfo(2, Semantic.Unspecified),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            self.kSolidMinLengthMeters_PS * self.POINTER_TO_LOCAL * METERS_TO_UNITS
            + self.PressuredSize(pressure01) * self.kSolidAspectRatio
        )

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        self.OnChanged_FrameKnots(iKnot0)
        self.OnChanged_SetEnvelope(iKnot0)
        self.ResizeGeometry()
        start = iKnot0 - 1 if self.m_knots[iKnot0 - 1].HasGeometry else iKnot0
        self.OnChanged_MakeGeometry(start)

    control_points_changed = ControlPointsChanged

    def _set_knot_envelope(self, i: int, width: float) -> None:
        k = self.m_knots[i]
        k.qFrame = Quat(width, k.qFrame.y, k.qFrame.z, k.qFrame.w)
        self.m_knots[i] = k

    def OnChanged_SetEnvelope(self, iKnot0: int) -> None:
        i0 = 0
        n = len(self.m_knots)
        while i0 < n:
            i1 = i0 + 1
            totalLength = 0.0
            while i1 < n and self.m_knots[i1].HasGeometry:
                totalLength += self.m_knots[i1].length
                i1 += 1

            self._set_knot_envelope(i0, self.kInitialEnvelope)

            if i0 + 1 < i1:
                totalLength -= self.m_knots[i0 + 1].length
                self._set_knot_envelope(i0 + 1, 1.0)
                curLength = 0.0
                for i in range(i0 + 2, i1):
                    curLength += self.m_knots[i].length
                    t = 1.0 if curLength >= totalLength else (curLength / totalLength)
                    self._set_knot_envelope(i, (1.0 - t) + self.kFinalEnvelope * t)

            i0 = i1

    def OnChanged_FrameKnots(self, iKnot0: int) -> None:
        minMove = self.kMinMoveLengthMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            shouldBreak = False
            vMove = cur.point.m_Pos - prev.point.m_Pos
            cur.length = vMove.magnitude

            if cur.length < minMove:
                shouldBreak = True
                nMove = Vec3.zero
            else:
                nMove = vMove / cur.length

            if not shouldBreak:
                vPreferredRight = (
                    Vec3.cross(cur.point.m_Orient * Vec3.forward, nMove)
                    if self.m_Desc.m_BackIsInvisible
                    else prev.nRight
                )
                cur.nRight, cur.nSurface = self.ComputeSurfaceFrameNew(
                    vPreferredRight, nMove, cur.point.m_Orient
                )

                if prev.HasGeometry and iKnot >= 2:
                    ps = self.PressuredSize(cur.smoothedPressure)
                    if ps > 0.0:
                        fWidthHeightRatio = cur.length / ps
                        fBreakAngle = (
                            math.atan(fWidthHeightRatio) * RAD2DEG * self.kBreakAngleScalar
                        )
                    else:
                        fBreakAngle = 90.0 * self.kBreakAngleScalar
                    vPrevMove = prev.point.m_Pos - self.m_knots[iKnot - 2].point.m_Pos
                    if Vec3.angle(vPrevMove, vMove) > fBreakAngle:
                        shouldBreak = True

            if shouldBreak:
                cur.nRight = Vec3.zero
                cur.nSurface = Vec3.zero
                cur.startsGeometry = False
                cur.endsGeometry = False

                if prev.HasGeometry and not prev.endsGeometry:
                    prev.endsGeometry = True
                    prev.nTri += 2
                    self.m_knots[iKnot - 1] = prev

                cur.iTri = prev.iTri + prev.nTri
                cur.iVert = prev.iVert + prev.nVert
                cur.nTri = 0
                cur.nVert = 0
            else:
                if prev.HasGeometry and prev.endsGeometry:
                    prev.endsGeometry = False
                    prev.nTri -= 2
                    self.m_knots[iKnot - 1] = prev

                cur.startsGeometry = not prev.HasGeometry
                cur.endsGeometry = False
                cur.nVert = 8
                cur.nTri = 8
                cur.iTri = prev.iTri + prev.nTri
                if cur.startsGeometry:
                    cur.iVert = prev.iVert + prev.nVert
                    cur.nTri += 2
                else:
                    cur.iVert = prev.iVert + prev.nVert - 4

            self.m_knots[iKnot] = cur
            prev = cur

        if prev.HasGeometry and not prev.endsGeometry:
            prev.endsGeometry = True
            prev.nTri += 2
            self.m_knots[len(self.m_knots) - 1] = prev

    def OnChanged_MakeGeometry(self, iKnot0: int) -> None:
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            if cur.HasGeometry:
                nTri = 0
                # Top quads
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BT, self.BL, self.FT); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.FT, self.BL, self.FL); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BT, self.FT, self.BR); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BR, self.FT, self.FR); nTri += 1
                # Bottom quads
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BB, self.FB, self.BL); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BL, self.FB, self.FL); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.BB, self.BR, self.FB); nTri += 1
                self.SetTri(cur.iTri, cur.iVert, nTri, self.FB, self.BR, self.FR); nTri += 1
                # Endcaps
                if cur.startsGeometry:
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.BT, self.BR, self.BL); nTri += 1
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.BL, self.BR, self.BB); nTri += 1
                if cur.endsGeometry:
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.FT, self.FL, self.FR); nTri += 1
                    self.SetTri(cur.iTri, cur.iVert, nTri, self.FR, self.FL, self.FB); nTri += 1

                if cur.startsGeometry:
                    size = self.PressuredSize(prev.smoothedPressure) * prev.qFrame.x
                    halfR = cur.nRight * (size / 2.0)
                    halfU = cur.nSurface * ((size / 2.0) * self.kCrossSectionAspectRatio)
                    p = prev.point.m_Pos
                    self.MySetVert(cur.iVert, self.BR, p + halfR, cur.nRight)
                    self.MySetVert(cur.iVert, self.BL, p - halfR, -cur.nRight)
                    self.MySetVert(cur.iVert, self.BT, p + halfU, cur.nSurface)
                    self.MySetVert(cur.iVert, self.BB, p - halfU, -cur.nSurface)

                size = self.PressuredSize(cur.smoothedPressure) * cur.qFrame.x
                halfR = cur.nRight * (size / 2.0)
                halfU = cur.nSurface * ((size / 2.0) * self.kCrossSectionAspectRatio)
                p = cur.point.m_Pos
                self.MySetVert(cur.iVert, self.FR, p + halfR, cur.nRight)
                self.MySetVert(cur.iVert, self.FL, p - halfR, -cur.nRight)
                self.MySetVert(cur.iVert, self.FT, p + halfU, cur.nSurface)
                self.MySetVert(cur.iVert, self.FB, p - halfU, -cur.nSurface)

            prev = cur

    def MySetVert(self, iVert: int, vp: int, v: Vec3, n: Vec3) -> None:
        i = iVert + vp * self.NS
        geom = self.m_geometry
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
        geom.m_Vertices[i] = v
        geom.m_Normals[i] = n
        geom.m_Colors[i] = color
        geom.m_Texcoord0.v2[i] = _HALF_UV


__all__ = ["SquareBrush", "Square3DPrintBrush", "PrintableBrush"]
