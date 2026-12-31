"""Port of Assets/Scripts/Brushes/TubeBrush.cs."""

from __future__ import annotations

import math
from typing import List, Optional

from ..geometry_pool import Semantic, TexcoordInfo, VertexLayout
from ..math3d import (
    Color32,
    Quat,
    Vec2,
    Vec3,
    Vec4,
    clamp01,
    compute_minimal_rotation_frame,
    lerp,
    sign,
)
from .base import METERS_TO_UNITS
from .geometry_brush import GeometryBrush, Knot

try:
    from .._cy_accel import (
        tube_make_cap_verts_cy as _tube_cap_cy,
        tube_make_closed_circle_hard_cy as _tube_hard_cy,
        tube_make_closed_circle_soft_cy as _tube_soft_cy,
        tube_modify_silhouette_segment_cy as _tube_silhouette_cy,
        tube_stretch_uvs_segment_cy as _tube_stretch_cy,
    )
except ImportError:
    _tube_cap_cy = None
    _tube_hard_cy = None
    _tube_soft_cy = None
    _tube_silhouette_cy = None
    _tube_stretch_cy = None

TWOPI = 2.0 * math.pi


class LoftedProfile:
    """Port of TubeBrush.LoftedProfile (smooth partial-progress taper)."""

    kNumEndKnots = 5
    kMinKnotCount = 3

    def __init__(
        self,
        brush: "TubeBrush",
        firstKnotIndex: int,
        lastKnotIndex: int,
        totalLength: float,
        lastLength: float,
        knots: List[Knot],
    ):
        spawn = brush.GetSpawnInterval(knots[lastKnotIndex].smoothedPressure)
        if spawn == 0.0:
            progress = 1.0 if lastLength > 0.0 else 0.0
        else:
            progress = lastLength / spawn
        self.partialProgress = clamp01(progress)
        self.knotCount = lastKnotIndex - firstKnotIndex + 1

    def ComputeCurve(
        self,
        iKnot: int,
        firstKnotIndex: int,
        lastKnotIndex: int,
        t: float,
        tPrev: float,
    ) -> float:
        if self.knotCount < self.kMinKnotCount:
            return 0.0

        halfCount = math.ceil(
            min(self.kNumEndKnots, self.knotCount / 2.0)
        )
        nextHalfCount = math.ceil(
            min(self.kNumEndKnots, (self.knotCount + 1) / 2.0)
        )

        localIndex = iKnot - firstKnotIndex
        reverseIndex = self.knotCount - localIndex - 1
        nextReverseIndex = (self.knotCount + 1) - localIndex - 1

        curValue = 1.0
        nextValue = 1.0
        if localIndex < halfCount:
            curValue = localIndex / (halfCount - 1.0)
        elif reverseIndex < halfCount:
            curValue = max(0.0, reverseIndex - 1.0) / max(
                1.0, halfCount - 1.0
            )
        if localIndex < nextHalfCount:
            nextValue = localIndex / (nextHalfCount - 1.0)
        elif nextReverseIndex < nextHalfCount:
            nextValue = max(0.0, nextReverseIndex - 1.0) / max(
                1.0, nextHalfCount - 1.0
            )

        curValue = lerp(curValue, nextValue, 0.185)
        curValue = lerp(curValue, nextValue, self.partialProgress)
        atten = clamp01(
            (self.knotCount - self.kMinKnotCount + self.partialProgress)
            / (self.kNumEndKnots * 2.0 - self.kMinKnotCount)
        )
        curValue *= atten
        return clamp01(curValue)

    compute_curve = ComputeCurve


class TubeBrush(GeometryBrush):
    PREFAB_CLASS = "TubeBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/TubeBrush.cs"

    kMinimumMoveMeters_PS = 5e-4
    kUpperBoundVertsPerKnot = 12
    kBreakAngleScalar = 3.0
    kSolidAspectRatio = 0.2

    UVStyle_Distance = 0
    UVStyle_Stretch = 1

    ShapeModifier_None = 0
    ShapeModifier_DoubleSidedTaper = 1
    ShapeModifier_Sin = 2
    ShapeModifier_Comet = 3
    ShapeModifier_Taper = 4
    ShapeModifier_Petal = 5

    def __init__(self, b_can_batch: bool = True):
        super().__init__(
            b_can_batch=b_can_batch,
            upper_bound_verts_per_knot=self.kUpperBoundVertsPerKnot * 2,
            b_double_sided=False,
        )
        self.m_CapAspect = 0.8
        self.m_PointsInClosedCircle = 8
        self.m_EndCaps = True
        self.m_HardEdges = False
        self.m_uvStyle = self.UVStyle_Distance
        self.m_ShapeModifier = self.ShapeModifier_None
        self.m_TaperScalar = 1.0
        self.m_PetalDisplacementAmt = 0.5
        self.m_PetalDisplacementExp = 3.0
        self.m_BreakAngleMultiplier = 2.0

        self.m_VertsInClosedCircle = 0
        self.m_VertsInCap = 0
        self.m_Displacements: Optional[List[Vec3]] = None

    def InitBrush(self, desc, localPointerXf):
        self.m_CapAspect = float(
            getattr(desc, "m_CapAspect", self.m_CapAspect)
        )
        self.m_PointsInClosedCircle = int(
            getattr(desc, "m_PointsInClosedCircle", self.m_PointsInClosedCircle)
        )
        self.m_EndCaps = bool(getattr(desc, "m_EndCaps", self.m_EndCaps))
        self.m_HardEdges = bool(
            getattr(desc, "m_HardEdges", self.m_HardEdges)
        )
        self.m_uvStyle = int(getattr(desc, "m_uvStyle", self.m_uvStyle))
        self.m_ShapeModifier = int(
            getattr(desc, "m_ShapeModifier", self.m_ShapeModifier)
        )
        self.m_TaperScalar = float(
            getattr(desc, "m_TaperScalar", self.m_TaperScalar)
        )
        self.m_PetalDisplacementAmt = float(
            getattr(
                desc, "m_PetalDisplacementAmt", self.m_PetalDisplacementAmt
            )
        )
        self.m_PetalDisplacementExp = float(
            getattr(
                desc, "m_PetalDisplacementExp", self.m_PetalDisplacementExp
            )
        )
        self.m_BreakAngleMultiplier = float(
            getattr(
                desc, "m_BreakAngleMultiplier", self.m_BreakAngleMultiplier
            )
        )

        super().InitBrush(desc, localPointerXf)
        self.m_geometry.Layout = self.GetVertexLayout(desc)

        if self.m_ShapeModifier != self.ShapeModifier_None:
            self.m_Displacements = []

        if self.m_HardEdges:
            self.m_VertsInClosedCircle = self.m_PointsInClosedCircle * 2
        else:
            self.m_VertsInClosedCircle = self.m_PointsInClosedCircle + 1
        if self.m_EndCaps:
            self.m_VertsInCap = self.m_PointsInClosedCircle
        else:
            self.m_VertsInCap = 0

        assert self.m_PointsInClosedCircle > 2
        assert self.m_VertsInClosedCircle <= self.kUpperBoundVertsPerKnot

    init_brush = InitBrush

    def ResetBrushForPreview(self, localPointerXf):
        super().ResetBrushForPreview(localPointerXf)
        if self.m_Displacements is not None:
            self.m_Displacements.clear()

    reset_brush_for_preview = ResetBrushForPreview

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            self.m_Desc.m_SolidMinLengthMeters_PS
            * self.POINTER_TO_LOCAL
            * METERS_TO_UNITS
            + self.PressuredSize(pressure01) * self.kSolidAspectRatio
        )

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        start = (
            iKnot0 - 1 if self.m_knots[iKnot0 - 1].HasGeometry else iKnot0
        )
        if self.OnChanged_FrameKnots(start):
            start = max(1, start - 1)
        self.OnChanged_MakeGeometry(start)
        self.ResizeGeometry()

        if self.m_uvStyle == self.UVStyle_Stretch:
            self.OnChanged_StretchUVs(start)
        if self.m_ShapeModifier != self.ShapeModifier_None:
            self.OnChanged_ModifySilhouette(start)

    control_points_changed = ControlPointsChanged

    def OnChanged_FrameKnots(self, iKnot0: int) -> bool:
        initialKnotContainsBreak = False
        prev = self.m_knots[iKnot0 - 1]
        minMove = (
            self.kMinimumMoveMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
        )
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            shouldBreak = False
            vMove = cur.smoothedPos - prev.smoothedPos
            cur.length = vMove.magnitude
            if cur.length < minMove:
                shouldBreak = True
            else:
                nTangent = vMove / cur.length
                cur.qFrame = compute_minimal_rotation_frame(
                    nTangent, prev.Frame, cur.point.m_Orient
                )
                if prev.HasGeometry and not self.m_PreviewMode:
                    fWidthHeightRatio = cur.length / self.PressuredSize(
                        cur.smoothedPressure
                    )
                    fBreakAngle = (
                        math.atan(fWidthHeightRatio)
                        * (180.0 / math.pi)
                        * self.m_BreakAngleMultiplier
                    )
                    angle = Quat.angle(prev.qFrame, cur.qFrame)
                    if angle > fBreakAngle:
                        shouldBreak = True

            if shouldBreak:
                cur.qFrame = Quat(0.0, 0.0, 0.0, 0.0)
                cur.nRight = Vec3.zero
                cur.nSurface = Vec3.zero
                if iKnot == iKnot0:
                    initialKnotContainsBreak = True
            else:
                cur.nRight = cur.qFrame * Vec3.right
                cur.nSurface = cur.qFrame * Vec3.up
            cur.nTri = 0 if shouldBreak else 1
            cur.nVert = 0 if shouldBreak else 1
            self.m_knots[iKnot] = cur
            prev = cur
        return initialKnotContainsBreak

    def OnChanged_MakeGeometry(self, iKnot0: int):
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
                isEnd = self.IsPenultimate(iKnot)

                # Verts, back half
                if isStart:
                    random01 = self.m_rng.In01(int(cur.iVert) - 1)
                    u0 = random01
                    numV = self.m_Desc.m_TextureAtlasV
                    iAtlas = int(random01 * 3331) % numV
                    v0 = iAtlas / float(numV)
                    v1 = (iAtlas + 1) / float(numV)

                    prevSize = self.PressuredSize(prev.smoothedPressure)
                    prevRadius = prevSize / 2.0
                    prevCircumference = TWOPI * prevRadius
                    prevURate = (
                        self.m_Desc.m_TileRate / prevCircumference
                        if prevCircumference != 0.0
                        else math.inf
                    )
                    if self.m_EndCaps:
                        self.MakeCapVerts(
                            cur,
                            self.m_PointsInClosedCircle,
                            prev.smoothedPos
                            - fwd * prevRadius * self.m_CapAspect,
                            prev.smoothedPos,
                            prevRadius,
                            u0,
                            v0,
                            v1,
                            -prevURate,
                            up,
                            rt,
                            fwd,
                        )
                    self.MakeClosedCircle(
                        cur,
                        prev.smoothedPos,
                        prevRadius,
                        self.m_PointsInClosedCircle,
                        up,
                        rt,
                        fwd,
                        u0,
                        v0,
                        v1,
                    )
                else:
                    cur.iVert -= self.m_VertsInClosedCircle
                    cur.nVert += self.m_VertsInClosedCircle
                    if self.m_HardEdges:
                        iEdgeLoopStart = cur.iVert + 1
                        iEdgeLoopEnd = cur.iVert
                    else:
                        iEdgeLoopStart = cur.iVert
                        iEdgeLoopEnd = (
                            cur.iVert + self.m_VertsInClosedCircle - 1
                        )
                    if self.m_Desc.m_TubeStoreRadiusInTexcoord0Z:
                        u0v0 = self.m_geometry.m_Texcoord0.v3[iEdgeLoopStart]
                        u0 = u0v0.x
                        v0 = u0v0.y
                        v1 = self.m_geometry.m_Texcoord0.v3[iEdgeLoopEnd].y
                    else:
                        u0v0 = self.m_geometry.m_Texcoord0.v2[iEdgeLoopStart]
                        u0 = u0v0.x
                        v0 = u0v0.y
                        v1 = self.m_geometry.m_Texcoord0.v2[iEdgeLoopEnd].y

                # Verts, front half
                size = self.PressuredSize(cur.smoothedPressure)
                radius = size / 2.0
                circumference = TWOPI * radius
                uRate = (
                    self.m_Desc.m_TileRate / circumference
                    if circumference != 0.0
                    else math.inf
                )
                u1 = u0 + cur.length * uRate
                self.MakeClosedCircle(
                    cur,
                    cur.smoothedPos,
                    radius,
                    self.m_PointsInClosedCircle,
                    up,
                    rt,
                    fwd,
                    u1,
                    v0,
                    v1,
                )
                if isEnd and self.m_EndCaps:
                    self.MakeCapVerts(
                        cur,
                        self.m_PointsInClosedCircle,
                        cur.smoothedPos + fwd * radius * self.m_CapAspect,
                        cur.smoothedPos,
                        radius,
                        u1,
                        v0,
                        v1,
                        uRate,
                        up,
                        rt,
                        fwd,
                    )

                # Tris
                BC = self.m_VertsInCap if isStart else 0
                FC = BC + self.m_VertsInClosedCircle

                # Backcap
                if isStart:
                    CAP = 0
                    if self.m_HardEdges:
                        for i in range(self.m_VertsInCap):
                            j = i * 2 + 1
                            ii = (j + 1) % self.m_VertsInClosedCircle
                            self.AppendTri(cur, CAP + i, BC + j, BC + ii)
                    else:
                        for i in range(self.m_VertsInCap):
                            ii = i + 1
                            self.AppendTri(cur, CAP + i, BC + i, BC + ii)

                # Cylinder
                if self.m_HardEdges:
                    for i in range(self.m_PointsInClosedCircle):
                        j = i * 2 + 1
                        ii = (j + 1) % self.m_VertsInClosedCircle
                        self.AppendTri(cur, BC + j, FC + j, BC + ii)
                        self.AppendTri(cur, BC + ii, FC + j, FC + ii)
                else:
                    for i in range(self.m_VertsInClosedCircle - 1):
                        ii = i + 1
                        self.AppendTri(cur, BC + i, FC + i, BC + ii)
                        self.AppendTri(cur, BC + ii, FC + i, FC + ii)

                # Front cap
                if isEnd:
                    CAP = FC + self.m_VertsInClosedCircle
                    if self.m_HardEdges:
                        for i in range(self.m_VertsInCap):
                            j = i * 2 + 1
                            ii = (j + 1) % self.m_VertsInClosedCircle
                            self.AppendTri(cur, CAP + i, FC + ii, FC + j)
                    else:
                        for i in range(self.m_VertsInCap):
                            ii = i + 1
                            self.AppendTri(cur, CAP + i, FC + ii, FC + i)
            self.m_knots[iKnot] = cur
            prev = cur

    def OnChanged_StretchUVs(self, iChangedKnot: int):
        knotSegmentStart = iChangedKnot
        while self.m_knots[knotSegmentStart - 1].HasGeometry:
            knotSegmentStart -= 1
        while True:
            knotPastSegmentEnd = self.ModifyStretchUVsOfSegment(
                knotSegmentStart
            )
            if knotPastSegmentEnd >= len(self.m_knots):
                break
            knotSegmentStart = knotPastSegmentEnd

    def ModifyStretchUVsOfSegment(self, initialSegmentKnot: int) -> int:
        if _tube_stretch_cy is not None:
            return _tube_stretch_cy(
                self.m_knots,
                self.m_geometry,
                initialSegmentKnot,
                bool(self.m_Desc.m_TubeStoreRadiusInTexcoord0Z),
            )
        totalNumKnots = 0
        endSegmentKnot = initialSegmentKnot
        while endSegmentKnot < len(self.m_knots):
            cur = self.m_knots[endSegmentKnot]
            if not cur.HasGeometry:
                break
            totalNumKnots += 1
            endSegmentKnot += 1

        numKnots = 0
        for iKnot in range(initialSegmentKnot, endSegmentKnot):
            cur = self.m_knots[iKnot]
            u = (
                numKnots / float(totalNumKnots)
                if totalNumKnots != 0
                else 0.0
            )
            numVerts = cur.nVert
            for i in range(numVerts):
                vert = cur.iVert + i
                if self.m_Desc.m_TubeStoreRadiusInTexcoord0Z:
                    tmp = self.m_geometry.m_Texcoord0.v3[vert]
                    self.m_geometry.m_Texcoord0.v3[vert] = Vec3(
                        u, tmp.y, tmp.z
                    )
                else:
                    tmp = self.m_geometry.m_Texcoord0.v2[vert]
                    self.m_geometry.m_Texcoord0.v2[vert] = Vec2(u, tmp.y)
            numKnots += 1
        return endSegmentKnot + 1

    def OnChanged_ModifySilhouette(self, iChangedKnot: int):
        knotSegmentStart = iChangedKnot
        while self.m_knots[knotSegmentStart - 1].HasGeometry:
            knotSegmentStart -= 1
        while True:
            knotPastSegmentEnd = self.ModifySilhouetteOfSegment(
                knotSegmentStart
            )
            if knotPastSegmentEnd >= len(self.m_knots):
                break
            knotSegmentStart = knotPastSegmentEnd

    def ModifySilhouetteOfSegment(self, initialSegmentKnot: int) -> int:
        if _tube_silhouette_cy is not None:
            petalAmtCacheValue = (
                self.m_PetalDisplacementAmt * self.POINTER_TO_LOCAL * self.m_BaseSize_PS
            )
            return _tube_silhouette_cy(
                self,
                self.m_knots,
                self.m_geometry,
                self.m_Displacements,
                initialSegmentKnot,
                self.m_ShapeModifier,
                self.m_EndCaps,
                self.m_VertsInCap,
                self.m_VertsInClosedCircle,
                self.m_TaperScalar,
                petalAmtCacheValue,
                self.m_PetalDisplacementExp,
            )
        totalLength = 0.0
        endSegmentKnot = initialSegmentKnot
        while endSegmentKnot < len(self.m_knots):
            cur = self.m_knots[endSegmentKnot]
            if not cur.HasGeometry:
                break
            totalLength += cur.length
            endSegmentKnot += 1

        petalAmtCacheValue = (
            self.m_PetalDisplacementAmt * self.POINTER_TO_LOCAL * self.m_BaseSize_PS
        )
        lofted = None
        if self.m_ShapeModifier == self.ShapeModifier_DoubleSidedTaper:
            lastLength = self.DistanceFromKnot(
                max(0, endSegmentKnot - 2),
                self.m_knots[endSegmentKnot - 1].point.m_Pos,
            )
            lofted = LoftedProfile(
                self,
                initialSegmentKnot,
                endSegmentKnot - 1,
                totalLength,
                lastLength,
                self.m_knots,
            )

        distance = 0.0
        for iKnot in range(initialSegmentKnot, endSegmentKnot):
            cur = self.m_knots[iKnot]
            prev = self.m_knots[iKnot - 1]
            isStart = not prev.HasGeometry
            isEnd = self.IsPenultimate(iKnot)
            tPrev = distance / totalLength if totalLength != 0.0 else 0.0
            distance += cur.length
            t = distance / totalLength if totalLength != 0.0 else 0.0

            numVerts = cur.nVert
            for i in range(numVerts):
                vert = cur.iVert + i
                radius = self.PressuredSize(cur.smoothedPressure) / 2.0
                dir = self.m_Displacements[vert]

                if self.m_EndCaps:
                    if isStart and i < self.m_VertsInCap:
                        continue
                    bEndCapGeometryIsComplete = (
                        self.m_VertsInClosedCircle * 2 + self.m_VertsInCap
                    ) == numVerts
                    if (
                        isEnd
                        and bEndCapGeometryIsComplete
                        and i >= self.m_VertsInClosedCircle * 2
                    ):
                        continue

                curve = 0.0
                offset = Vec3.zero
                if self.m_ShapeModifier == self.ShapeModifier_DoubleSidedTaper:
                    curve = lofted.ComputeCurve(
                        iKnot,
                        initialSegmentKnot,
                        endSegmentKnot - 1,
                        t,
                        tPrev,
                    )
                elif self.m_ShapeModifier == self.ShapeModifier_Sin:
                    curve = abs(math.sin(t * math.pi))
                elif self.m_ShapeModifier == self.ShapeModifier_Comet:
                    curve = math.sin(t * 1.5 + 1.55)
                elif self.m_ShapeModifier == self.ShapeModifier_Taper:
                    curve = self.m_TaperScalar * (1.0 - t)
                elif self.m_ShapeModifier == self.ShapeModifier_Petal:
                    curve = abs(math.sin(t * math.pi))
                    displacement = math.pow(t, self.m_PetalDisplacementExp)
                    offset = (
                        self.m_geometry.m_Normals[vert]
                        * displacement
                        * petalAmtCacheValue
                        * cur.smoothedPressure
                    )
                self.m_geometry.m_Vertices[vert] = (
                    offset + cur.smoothedPos + radius * dir * curve
                )
        return endSegmentKnot + 1

    def MakeCapVerts(
        self,
        k: Knot,
        numPoints: int,
        tip: Vec3,
        circleCenter: Vec3,
        radius: float,
        u0: float,
        v0: float,
        v1: float,
        uRate: float,
        up: Vec3,
        rt: Vec3,
        fwd: Vec3,
    ):
        if _tube_cap_cy is not None:
            _tube_cap_cy(
                k, self.m_geometry, self.m_Displacements, self.m_ShapeModifier,
                numPoints, tip, circleCenter, radius,
                u0, v0, v1, uRate, up, rt, fwd,
                self.m_Color, self.m_HardEdges,
            )
            return
        diagonal = ((circleCenter + up * radius) - tip).magnitude
        u = u0 + uRate * diagonal
        fwdNormal = (
            fwd * sign(Vec3.dot(tip - circleCenter, fwd))
        )
        for i in range(numPoints):
            t = (i + 0.5) / numPoints
            theta = TWOPI * t
            tan = up * (-math.cos(theta)) + rt * (-math.sin(theta))
            uv = Vec2(u, lerp(v0, v1, t))
            normal = fwdNormal
            if self.m_HardEdges:
                normal = up * (-math.cos(theta)) + rt * (-math.sin(theta))
            self.AppendVert(k, tip, normal.normalized, self.m_Color, tan, uv, 0.0)
            self.AppendDisplacement(k, fwdNormal)

    def MakeClosedCircle(
        self,
        k: Knot,
        center: Vec3,
        radius: float,
        numPoints: int,
        up: Vec3,
        rt: Vec3,
        fwd: Vec3,
        u: float,
        v0: float,
        v1: float,
    ):
        if self.m_HardEdges:
            self.MakeClosedCircleHardEdges(
                k, center, radius, numPoints, up, rt, fwd, u, v0, v1
            )
        else:
            self.MakeClosedCircleSoftEdges(
                k, center, radius, numPoints, up, rt, fwd, u, v0, v1
            )

    def MakeClosedCircleSoftEdges(
        self,
        k: Knot,
        center: Vec3,
        radius: float,
        numPoints: int,
        up: Vec3,
        rt: Vec3,
        fwd: Vec3,
        u: float,
        v0: float,
        v1: float,
    ):
        if _tube_soft_cy is not None:
            _tube_soft_cy(
                k, self.m_geometry, self.m_Displacements, self.m_ShapeModifier,
                center, radius, numPoints, up, rt, fwd, u, v0, v1, self.m_Color,
            )
            return
        numVerts = numPoints + 1
        for i in range(numVerts):
            t = float(i) / float(numVerts - 1)
            theta = 0.0 if t == 1.0 else TWOPI * t
            uv = Vec2(u, lerp(v0, v1, t))
            off = up * (-math.cos(theta)) + rt * (-math.sin(theta))
            self.AppendVert(
                k, center + radius * off, off, self.m_Color, fwd, uv, radius
            )
            self.AppendDisplacement(k, off.normalized)

    def MakeClosedCircleHardEdges(
        self,
        k: Knot,
        center: Vec3,
        radius: float,
        numPoints: int,
        up: Vec3,
        rt: Vec3,
        fwd: Vec3,
        u: float,
        v0: float,
        v1: float,
    ):
        if _tube_hard_cy is not None:
            _tube_hard_cy(
                k, self.m_geometry, self.m_Displacements, self.m_ShapeModifier,
                center, radius, numPoints, up, rt, fwd, u, v0, v1, self.m_Color,
            )
            return
        for i in range(numPoints):
            t = float(i) / float(numPoints)
            theta = 0.0 if t == 0.0 else TWOPI * t
            tan = up * (-math.cos(theta)) + rt * (-math.sin(theta))
            dTheta = TWOPI / numPoints * 0.5
            off1 = up * (-math.cos(theta)) + rt * (-math.sin(theta))
            nCur = up * (-math.cos(theta + dTheta)) + rt * (
                -math.sin(theta + dTheta)
            )
            nPrev = up * (-math.cos(theta - dTheta)) + rt * (
                -math.sin(theta - dTheta)
            )

            prevFace = (i + (numPoints - 1)) % numPoints
            v = lerp(
                v0,
                v1,
                float(prevFace) / float(numPoints) + 1.0 / numPoints,
            )
            self.AppendVert(
                k,
                center + radius * off1,
                nPrev,
                self.m_Color,
                tan,
                Vec2(u, v),
                radius,
            )
            self.AppendDisplacement(k, off1)

            currentFace = i
            v = lerp(v0, v1, float(currentFace) / float(numPoints))
            self.AppendVert(
                k,
                center + radius * off1,
                nCur,
                self.m_Color,
                tan,
                Vec2(u, v),
                radius,
            )
            self.AppendDisplacement(k, off1)

    def GetVertexLayout(self, desc) -> VertexLayout:
        radiusInZ = bool(desc.m_TubeStoreRadiusInTexcoord0Z)
        return VertexLayout(
            texcoord0=TexcoordInfo(
                3 if radiusInZ else 2,
                Semantic.XyIsUvZIsDistance if radiusInZ else Semantic.XyIsUv,
            ),
            texcoord1=TexcoordInfo(0, Semantic.Unspecified),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=True,
        )

    get_vertex_layout = GetVertexLayout

    def AppendDisplacement(self, k: Knot, v: Vec3):
        if self.m_ShapeModifier == self.ShapeModifier_None:
            return
        i = k.iVert + k.nVert - 1
        if i >= len(self.m_Displacements):
            self.m_Displacements.append(v)
        else:
            self.m_Displacements[i] = v

    def _ensure_vert_capacity(self, geom, count: int):
        while len(geom.m_Vertices) < count:
            geom.m_Vertices.append(Vec3.zero)
            if geom.m_Layout.bUseNormals:
                geom.m_Normals.append(Vec3.zero)
            if geom.m_Layout.bUseColors:
                geom.m_Colors.append(Color32(0, 0, 0, 0))
            if geom.m_Layout.bUseTangents:
                geom.m_Tangents.append(Vec4(0.0, 0.0, 0.0, 0.0))
            info = geom.m_Layout.texcoord0
            if info.size == 3:
                geom.m_Texcoord0.v3.append(Vec3.zero)
            elif info.size == 2:
                geom.m_Texcoord0.v2.append(Vec2.zero)
            elif info.size == 4:
                geom.m_Texcoord0.v4.append(Vec4(0.0, 0.0, 0.0, 0.0))
            info1 = geom.m_Layout.texcoord1
            if info1.size == 2:
                geom.m_Texcoord1.v2.append(Vec2.zero)
            elif info1.size == 3:
                geom.m_Texcoord1.v3.append(Vec3.zero)
            elif info1.size == 4:
                geom.m_Texcoord1.v4.append(Vec4(0.0, 0.0, 0.0, 0.0))

    def AppendVert(
        self,
        k: Knot,
        v: Vec3,
        n: Vec3,
        c: Color32,
        tan: Vec3,
        uv: Vec2,
        radius: float,
    ):
        i = k.iVert + k.nVert
        k.nVert += 1
        geom = self.m_geometry
        layout = geom.m_Layout
        use_v3_uv0 = layout.texcoord0.size == 3
        use_tangents = layout.bUseTangents
        if i >= len(geom.m_Vertices):
            self._ensure_vert_capacity(geom, i)
            geom.m_Vertices.append(v)
            if layout.bUseNormals:
                geom.m_Normals.append(n)
            if layout.bUseColors:
                geom.m_Colors.append(c)
            if use_v3_uv0:
                geom.m_Texcoord0.v3.append(Vec3(uv.x, uv.y, radius))
            else:
                geom.m_Texcoord0.v2.append(uv)
            if use_tangents:
                geom.m_Tangents.append(Vec4(tan.x, tan.y, tan.z, 1.0))
            info1 = layout.texcoord1
            if info1.size == 2:
                geom.m_Texcoord1.v2.append(Vec2.zero)
            elif info1.size == 3:
                geom.m_Texcoord1.v3.append(Vec3.zero)
            elif info1.size == 4:
                geom.m_Texcoord1.v4.append(Vec4(0.0, 0.0, 0.0, 0.0))
        else:
            geom.m_Vertices[i] = v
            if layout.bUseNormals:
                geom.m_Normals[i] = n
            if layout.bUseColors:
                geom.m_Colors[i] = c
            if use_v3_uv0:
                geom.m_Texcoord0.v3[i] = Vec3(uv.x, uv.y, radius)
            else:
                geom.m_Texcoord0.v2[i] = uv
            if use_tangents:
                geom.m_Tangents[i] = Vec4(tan.x, tan.y, tan.z, 1.0)

    def AppendTri(self, k: Knot, t0: int, t1: int, t2: int):
        i = (k.iTri + k.nTri) * 3
        k.nTri += 1
        geom = self.m_geometry
        vals = (k.iVert + t0, k.iVert + t1, k.iVert + t2)
        if i == len(geom.m_Tris):
            geom.m_Tris.extend(vals)
        elif i < len(geom.m_Tris):
            geom.m_Tris[i] = vals[0]
            geom.m_Tris[i + 1] = vals[1]
            geom.m_Tris[i + 2] = vals[2]
        else:
            geom.m_Tris.extend([0] * (i - len(geom.m_Tris)))
            geom.m_Tris.extend(vals)

    def IsPenultimate(self, iKnot: int) -> bool:
        return (
            iKnot + 1 == len(self.m_knots)
            or not self.m_knots[iKnot + 1].HasGeometry
        )

    is_penultimate = IsPenultimate


__all__ = ["LoftedProfile", "TubeBrush"]
