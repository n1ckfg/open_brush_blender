"""Ports of Assets/Scripts/Brushes/TetraBrush.cs and BubbleWandBrush.cs."""

from __future__ import annotations

import math
from typing import List

from ..geometry_pool import Semantic, TexcoordInfo, VertexLayout
from ..math3d import (
    Color32,
    Quat,
    RAD2DEG,
    TrTransform,
    Vec2,
    Vec3,
    Vec4,
    compute_minimal_rotation_frame,
    lerp,
)
from .base import METERS_TO_UNITS
from .geometry_brush import GeometryBrush, Knot
from .tube import TubeBrush

TWOPI = 2.0 * math.pi


class TetraBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/TetraBrush.cs."""

    PREFAB_CLASS = "TetraBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/TetraBrush.cs"

    kMinimumMove = 5e-4 * METERS_TO_UNITS
    kVertsInClosedCircle = 4
    kSolidMinLengthMeters = 0.002
    kSolidAspectRatio = 0.2

    UVStyle_Distance = 0
    UVStyle_Unitized = 1

    def __init__(self, b_can_batch: bool = True):
        super().__init__(
            b_can_batch=b_can_batch,
            upper_bound_verts_per_knot=self.kVertsInClosedCircle * 2,
            b_double_sided=False,
        )
        self.m_BreakAngleMultiplier: float = 2.0
        self.m_TextureEdgeChop: float = 0.0
        self.m_uvStyle: int = self.UVStyle_Distance

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_BreakAngleMultiplier = float(desc.m_BreakAngleMultiplier)
        self.m_TextureEdgeChop = float(desc.m_TextureEdgeChop)
        self.m_uvStyle = int(desc.m_uvStyle)
        self.m_geometry.Layout = self.GetVertexLayout(desc)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            texcoord0=TexcoordInfo(2, Semantic.Unspecified),
            texcoord1=TexcoordInfo(0, Semantic.Unspecified),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=True,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            self.kSolidMinLengthMeters * METERS_TO_UNITS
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
            vMove = cur.smoothedPos - prev.smoothedPos
            cur.length = vMove.magnitude

            if cur.length < self.kMinimumMove:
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

                if prev.HasGeometry and not self.m_PreviewMode:
                    ps = self.PressuredSize(cur.smoothedPressure)
                    if ps > 0.0:
                        fWidthHeightRatio = cur.length / ps
                        fBreakAngle = (
                            math.atan(fWidthHeightRatio)
                            * RAD2DEG
                            * self.m_BreakAngleMultiplier
                        )
                    else:
                        fBreakAngle = 90.0 * self.m_BreakAngleMultiplier
                    if Quat.angle(prev.qFrame, cur.qFrame) > fBreakAngle:
                        shouldBreak = True

            if shouldBreak:
                cur.qFrame = Quat(0.0, 0.0, 0.0, 0.0)
                cur.nRight = Vec3.zero
                cur.nSurface = Vec3.zero
            else:
                cur.nRight = cur.qFrame * Vec3.right
                cur.nSurface = cur.qFrame * Vec3.up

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

                random01 = self.m_rng.In01(cur.iVert - 1)
                u0 = 0.0 if self.m_uvStyle == self.UVStyle_Unitized else random01

                numV = max(1, int(self.m_Desc.m_TextureAtlasV))
                iAtlas = int(random01 * 3331.0) % numV
                v0 = (iAtlas + self.m_TextureEdgeChop) / float(numV)
                v1 = (iAtlas + 1.0 - self.m_TextureEdgeChop) / float(numV)

                prevSize = self.PressuredSize(prev.smoothedPressure)
                prevRadius = prevSize / 2.0

                self.MakeClosedCircle(
                    cur,
                    prev.smoothedPos,
                    prevRadius,
                    self.kVertsInClosedCircle,
                    up,
                    rt,
                    fwd,
                    u0,
                    v0,
                    v1,
                )
                self.AppendVert(cur, cur.smoothedPos, fwd, self.m_Color, fwd, Vec2.zero)

                bc = 0
                fc = bc + self.kVertsInClosedCircle
                for i in range(self.kVertsInClosedCircle - 1):
                    ii = i + 1
                    self.AppendTri(cur, bc + i, fc, bc + ii)
                self.AppendTri(cur, bc + 0, bc + 1, bc + 2)
                self.AppendTri(cur, bc + 2, bc + 3, bc + 0)

            self.m_knots[iKnot] = cur
            prev = cur

    def MakeClosedCircle(
        self,
        k: Knot,
        center: Vec3,
        radius: float,
        num: int,
        up: Vec3,
        rt: Vec3,
        fwd: Vec3,
        u: float,
        v0: float,
        v1: float,
    ) -> None:
        up = up * radius
        rt = rt * radius
        for i in range(num):
            t = float(i) / float(num - 1)
            theta = 0.0 if t == 1.0 else TWOPI * t
            if self.m_uvStyle == self.UVStyle_Unitized:
                uv = Vec2(u, float(i))
            else:
                uv = Vec2(u, lerp(v0, v1, t))
            off = up * (-math.cos(theta)) + rt * (-math.sin(theta))
            self.AppendVert(k, center + off, off.normalized, self.m_Color, fwd, uv)

    def AppendVert(
        self,
        k: Knot,
        v: Vec3,
        n: Vec3,
        c: Color32,
        tan: Vec3,
        uv: Vec2,
    ) -> None:
        i = k.iVert + k.nVert
        k.nVert += 1
        tan4 = Vec4(tan.x, tan.y, tan.z, 1.0)
        geom = self.m_geometry
        if i == len(geom.m_Vertices):
            geom.m_Vertices.append(v)
            geom.m_Normals.append(n)
            geom.m_Colors.append(c)
            geom.m_Tangents.append(tan4)
            geom.m_Texcoord0.v2.append(uv)
        else:
            geom.m_Vertices[i] = v
            geom.m_Normals[i] = n
            geom.m_Colors[i] = c
            geom.m_Tangents[i] = tan4
            geom.m_Texcoord0.v2[i] = uv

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


class BubbleWandBrush(TubeBrush):
    """Port of Assets/Scripts/Brushes/BubbleWandBrush.cs.

    Replaces Unity's ``Time.time`` with deterministic ``m_CurrentSketchTimeSeconds``
    and captures shader uniforms (``_Radius``, ``_BubbleCenter``, ``_ReleaseTime``)
    as Python attributes instead of mutating a Unity ``MeshRenderer``.
    """

    PREFAB_CLASS = "BubbleWandBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/BubbleWandBrush.cs"

    kVertsInClosedCircle = 9

    def __init__(self):
        super().__init__(b_can_batch=False)
        self.material_radius: float = 0.0
        self.material_bubble_center: Vec3 = Vec3.zero
        self.material_release_time: float = 0.0

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_geometry.Layout = self.GetVertexLayout(desc)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            texcoord0=TexcoordInfo(3, Semantic.Unspecified),
            texcoord1=TexcoordInfo(4, Semantic.Unspecified),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def ControlPointsChanged(self, iKnot0: int):
        super().ControlPointsChanged(iKnot0)
        geom = self.m_geometry
        uvws = geom.m_Texcoord0.v3
        numUvws = len(uvws)
        kvc = self.kVertsInClosedCircle
        if numUvws == 0:
            return

        denom = numUvws + 2 - kvc
        if denom != 0:
            for i in range(numUvws):
                uvw = uvws[i]
                y = (i + 1) % kvc
                u = (i + 1 - y) / float(denom)
                v = y / float(kvc - 1)
                uvws[i] = Vec3(u, v, uvw.z)

        iVert0 = self.m_knots[iKnot0].iVert
        now = float(self.m_CurrentSketchTimeSeconds)
        for i in range(iVert0, numUvws):
            uvw = uvws[i]
            uvws[i] = Vec3(uvw.x, uvw.y, now)

        verts = geom.m_Vertices
        numVerts = len(verts)
        tubeCenters: List[Vec3] = []
        radii: List[float] = []
        i = kvc - 1
        while i < numVerts - kvc + 1:
            vertexSumCircle = Vec3.zero
            for j in range(kvc - 1):
                vertexSumCircle = vertexSumCircle + verts[i + j]
            vertexSumCircle = vertexSumCircle / float(kvc - 1)
            tubeCenters.append(vertexSumCircle)
            radii.append(Vec3.distance(vertexSumCircle, verts[i]))
            i += kvc

        volume = 0.0
        for idx in range(1, len(tubeCenters)):
            volume += (
                Vec3.distance(tubeCenters[idx], tubeCenters[idx - 1])
                * math.pi
                * (radii[idx] + radii[idx - 1])
            )
        self.material_radius = (
            math.pow(0.75 * volume / math.pi, 1.0 / 3.0) if volume > 0.0 else 0.0
        )

        if numVerts > 0:
            vertexSum = Vec3.zero
            for v in verts:
                vertexSum = vertexSum + v
            self.material_bubble_center = vertexSum / float(numVerts)

    control_points_changed = ControlPointsChanged

    def FinalizeSolitaryBrush(self):
        geom = self.m_geometry
        if geom is not None and len(geom.m_Vertices) > 0:
            verts = geom.m_Vertices
            numVerts = len(verts)
            uv1 = geom.m_Texcoord1.v4
            while len(uv1) < numVerts:
                uv1.append(Vec4(0.0, 0.0, 0.0, 0.0))
            for i in range(numVerts):
                v = verts[i]
                uv1[i] = Vec4(v.x, v.y, v.z, 0.0)

            kvc = self.kVertsInClosedCircle
            if numVerts >= 2 * kvc:
                for _smoothPass in range(2):
                    for i in range(numVerts - kvc, kvc - 2, -1):
                        prevIndex = max(0, i - kvc)
                        nextIndex = min(numVerts - 1, i + kvc)
                        verts[i] = verts[prevIndex] * 0.5 + verts[nextIndex] * 0.5

                    vertexSum = Vec3.zero
                    for i in range(kvc - 1, 2 * kvc - 1):
                        vertexSum = vertexSum + verts[i]
                    vertexSum = vertexSum / float(kvc)
                    for i in range(kvc - 1):
                        verts[i] = vertexSum

                    vertexSum = Vec3.zero
                    for i in range(numVerts - 2 * kvc + 1, numVerts - kvc + 1):
                        vertexSum = vertexSum + verts[i]
                    vertexSum = vertexSum / float(kvc)
                    for i in range(numVerts - kvc + 1, numVerts):
                        verts[i] = vertexSum

            self.material_release_time = float(self.m_CurrentSketchTimeSeconds)

        return super().FinalizeSolitaryBrush()

    finalize_solitary_brush = FinalizeSolitaryBrush


__all__ = ["TetraBrush", "BubbleWandBrush"]
