"""Ports of Assets/Scripts/Brushes/HullBrush.cs and ConcaveHullBrush.cs."""

from __future__ import annotations

import math
from enum import IntEnum
from typing import List, Optional

from ..convex_hull import ConvexHull3D, HullVertex, convex_hull_3d
from ..geometry_pool import Semantic, TexcoordInfo, VertexLayout
from ..math3d import Color32, Quat, TrTransform, Vec3
from .base import METERS_TO_UNITS
from .geometry_brush import GeometryBrush, Knot

_SQRT3 = math.sqrt(3.0)


class HullBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/HullBrush.cs."""

    PREFAB_CLASS = "HullBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/HullBrush.cs"

    kToleranceMeters_PS = 1e-6

    kVerticesPerKnot_Point = 1
    kVerticesPerKnot_Tetrahedron = 4
    kDirectedSphereRingPoints = 4
    kDirectedSphereRings = 2
    kDirectedSphereRingAngleDegrees = 45.0
    kVerticesPerKnot_DirectedSphere = (
        1 + kDirectedSphereRingPoints * kDirectedSphereRings
    )

    class KnotConversion(IntEnum):
        Point = 0
        Tetrahedron = 1
        DirectedSphere = 2

    class SimplifyMode(IntEnum):
        Disabled = 0
        SimplifyAtEnd = 1
        SimplifyInteractively = 2

    def __init__(self):
        super().__init__(
            b_can_batch=True,
            upper_bound_verts_per_knot=1,
            b_double_sided=False,
        )
        self.m_Faceted: bool = False
        self.m_TrackInterior: bool = False
        self.m_KnotConversion: int = int(self.KnotConversion.Point)
        self.m_Simplification_PS: float = 0.0
        self.m_SimplifyMode: int = int(self.SimplifyMode.Disabled)
        self.m_AllVertices: List[HullVertex] = []

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_Faceted = bool(desc.m_Faceted)
        self.m_TrackInterior = bool(desc.m_TrackInterior)
        self.m_KnotConversion = int(desc.m_KnotConversion)
        self.m_Simplification_PS = float(desc.m_Simplification_PS)
        self.m_SimplifyMode = int(desc.m_SimplifyMode)
        self.SetDoubleSided(desc)
        self.m_geometry.Layout = self.GetVertexLayout(desc)
        self.CreateVerticesFromKnots(0)

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            texcoord0=TexcoordInfo(3, Semantic.XyIsUvZIsDistance),
            bUseNormals=True,
            bUseColors=True,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            float(self.m_Desc.m_SolidMinLengthMeters_PS)
            * self.POINTER_TO_LOCAL
            * METERS_TO_UNITS
        )

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        self.OnChanged_FrameKnots(iKnot0)
        self.CreateVerticesFromKnots(iKnot0)
        self.OnChanged_MakeGeometry()

    control_points_changed = ControlPointsChanged

    def ResetBrushForPreview(self, localPointerXf: TrTransform):
        super().ResetBrushForPreview(localPointerXf)
        self.CreateVerticesFromKnots(0)

    reset_brush_for_preview = ResetBrushForPreview

    def FinalizeSolitaryBrush(self):
        if (
            self.m_SimplifyMode == int(self.SimplifyMode.SimplifyAtEnd)
            and self.m_geometry is not None
            and len(self.m_knots) >= 2
        ):
            self.OnChanged_MakeGeometry(is_end=True)
        return super().FinalizeSolitaryBrush()

    finalize_solitary_brush = FinalizeSolitaryBrush

    def ResizeVertices(self, desired: int) -> None:
        if len(self.m_AllVertices) > desired:
            del self.m_AllVertices[desired:]
        else:
            while len(self.m_AllVertices) < desired:
                self.m_AllVertices.append(HullVertex())

    def OnChanged_FrameKnots(self, iKnot0: int) -> None:
        prev = self.m_knots[iKnot0 - 1]
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            vMove = cur.point.m_Pos - prev.point.m_Pos
            cur.nRight, cur.nSurface = self.ComputeSurfaceFrameNew(
                prev.nRight, vMove.normalized, cur.point.m_Orient
            )
            self.m_knots[iKnot] = cur
            prev = cur

    def GetNumVerticesPerKnot(self) -> int:
        conv = self.m_KnotConversion
        if conv == int(self.KnotConversion.Point):
            return self.kVerticesPerKnot_Point
        if conv == int(self.KnotConversion.Tetrahedron):
            return self.kVerticesPerKnot_Tetrahedron
        if conv == int(self.KnotConversion.DirectedSphere):
            return self.kVerticesPerKnot_DirectedSphere
        return 0

    def CreateVerticesFromKnots(self, iKnot0: int) -> None:
        verticesPerKnot = self.GetNumVerticesPerKnot()
        self.ResizeVertices(len(self.m_knots) * verticesPerKnot)
        conv = self.m_KnotConversion

        if conv == int(self.KnotConversion.Point):
            for iKnot in range(iKnot0, len(self.m_knots)):
                self.m_AllVertices[iKnot].set_data(self.m_knots[iKnot].point.m_Pos)

        elif conv == int(self.KnotConversion.Tetrahedron):
            hw = self.m_BaseSize_PS / _SQRT3
            for iKnot in range(iKnot0, len(self.m_knots)):
                p = self.m_knots[iKnot].point.m_Pos
                iv0 = iKnot * verticesPerKnot
                self.m_AllVertices[iv0 + 0].set_data(p + Vec3(-hw, -hw, -hw))
                self.m_AllVertices[iv0 + 1].set_data(p + Vec3(+hw, +hw, -hw))
                self.m_AllVertices[iv0 + 2].set_data(p + Vec3(+hw, -hw, +hw))
                self.m_AllVertices[iv0 + 3].set_data(p + Vec3(-hw, +hw, +hw))

        elif conv == int(self.KnotConversion.DirectedSphere):
            for iKnot in range(iKnot0, len(self.m_knots)):
                center = self.m_knots[iKnot].point.m_Pos
                if iKnot == 0:
                    for i in range(verticesPerKnot):
                        self.m_AllVertices[i].set_data(center)
                else:
                    pressure = (
                        self.m_knots[iKnot].smoothedPressure
                        if self.m_PreviewMode
                        else self.m_knots[iKnot].point.m_Pressure
                    )
                    radius = self.PressuredSize(pressure) * 0.5
                    iv0 = iKnot * verticesPerKnot
                    dir_v = (center - self.m_knots[iKnot - 1].point.m_Pos).normalized
                    ortho = self.m_knots[iKnot].nRight
                    p = dir_v * radius

                    # Tip point
                    self.m_AllVertices[iv0 + 0].set_data(center + p)

                    # Rings around the tip
                    qPhi = Quat.angle_axis(self.kDirectedSphereRingAngleDegrees, ortho)
                    qHalfTheta = Quat.angle_axis(
                        360.0 / self.kDirectedSphereRingPoints / 2.0, dir_v
                    )
                    qTheta = qHalfTheta * qHalfTheta

                    for iRing in range(self.kDirectedSphereRings):
                        p = qPhi * p
                        for i in range(self.kDirectedSphereRingPoints):
                            self.m_AllVertices[
                                iv0 + 1 + iRing * self.kDirectedSphereRingPoints + i
                            ].set_data(center + p)
                            p = qTheta * p

    def OnChanged_MakeGeometry(self, is_end: bool = False) -> None:
        recordInterior = False
        if self.m_TrackInterior and len(self.m_knots) >= 2:
            last = len(self.m_knots) - 1
            if self.m_knots[last].point.m_Pos == self.m_knots[last - 1].point.m_Pos:
                recordInterior = True
                toRemove = self.GetNumVerticesPerKnot()
                if toRemove > 0 and len(self.m_AllVertices) >= toRemove:
                    del self.m_AllVertices[-toRemove:]

        input_verts = [v for v in self.m_AllVertices if not v.definitely_interior]

        knot = self.m_knots[1]
        knot.iVert = 0
        knot.nVert = 0
        knot.iTri = 0
        knot.nTri = 0
        self.m_geometry.m_Vertices.clear()
        self.m_geometry.m_Normals.clear()
        self.m_geometry.m_Colors.clear()
        self.m_geometry.m_Texcoord0.v3.clear()
        self.m_geometry.m_Tris.clear()

        simplify = (
            (is_end and self.m_SimplifyMode == int(self.SimplifyMode.SimplifyAtEnd))
            or (
                (not is_end)
                and self.m_SimplifyMode == int(self.SimplifyMode.SimplifyInteractively)
                and recordInterior
            )
        )

        hull = self.CreateHull(input_verts, enable_simplify=simplify)
        if hull is not None:
            if recordInterior:
                for v in input_verts:
                    v.definitely_interior = True
                for v in hull.points:
                    v.definitely_interior = False

            if self.m_Faceted:
                self.CreateFacetedGeometry(knot, hull)
            else:
                self.CreateSmoothGeometry(knot, hull)

        self.m_knots[1] = knot
        # Maintain GeometryBrush knot invariants: all geometry lives on knot 1,
        # so knots >= 2 start immediately after knot 1 with zero counts.
        end_vert = knot.iVert + knot.nVert
        end_tri = knot.iTri + knot.nTri
        for i in range(2, len(self.m_knots)):
            k = self.m_knots[i]
            k.iVert = end_vert
            k.nVert = 0
            k.iTri = end_tri
            k.nTri = 0
            self.m_knots[i] = k

    def CreateHull(
        self, input_verts: List[HullVertex], enable_simplify: bool
    ) -> Optional[ConvexHull3D]:
        if len(input_verts) < 3:
            return None
        scale = METERS_TO_UNITS * self.POINTER_TO_LOCAL
        if self.m_Simplification_PS > 0.0 and enable_simplify:
            simple_hull = convex_hull_3d(
                input_verts, self.m_Simplification_PS * scale
            )
            if simple_hull is not None:
                input_verts = list(simple_hull.points)
        return convex_hull_3d(input_verts, self.kToleranceMeters_PS * scale)

    def CreateFacetedGeometry(self, knot: Knot, hull: ConvexHull3D) -> None:
        for face in hull.faces:
            v0 = len(self.m_geometry.m_Vertices) // self.NS
            normal = face.normal
            for vertex in face.vertices:
                self.AppendVert(knot, vertex.position, normal)
            num_fan = len(face.vertices) - 2
            for iFan in range(num_fan):
                self.AppendTri(knot, v0, v0 + (iFan + 1), v0 + (iFan + 2))

    def CreateSmoothGeometry(self, knot: Knot, hull: ConvexHull3D) -> None:
        for i, v in enumerate(hull.points):
            v.temp_normal = Vec3.zero
            v.temp_index = i

        for face in hull.faces:
            normal = face.normal
            vs = face.vertices
            nv = len(vs)
            for iv in range(nv):
                vprev = vs[(iv - 1 + nv) % nv].position
                vnext = vs[(iv + 1) % nv].position
                vcur = vs[iv].position
                angle = Vec3.angle(vprev - vcur, vnext - vcur)
                vs[iv].temp_normal = vs[iv].temp_normal + normal * angle

            num_fan = nv - 2
            for iFan in range(num_fan):
                self.AppendTri(
                    knot,
                    vs[0].temp_index,
                    vs[iFan + 1].temp_index,
                    vs[iFan + 2].temp_index,
                )

        for vertex in hull.points:
            self.AppendVert(knot, vertex.position, vertex.temp_normal.normalized)

    def AppendVert(self, k: Knot, v: Vec3, n: Vec3) -> None:
        uv = Vec3(0.0, 0.0, self.m_BaseSize_PS)
        geom = self.m_geometry
        col = self.m_Color
        geom.m_Vertices.append(v)
        geom.m_Normals.append(n)
        geom.m_Colors.append(col)
        geom.m_Texcoord0.v3.append(uv)
        k.nVert += 1
        if self.m_bDoubleSided:
            geom.m_Vertices.append(v)
            geom.m_Normals.append(-n)
            geom.m_Colors.append(col)
            geom.m_Texcoord0.v3.append(uv)
            k.nVert += 1

    def AppendTri(self, k: Knot, vp0: int, vp1: int, vp2: int) -> None:
        ns = self.NS
        tris = self.m_geometry.m_Tris
        tris.append(vp0 * ns)
        tris.append(vp1 * ns)
        tris.append(vp2 * ns)
        k.nTri += 1
        if self.m_bDoubleSided:
            tris.append(vp2 * ns + 1)
            tris.append(vp1 * ns + 1)
            tris.append(vp0 * ns + 1)
            k.nTri += 1


class ConcaveHullBrush(GeometryBrush):
    """Port of Assets/Scripts/Brushes/ConcaveHullBrush.cs."""

    PREFAB_CLASS = "ConcaveHullBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/ConcaveHullBrush.cs"

    kToleranceMeters_PS = 1e-6

    kVerticesPerKnot_Rapidograph = 1
    kVerticesPerKnot_QuillPen = 2
    kVerticesPerKnot_Tetrahedron = 4
    kVerticesPerKnot_Octahedron = 6
    kVerticesPerKnot_Cube = 8

    class KnotConversion(IntEnum):
        Rapidograph = 0
        QuillPen = 1
        Tetrahedron = 2
        Octahedron = 3
        Cube = 4

    def __init__(self):
        super().__init__(
            b_can_batch=True,
            upper_bound_verts_per_knot=1,
            b_double_sided=False,
        )
        self.m_KnotsInHull: int = 1
        self.m_Faceted: bool = False
        self.m_KnotConversion: int = int(self.KnotConversion.Rapidograph)
        self.m_AllVertices: List[HullVertex] = []

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_KnotsInHull = int(desc.m_KnotsInHull)
        self.m_Faceted = bool(desc.m_Faceted)
        self.m_KnotConversion = int(desc.m_KnotConversion)
        self.m_geometry.Layout = self.GetVertexLayout(desc)
        self.FixInitialKnotSize()
        self.CreateVerticesFromKnots(0)

    init_brush = InitBrush

    def ResetBrushForPreview(self, localPointerXf: TrTransform):
        super().ResetBrushForPreview(localPointerXf)
        self.FixInitialKnotSize()
        self.CreateVerticesFromKnots(0)

    reset_brush_for_preview = ResetBrushForPreview

    def FixInitialKnotSize(self) -> None:
        for i in range(min(2, len(self.m_knots))):
            k = self.m_knots[i]
            k.point.m_Pressure = 0.0
            self.m_knots[i] = k

    def GetVertexLayout(self, desc) -> VertexLayout:
        return VertexLayout(
            bUseColors=True,
            bUseNormals=True,
            bUseTangents=False,
        )

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return (
            float(self.m_Desc.m_SolidMinLengthMeters_PS)
            * self.POINTER_TO_LOCAL
            * METERS_TO_UNITS
        )

    get_spawn_interval = GetSpawnInterval

    def ControlPointsChanged(self, iKnot0: int):
        self.CreateVerticesFromKnots(iKnot0)
        self.OnChanged_MakeGeometry(iKnot0)
        self.ResizeGeometry()

    control_points_changed = ControlPointsChanged

    def ResizeVertices(self, desired: int) -> None:
        if len(self.m_AllVertices) > desired:
            del self.m_AllVertices[desired:]
        else:
            while len(self.m_AllVertices) < desired:
                self.m_AllVertices.append(HullVertex())

    def GetNumVerticesPerKnot(self) -> int:
        conv = self.m_KnotConversion
        if conv == int(self.KnotConversion.Rapidograph):
            return self.kVerticesPerKnot_Rapidograph
        if conv == int(self.KnotConversion.QuillPen):
            return self.kVerticesPerKnot_QuillPen
        if conv == int(self.KnotConversion.Tetrahedron):
            return self.kVerticesPerKnot_Tetrahedron
        if conv == int(self.KnotConversion.Octahedron):
            return self.kVerticesPerKnot_Octahedron
        if conv == int(self.KnotConversion.Cube):
            return self.kVerticesPerKnot_Cube
        return 0

    def CreateVerticesFromKnots(self, iKnot0: int) -> None:
        verticesPerKnot = self.GetNumVerticesPerKnot()
        self.ResizeVertices(len(self.m_knots) * verticesPerKnot)
        conv = self.m_KnotConversion

        if conv == int(self.KnotConversion.Rapidograph):
            for iKnot in range(iKnot0, len(self.m_knots)):
                self.m_AllVertices[iKnot].set_data(self.m_knots[iKnot].point.m_Pos)

        elif conv == int(self.KnotConversion.QuillPen):
            for iKnot in range(iKnot0, len(self.m_knots)):
                knot = self.m_knots[iKnot]
                halfSize = 0.5 * self.PressuredSize(knot.point.m_Pressure)
                halfExtent = (knot.point.m_Orient * Vec3.right) * halfSize
                iv = iKnot * verticesPerKnot
                self.m_AllVertices[iv + 0].set_data(knot.point.m_Pos - halfExtent)
                self.m_AllVertices[iv + 1].set_data(knot.point.m_Pos + halfExtent)

        elif conv == int(self.KnotConversion.Tetrahedron):
            for iKnot in range(iKnot0, len(self.m_knots)):
                k = self.m_knots[iKnot]
                halfSize = 0.5 * self.PressuredSize(k.point.m_Pressure)
                h = halfSize / _SQRT3
                iv0 = iKnot * verticesPerKnot
                p = k.point.m_Pos
                o = k.point.m_Orient
                self.m_AllVertices[iv0 + 0].set_data(p + o * Vec3(-h, -h, -h))
                self.m_AllVertices[iv0 + 1].set_data(p + o * Vec3(+h, +h, -h))
                self.m_AllVertices[iv0 + 2].set_data(p + o * Vec3(+h, -h, +h))
                self.m_AllVertices[iv0 + 3].set_data(p + o * Vec3(-h, +h, +h))

        elif conv == int(self.KnotConversion.Octahedron):
            for iKnot in range(iKnot0, len(self.m_knots)):
                knot = self.m_knots[iKnot]
                halfSize = 0.5 * self.PressuredSize(knot.point.m_Pressure)
                iv = iKnot * verticesPerKnot
                p = knot.point.m_Pos
                o = knot.point.m_Orient
                for axis in (
                    Vec3(halfSize, 0.0, 0.0),
                    Vec3(0.0, halfSize, 0.0),
                    Vec3(0.0, 0.0, halfSize),
                ):
                    offset = o * axis
                    self.m_AllVertices[iv].set_data(p + offset)
                    iv += 1
                    self.m_AllVertices[iv].set_data(p - offset)
                    iv += 1

        elif conv == int(self.KnotConversion.Cube):
            for iKnot in range(iKnot0, len(self.m_knots)):
                knot = self.m_knots[iKnot]
                halfSize = 0.5 * self.PressuredSize(knot.point.m_Pressure)
                iv = iKnot * verticesPerKnot
                p = knot.point.m_Pos
                o = knot.point.m_Orient
                for xm in (-1.0, 1.0):
                    for ym in (-1.0, 1.0):
                        for zm in (-1.0, 1.0):
                            offset = Vec3(xm * halfSize, ym * halfSize, zm * halfSize)
                            self.m_AllVertices[iv].set_data(p + o * offset)
                            iv += 1

    def OnChanged_MakeGeometry(self, iKnot0: int) -> None:
        verticesPerKnot = self.GetNumVerticesPerKnot()
        knotsInHull = max(self.m_KnotsInHull, 1)
        for iKnot in range(iKnot0, len(self.m_knots)):
            cur = self.m_knots[iKnot]
            if iKnot > 0:
                prev = self.m_knots[iKnot - 1]
                cur.iVert = prev.iVert + prev.nVert
                cur.iTri = prev.iTri + prev.nTri
            else:
                cur.iVert = 0
                cur.iTri = 0
            cur.nVert = 0
            cur.nTri = 0

            knotRange0 = max(0, iKnot + 1 - knotsInHull)
            knotRange1 = iKnot + 1
            input_verts = self.m_AllVertices[
                verticesPerKnot * knotRange0 : verticesPerKnot * knotRange1
            ]
            hull = self.CreateHull(input_verts)
            if hull is not None:
                if self.m_Faceted:
                    self.CreateFacetedGeometry(cur, hull)
                else:
                    self.CreateSmoothGeometry(cur, hull)

            self.m_knots[iKnot] = cur

    def CreateHull(self, input_verts: List[HullVertex]) -> Optional[ConvexHull3D]:
        if len(input_verts) < 3:
            return None
        return convex_hull_3d(
            input_verts, self.kToleranceMeters_PS * METERS_TO_UNITS * self.POINTER_TO_LOCAL
        )

    def CreateFacetedGeometry(self, knot: Knot, hull: ConvexHull3D) -> None:
        self.m_geometry.NumVerts = knot.iVert
        self.m_geometry.NumTriIndices = knot.iTri * 3
        for face in hull.faces:
            faceVerts = face.vertices
            v0 = knot.iVert + knot.nVert
            for vertex in faceVerts:
                self.AppendVert(knot, vertex.position, face.normal)
            num_fan = len(faceVerts) - 2
            for iFan in range(num_fan):
                self.AppendTri(knot, v0, v0 + (iFan + 1), v0 + (iFan + 2))

    def CreateSmoothGeometry(self, knot: Knot, hull: ConvexHull3D) -> None:
        self.m_geometry.NumVerts = knot.iVert
        self.m_geometry.NumTriIndices = knot.iTri * 3
        hullPoints = list(hull.points)
        for vertex in hullPoints:
            vertex.temp_normal = Vec3.zero

        for face in hull.faces:
            normal = face.normal
            vs = face.vertices
            nv = len(vs)
            for iv in range(nv):
                vprev = vs[(iv - 1 + nv) % nv].position
                vnext = vs[(iv + 1) % nv].position
                vcur = vs[iv].position
                angle = Vec3.angle(vprev - vcur, vnext - vcur)
                vs[iv].temp_normal = vs[iv].temp_normal + normal * angle

        for vertex in hullPoints:
            vertex.temp_index = knot.iVert + knot.nVert
            self.AppendVert(knot, vertex.position, vertex.temp_normal.normalized)

        for face in hull.faces:
            vs = face.vertices
            num_fan = len(vs) - 2
            for iFan in range(num_fan):
                self.AppendTri(
                    knot,
                    vs[0].temp_index,
                    vs[iFan + 1].temp_index,
                    vs[iFan + 2].temp_index,
                )
                self.AppendTri(
                    knot,
                    vs[0].temp_index,
                    vs[iFan + 2].temp_index,
                    vs[iFan + 1].temp_index,
                )

    def AppendVert(self, k: Knot, v: Vec3, n: Vec3) -> None:
        geom = self.m_geometry
        col = self.m_Color
        geom.m_Vertices.append(v)
        geom.m_Normals.append(n)
        geom.m_Colors.append(col)
        k.nVert += 1
        if self.m_bDoubleSided:
            geom.m_Vertices.append(v)
            geom.m_Normals.append(-n)
            geom.m_Colors.append(col)
            k.nVert += 1

    def AppendTri(self, k: Knot, vp0: int, vp1: int, vp2: int) -> None:
        ns = self.NS
        tris = self.m_geometry.m_Tris
        tris.append(vp0 * ns)
        tris.append(vp1 * ns)
        tris.append(vp2 * ns)
        k.nTri += 1
        if self.m_bDoubleSided:
            tris.append(vp2 * ns + 1)
            tris.append(vp1 * ns + 1)
            tris.append(vp0 * ns + 1)
            k.nTri += 1


__all__ = ["HullBrush", "ConcaveHullBrush"]
