"""Port of Assets/Scripts/Brushes/GeometryPool.cs and MeshData output."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from itertools import chain, islice
from operator import attrgetter
from typing import List, Optional, Tuple

import numpy as np

from .math3d import Color32, TrTransform, Vec2, Vec3, Vec4

try:
    from ._cy_accel import (
        pack_color32_cy as _pack_color32_cy,
        pack_vec2_cy as _pack_vec2_cy,
        pack_vec3_cy as _pack_vec3_cy,
        pack_vec4_cy as _pack_vec4_cy,
    )
    _HAS_CY_ACCEL = True
except ImportError:
    _HAS_CY_ACCEL = False

_GET_XY = attrgetter("x", "y")
_GET_XYZ = attrgetter("x", "y", "z")
_GET_XYZW = attrgetter("x", "y", "z", "w")
_GET_RGBA = attrgetter("r", "g", "b", "a")


def _pack_attrs(lst, start: int, count: int, getter, width: int, dtype) -> np.ndarray:
    """Pack a slice of attribute objects into a contiguous ``(count, width)`` array."""
    if count == 0:
        return np.zeros((0, width), dtype=dtype)
    src = lst if (start == 0 and count == len(lst)) else islice(lst, start, start + count)
    return np.fromiter(
        chain.from_iterable(map(getter, src)),
        dtype=dtype,
        count=count * width,
    ).reshape(count, width)


def _pack_vec2(lst, start: int, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if _HAS_CY_ACCEL and isinstance(lst, list):
        out = np.empty((count, 2), dtype=np.float32)
        _pack_vec2_cy(lst, start, count, out)
        return out
    return _pack_attrs(lst, start, count, _GET_XY, 2, np.float32)


def _pack_vec3(lst, start: int, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if _HAS_CY_ACCEL and isinstance(lst, list):
        out = np.empty((count, 3), dtype=np.float32)
        _pack_vec3_cy(lst, start, count, out)
        return out
    return _pack_attrs(lst, start, count, _GET_XYZ, 3, np.float32)


def _pack_vec4(lst, start: int, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if _HAS_CY_ACCEL and isinstance(lst, list):
        out = np.empty((count, 4), dtype=np.float32)
        _pack_vec4_cy(lst, start, count, out)
        return out
    return _pack_attrs(lst, start, count, _GET_XYZW, 4, np.float32)


def _pack_color32(lst, start: int, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros((0, 4), dtype=np.uint8)
    if _HAS_CY_ACCEL and isinstance(lst, list):
        out = np.empty((count, 4), dtype=np.uint8)
        _pack_color32_cy(lst, start, count, out)
        return out
    return _pack_attrs(lst, start, count, _GET_RGBA, 4, np.uint8)


class Semantic(IntEnum):
    # DO NOT CHANGE THIS ORDER (matches C# GeometryPool.Semantic)
    Unspecified = 0
    Position = 1
    Vector = 2
    XyIsUvZIsDistance = 3
    UnitlessVector = 4
    XyIsUv = 5
    Timestamp = 6


@dataclass(frozen=True)
class TexcoordInfo:
    size: int = 0
    semantic: Semantic = Semantic.Unspecified

    def __eq__(self, other):
        if not isinstance(other, TexcoordInfo):
            return NotImplemented
        return self.size == other.size and int(self.semantic) == int(other.semantic)


class Part(IntEnum):
    """Named vertex layout parts (helper for introspection/layout printing)."""

    Position = 0
    Normal = 1
    Tangent = 2
    Color = 3
    TexCoord0 = 4
    TexCoord1 = 5
    TexCoord2 = 6


@dataclass
class TexcoordData:
    v2: Optional[List[Vec2]] = None
    v3: Optional[List[Vec3]] = None
    v4: Optional[List[Vec4]] = None

    def set_size(self, size: int):
        if size == 0:
            self.v2 = None
            self.v3 = None
            self.v4 = None
        elif size == 2:
            if self.v2 is None:
                self.v2 = []
            self.v3 = None
            self.v4 = None
        elif size == 3:
            self.v2 = None
            if self.v3 is None:
                self.v3 = []
            self.v4 = None
        elif size == 4:
            self.v2 = None
            self.v3 = None
            if self.v4 is None:
                self.v4 = []
        else:
            raise ValueError(f"Unsupported texcoord size {size}")

    SetSize = set_size

    def clear(self):
        if self.v2 is not None:
            self.v2.clear()
        if self.v3 is not None:
            self.v3.clear()
        if self.v4 is not None:
            self.v4.clear()

    def __len__(self):
        if self.v2 is not None:
            return len(self.v2)
        if self.v3 is not None:
            return len(self.v3)
        if self.v4 is not None:
            return len(self.v4)
        return 0

    def extend_default(self, count: int):
        if self.v2 is not None:
            self.v2.extend([Vec2.zero] * count)
        elif self.v3 is not None:
            self.v3.extend([Vec3.zero] * count)
        elif self.v4 is not None:
            self.v4.extend([Vec4.zero] * count)

    def truncate(self, count: int):
        if self.v2 is not None:
            del self.v2[count:]
        elif self.v3 is not None:
            del self.v3[count:]
        elif self.v4 is not None:
            del self.v4[count:]


@dataclass
class VertexLayout:
    texcoord0: TexcoordInfo = field(default_factory=lambda: TexcoordInfo(0, Semantic.Unspecified))
    texcoord1: TexcoordInfo = field(default_factory=lambda: TexcoordInfo(0, Semantic.Unspecified))
    texcoord2: TexcoordInfo = field(default_factory=lambda: TexcoordInfo(0, Semantic.Unspecified))
    bUseNormals: bool = False
    normalSemantic: Semantic = Semantic.Unspecified
    bUseColors: bool = False
    bUseTangents: bool = False
    bUseVertexIds: bool = False
    bFbxExportNormalAsTexcoord1: bool = False

    def get_texcoord_info(self, channel: int) -> TexcoordInfo:
        if channel == 0:
            return self.texcoord0
        if channel == 1:
            return self.texcoord1
        if channel == 2:
            return self.texcoord2
        raise ValueError("channel")

    GetTexcoordInfo = get_texcoord_info

    # Legacy aliases used by C# brush code
    @property
    def uv0Size(self):
        return self.texcoord0.size

    @uv0Size.setter
    def uv0Size(self, value):
        self.texcoord0 = TexcoordInfo(value, self.texcoord0.semantic)

    @property
    def uv1Size(self):
        return self.texcoord1.size

    @uv1Size.setter
    def uv1Size(self, value):
        self.texcoord1 = TexcoordInfo(value, self.texcoord1.semantic)

    @property
    def uv0Semantic(self):
        return self.texcoord0.semantic

    @uv0Semantic.setter
    def uv0Semantic(self, value):
        self.texcoord0 = TexcoordInfo(self.texcoord0.size, Semantic(value))

    @property
    def uv1Semantic(self):
        return self.texcoord1.semantic

    @uv1Semantic.setter
    def uv1Semantic(self, value):
        self.texcoord1 = TexcoordInfo(self.texcoord1.size, Semantic(value))

    def __eq__(self, other):
        if not isinstance(other, VertexLayout):
            return NotImplemented
        # Mirrors GeometryPool.VertexLayout.Equals in C# (which predates the
        # normalSemantic / vertex-id / FBX fields and deliberately ignores them).
        return (
            self.texcoord0 == other.texcoord0
            and self.texcoord1 == other.texcoord1
            and self.texcoord2 == other.texcoord2
            and self.bUseNormals == other.bUseNormals
            and self.bUseColors == other.bUseColors
            and self.bUseTangents == other.bUseTangents
        )

    def describe(self) -> str:
        """Human-readable layout summary used by examples/docs."""
        parts = ["POSITION"]
        if self.bUseNormals:
            parts.append(f"NORMAL({Semantic(self.normalSemantic).name})")
        if self.bUseColors:
            parts.append("COLOR(RGBA8)")
        if self.bUseTangents:
            parts.append("TANGENT(float4)")
        for i in range(3):
            info = self.get_texcoord_info(i)
            if info.size:
                parts.append(f"TEXCOORD{i}({info.size}:{Semantic(info.semantic).name})")
        if self.bUseVertexIds:
            parts.append("VERTEX_ID")
        return ", ".join(parts)


@dataclass
class MeshData:
    """Standalone mesh buffers in the style of UnityEngine.Mesh."""

    vertices: np.ndarray
    triangles: np.ndarray
    layout: VertexLayout
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    tangents: Optional[np.ndarray] = None
    uv0: Optional[np.ndarray] = None
    uv1: Optional[np.ndarray] = None
    uv2: Optional[np.ndarray] = None
    bounds_min: Optional[np.ndarray] = None
    bounds_max: Optional[np.ndarray] = None

    @property
    def num_verts(self) -> int:
        return int(self.vertices.shape[0]) if self.vertices.ndim == 2 else 0

    @property
    def num_tris(self) -> int:
        return int(self.triangles.shape[0]) if self.triangles.ndim == 2 else 0

    @property
    def indices(self) -> np.ndarray:
        return self.triangles.reshape(-1)

    @property
    def bounds_center(self) -> np.ndarray:
        if self.bounds_min is None or self.bounds_max is None:
            return np.zeros(3, dtype=np.float32)
        return (self.bounds_min + self.bounds_max) * 0.5

    @property
    def bounds_size(self) -> np.ndarray:
        if self.bounds_min is None or self.bounds_max is None:
            return np.zeros(3, dtype=np.float32)
        return self.bounds_max - self.bounds_min

    def recalculate_bounds(self):
        if self.vertices.shape[0] == 0:
            self.bounds_min = np.zeros(3, dtype=np.float32)
            self.bounds_max = np.zeros(3, dtype=np.float32)
        else:
            self.bounds_min = self.vertices.min(axis=0).astype(np.float32)
            self.bounds_max = self.vertices.max(axis=0).astype(np.float32)


class GeometryPool:
    """Port of GeometryPool.cs (residency/file backing omitted)."""

    kNumTexcoords = 3

    def __init__(self):
        self.m_Vertices: List[Vec3] = []
        self.m_Tris: List[int] = []
        self.m_Normals: List[Vec3] = []
        self.m_Colors: List[Color32] = []
        self.m_Tangents: List[Vec4] = []
        self.m_Texcoord0 = TexcoordData()
        self.m_Texcoord1 = TexcoordData()
        self.m_Texcoord2 = TexcoordData()
        self.m_Layout = VertexLayout()
        self._is_resident = True
        self.reset(False)

    @property
    def Layout(self) -> VertexLayout:
        return self.m_Layout

    @Layout.setter
    def Layout(self, value: VertexLayout):
        self.m_Layout = value
        self.m_Texcoord0.set_size(value.texcoord0.size)
        self.m_Texcoord1.set_size(value.texcoord1.size)
        self.m_Texcoord2.set_size(value.texcoord2.size)

    layout = Layout

    @property
    def IsGeometryResident(self) -> bool:
        return self._is_resident

    @property
    def NumVerts(self) -> int:
        return len(self.m_Vertices)

    @NumVerts.setter
    def NumVerts(self, value: int):
        if value == self.NumVerts:
            return
        current = self.NumVerts
        if value < current:
            self._truncate_arrays(value)
        else:
            extra = value - current
            self.m_Vertices.extend([Vec3.zero] * extra)
            if self.m_Layout.bUseNormals:
                self.m_Normals.extend([Vec3.zero] * extra)
            for channel in range(self.kNumTexcoords):
                txc = self.get_texcoord_data(channel)
                txc.extend_default(extra)
            if self.m_Layout.bUseColors:
                self.m_Colors.extend([Color32.clear] * extra)
            if self.m_Layout.bUseTangents:
                self.m_Tangents.extend([Vec4.zero] * extra)

    def _truncate_arrays(self, n: int):
        del self.m_Vertices[n:]
        if self.m_Layout.bUseNormals:
            del self.m_Normals[n:]
        for channel in range(self.kNumTexcoords):
            self.get_texcoord_data(channel).truncate(n)
        if self.m_Layout.bUseColors:
            del self.m_Colors[n:]
        if self.m_Layout.bUseTangents:
            del self.m_Tangents[n:]

    @property
    def NumTriIndices(self) -> int:
        return len(self.m_Tris)

    @NumTriIndices.setter
    def NumTriIndices(self, value: int):
        if value % 3 != 0:
            raise AssertionError("triangle index count must be divisible by 3")
        if value < len(self.m_Tris):
            del self.m_Tris[value:]
        else:
            self.m_Tris.extend([0] * (value - len(self.m_Tris)))

    def reset(self, keep_vertex_layout: bool = True):
        self.m_Vertices.clear()
        self.m_Tris.clear()
        self.m_Normals.clear()
        self.m_Texcoord0.clear()
        self.m_Texcoord1.clear()
        self.m_Texcoord2.clear()
        self.m_Colors.clear()
        self.m_Tangents.clear()
        self._is_resident = True
        if not keep_vertex_layout:
            self.Layout = VertexLayout(
                texcoord0=TexcoordInfo(2, Semantic.Unspecified),
                bUseNormals=True,
                bUseColors=True,
                bUseTangents=True,
            )

    Reset = reset

    def get_texcoord_data(self, channel: int) -> TexcoordData:
        if channel == 0:
            return self.m_Texcoord0
        if channel == 1:
            return self.m_Texcoord1
        if channel == 2:
            return self.m_Texcoord2
        raise ValueError("channel")

    GetTexcoordData = get_texcoord_data

    def shift_forward(self, verts: int, tris: int):
        if verts > len(self.m_Vertices):
            raise IndexError("verts")
        if tris > len(self.m_Tris) or tris * 3 > len(self.m_Tris):
            raise IndexError("tris")
        del self.m_Vertices[:verts]
        if self.m_Layout.bUseNormals:
            del self.m_Normals[:verts]
        if self.m_Layout.bUseColors:
            del self.m_Colors[:verts]
        if self.m_Layout.bUseTangents:
            del self.m_Tangents[:verts]
        for channel in range(self.kNumTexcoords):
            txc = self.get_texcoord_data(channel)
            info = self.m_Layout.get_texcoord_info(channel)
            if info.size == 2:
                del txc.v2[:verts]
            elif info.size == 3:
                del txc.v3[:verts]
            elif info.size == 4:
                del txc.v4[:verts]
        del self.m_Tris[: tris * 3]
        for t in range(len(self.m_Tris)):
            self.m_Tris[t] -= verts

    ShiftForward = shift_forward

    def clone(self) -> "GeometryPool":
        clone = GeometryPool()
        clone.Layout = VertexLayout(**vars(self.Layout)) if hasattr(self.Layout, "__dict__") else VertexLayout(
            texcoord0=self.Layout.texcoord0,
            texcoord1=self.Layout.texcoord1,
            texcoord2=self.Layout.texcoord2,
            bUseNormals=self.Layout.bUseNormals,
            normalSemantic=self.Layout.normalSemantic,
            bUseColors=self.Layout.bUseColors,
            bUseTangents=self.Layout.bUseTangents,
            bUseVertexIds=self.Layout.bUseVertexIds,
            bFbxExportNormalAsTexcoord1=self.Layout.bFbxExportNormalAsTexcoord1,
        )
        clone.append_pool(self, 0, self.NumVerts, 0, self.NumTriIndices)
        return clone

    Clone = clone

    def append_pool(
        self,
        rhs: "GeometryPool",
        i_vert: int,
        n_vert: int,
        i_tri_index: int,
        n_tri_index: int,
        left_transform: Optional[TrTransform] = None,
    ):
        if self.Layout != rhs.Layout:
            raise ValueError("rhs: must have same layout")
        i_vert_dest = len(self.m_Vertices)
        index_offset = i_vert_dest - i_vert
        self.m_Vertices.extend(rhs.m_Vertices[i_vert:i_vert + n_vert])
        if self.Layout.bUseNormals:
            self.m_Normals.extend(rhs.m_Normals[i_vert:i_vert + n_vert])
        for channel in range(self.kNumTexcoords):
            info = self.Layout.get_texcoord_info(channel)
            dst = self.get_texcoord_data(channel)
            src = rhs.get_texcoord_data(channel)
            if info.size == 2:
                dst.v2.extend(src.v2[i_vert:i_vert + n_vert])
            elif info.size == 3:
                dst.v3.extend(src.v3[i_vert:i_vert + n_vert])
            elif info.size == 4:
                dst.v4.extend(src.v4[i_vert:i_vert + n_vert])
        if self.Layout.bUseColors:
            self.m_Colors.extend(rhs.m_Colors[i_vert:i_vert + n_vert])
        if self.Layout.bUseTangents:
            self.m_Tangents.extend(rhs.m_Tangents[i_vert:i_vert + n_vert])
        if left_transform is not None:
            self.apply_transform(left_transform, i_vert_dest, n_vert)
        for i in range(n_tri_index):
            self.m_Tris.append(index_offset + rhs.m_Tris[i_tri_index + i])

    def apply_transform(self, left_transform: TrTransform, i_vert: int, n_vert: int):
        i_end = i_vert + n_vert
        layout = self.Layout
        # positions
        for i in range(i_vert, i_end):
            self.m_Vertices[i] = left_transform.multiply_point(self.m_Vertices[i])
        if layout.bUseNormals:
            if layout.normalSemantic == Semantic.Unspecified:
                for i in range(i_vert, i_end):
                    self.m_Normals[i] = left_transform.rotation * self.m_Normals[i]
            else:
                sem = layout.normalSemantic
                for i in range(i_vert, i_end):
                    self.m_Normals[i] = self._transform_v3(
                        left_transform, self.m_Normals[i], sem)
        for channel in range(self.kNumTexcoords):
            info = layout.get_texcoord_info(channel)
            txc = self.get_texcoord_data(channel)
            if info.size == 3:
                arr = txc.v3
                for i in range(i_vert, i_end):
                    arr[i] = self._transform_v3(left_transform, arr[i], info.semantic)
            elif info.size == 4:
                arr = txc.v4
                for i in range(i_vert, i_end):
                    arr[i] = self._transform_v4(left_transform, arr[i], info.semantic)
        if layout.bUseTangents:
            for i in range(i_vert, i_end):
                t = self.m_Tangents[i]
                v = left_transform.rotation * Vec3(t.x, t.y, t.z)
                self.m_Tangents[i] = Vec4(v.x, v.y, v.z, t.w)

    @staticmethod
    def _transform_v3(xf: TrTransform, v: Vec3, semantic: Semantic) -> Vec3:
        if semantic == Semantic.Unspecified:
            return v
        if semantic == Semantic.Position:
            return xf.multiply_point(v)
        if semantic in (Semantic.Vector, Semantic.UnitlessVector):
            return xf.multiply_vector(v)
        if semantic == Semantic.XyIsUvZIsDistance:
            return Vec3(v.x, v.y, xf.scale * v.z)
        if semantic == Semantic.XyIsUv or semantic == Semantic.Timestamp:
            return v
        return v

    @staticmethod
    def _transform_v4(xf: TrTransform, v: Vec4, semantic: Semantic) -> Vec4:
        if semantic == Semantic.Unspecified:
            return v
        if semantic == Semantic.Position:
            p = xf.multiply_point(Vec3(v.x, v.y, v.z))
            return Vec4(p.x, p.y, p.z, v.w)
        if semantic in (Semantic.Vector, Semantic.UnitlessVector):
            p = xf.multiply_vector(Vec3(v.x, v.y, v.z))
            return Vec4(p.x, p.y, p.z, v.w)
        if semantic == Semantic.XyIsUvZIsDistance:
            return Vec4(v.x, v.y, xf.scale * v.z, v.w)
        if semantic == Semantic.XyIsUv or semantic == Semantic.Timestamp:
            return v
        return v

    ApplyTransform = apply_transform

    def verify_sizes(self) -> bool:
        n = len(self.m_Vertices)
        ok = True
        if self.Layout.bUseNormals:
            ok &= len(self.m_Normals) == n
        for channel in range(self.kNumTexcoords):
            info = self.Layout.get_texcoord_info(channel)
            txc = self.get_texcoord_data(channel)
            if info.size == 2:
                ok &= len(txc.v2) == n
            elif info.size == 3:
                ok &= len(txc.v3) == n
            elif info.size == 4:
                ok &= len(txc.v4) == n
        if self.Layout.bUseColors:
            ok &= len(self.m_Colors) == n
        if self.Layout.bUseTangents:
            ok &= len(self.m_Tangents) == n
        return ok

    VerifySizes = verify_sizes

    def to_mesh_data(self, start_vert: int = 0, num_vert: Optional[int] = None,
                     start_tri: int = 0, num_tri_indices: Optional[int] = None) -> MeshData:
        """Copy geometry into numpy MeshData arrays (CopyToMesh equivalent)."""
        if num_vert is None:
            num_vert = self.NumVerts - start_vert
        if num_tri_indices is None:
            num_tri_indices = self.NumTriIndices - start_tri
        layout = self.Layout

        def pack_tex(txc: TexcoordData, info: TexcoordInfo, start, count):
            if info.size == 0:
                return None
            if info.size == 2:
                return _pack_vec2(txc.v2, start, count)
            if info.size == 3:
                return _pack_vec3(txc.v3, start, count)
            return _pack_vec4(txc.v4, start, count)

        vertices = _pack_vec3(self.m_Vertices, start_vert, num_vert)
        tris_raw = self.m_Tris[start_tri:start_tri + num_tri_indices]
        tris = np.array(tris_raw, dtype=np.int32)
        if num_tri_indices and num_tri_indices % 3 != 0:
            raise ValueError("triangle index count not divisible by 3")
        if num_vert:
            tris = tris - start_vert
        triangles = tris.reshape(-1, 3).astype(np.int32)

        normals = (
            _pack_vec3(self.m_Normals, start_vert, num_vert)
            if layout.bUseNormals
            else None
        )
        colors = (
            _pack_color32(self.m_Colors, start_vert, num_vert)
            if layout.bUseColors
            else None
        )
        tangents = (
            _pack_vec4(self.m_Tangents, start_vert, num_vert)
            if layout.bUseTangents
            else None
        )
        uv0 = pack_tex(self.m_Texcoord0, layout.texcoord0, start_vert, num_vert)
        uv1 = pack_tex(self.m_Texcoord1, layout.texcoord1, start_vert, num_vert)
        uv2 = pack_tex(self.m_Texcoord2, layout.texcoord2, start_vert, num_vert)
        mesh = MeshData(
            vertices=vertices,
            triangles=triangles,
            layout=layout,
            normals=normals,
            colors=colors,
            tangents=tangents,
            uv0=uv0,
            uv1=uv1,
            uv2=uv2,
        )
        mesh.recalculate_bounds()
        return mesh

    CopyToMesh = to_mesh_data

    def copy_range_to_mesh(self, i_vert: int, n_vert: int,
                           i_tri_index: int, n_tri_index: int) -> MeshData:
        return self.to_mesh_data(i_vert, n_vert, i_tri_index, n_tri_index)

    # GeometryPool allocation pool (lightweight Python version).
    _unused: List["GeometryPool"] = []

    @staticmethod
    def allocate() -> "GeometryPool":
        if GeometryPool._unused:
            return GeometryPool._unused.pop()
        return GeometryPool()

    @staticmethod
    def free(g: "GeometryPool"):
        g.reset(False)
        GeometryPool._unused.append(g)

    @staticmethod
    def from_mesh_data(mesh: MeshData, layout: Optional[VertexLayout] = None,
                       fallback_color: Optional[Color32] = None) -> "GeometryPool":
        pool = GeometryPool()
        pool.Layout = layout or mesh.layout
        n = mesh.num_verts
        if n:
            pool.m_Vertices = [Vec3(*map(float, v)) for v in mesh.vertices]
        if pool.Layout.bUseNormals:
            if mesh.normals is None:
                raise ValueError("Missing normal")
            pool.m_Normals = [Vec3(*map(float, v)) for v in mesh.normals]
        for channel in range(GeometryPool.kNumTexcoords):
            info = pool.Layout.get_texcoord_info(channel)
            src = (mesh.uv0, mesh.uv1, mesh.uv2)[channel]
            txc = pool.get_texcoord_data(channel)
            if info.size == 0:
                continue
            if src is None:
                if channel == 0 and mesh.uv0 is not None:
                    src = mesh.uv0
                else:
                    raise ValueError(f"Missing texcoord{channel}" if fallback_color is None else "x")
            if info.size == 2:
                txc.v2 = [Vec2(float(v[0]), float(v[1])) for v in src]
            elif info.size == 3:
                txc.v3 = [Vec3(float(v[0]), float(v[1]), float(v[2])) for v in src]
            elif info.size == 4:
                txc.v4 = [Vec4(float(v[0]), float(v[1]), float(v[2]), float(v[3])) for v in src]
        if pool.Layout.bUseColors:
            if mesh.colors is None:
                if fallback_color is None:
                    raise ValueError("Missing color")
                pool.m_Colors = [fallback_color] * n
            else:
                pool.m_Colors = [Color32(int(c[0]), int(c[1]), int(c[2]), int(c[3])) for c in mesh.colors]
        if pool.Layout.bUseTangents:
            if mesh.tangents is None:
                raise ValueError("Missing tangent")
            pool.m_Tangents = [Vec4(float(t[0]), float(t[1]), float(t[2]), float(t[3])) for t in mesh.tangents]
        pool.m_Tris = [int(i) for i in mesh.indices]
        return pool
