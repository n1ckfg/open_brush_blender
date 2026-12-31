"""Port of Assets/Scripts/Brushes/MasterBrush.cs."""

from __future__ import annotations

import sys

from typing import List, Optional

from ..geometry_pool import VertexLayout
from ..math3d import Color32, Vec2, Vec3, Vec4


class WriteTrackedList(list):
    """A list that remembers the lowest index written since ``take_min_written()``.

    ``MasterBrush.m_Vertices`` uses it so brushes can tell which quads changed
    and skip recomputing the rest (see the ``UpdateUVs`` methods of
    ``QuadStripBrushStretchUV`` and ``QuadStripUnitizedUVBrush``; the latter
    also wraps ``m_Normals``). Tracking costs a Python call per write, so
    lists nobody reads it from stay plain.
    Writes through anything but a non-negative int index count as writing
    index 0, so the tracking is only ever conservative.
    """

    __slots__ = ("_min_written",)

    def __init__(self, items=()):
        super().__init__(items)
        self._min_written = 0  # treat a new list as fully written

    def __setitem__(self, index, value):
        if type(index) is int and index >= 0:
            if index < self._min_written:
                self._min_written = index
        else:
            self._min_written = 0
        list.__setitem__(self, index, value)

    def take_min_written(self) -> int:
        """Return the lowest index written since the last call, and reset."""
        m = self._min_written
        self._min_written = sys.maxsize
        return m


def _touch_all(name):
    base = getattr(list, name)

    def method(self, *args, **kwargs):
        self._min_written = 0
        return base(self, *args, **kwargs)

    method.__name__ = name
    return method


for _name in ("__delitem__", "__iadd__", "__imul__", "append", "extend", "insert",
              "pop", "remove", "clear", "sort", "reverse"):
    setattr(WriteTrackedList, _name, _touch_all(_name))


class MasterBrush:
    """Fixed-size 1000-quad (6000-vertex) scratch geometry buffer."""

    kActiveStrokeQuads = 1000
    _template = None  # lists of a freshly initialised instance, built once

    def __init__(self, *, track_vertices: bool = True):
        # Building the 6000-vertex lists element by element costs ~4 ms and is
        # repeated for every stroke, so copy them from a template instead. The
        # elements are immutable vectors (code replaces them, never mutates
        # them), so a shallow copy is equivalent.
        template = MasterBrush._template
        if template is None:
            template = MasterBrush._template = MasterBrush._build_template()
        self.m_NumVerts = template["m_NumVerts"]
        self.m_Vertices = (
            WriteTrackedList(template["m_Vertices"])
            if track_vertices
            else list(template["m_Vertices"])
        )
        self.m_Tris = list(template["m_Tris"])
        self.m_Normals = list(template["m_Normals"])
        self.m_UVs = list(template["m_UVs"])
        self.m_UVWs = list(template["m_UVWs"])
        self.m_Colors = list(template["m_Colors"])
        self.m_Tangents = list(template["m_Tangents"])
        self._vertex_layout: Optional[VertexLayout] = None

    @staticmethod
    def _build_template() -> dict:
        num_quads = MasterBrush.kActiveStrokeQuads
        num_verts = num_quads * 6
        quad_uvs = (
            Vec2(0.0, 0.0),
            Vec2(1.0, 0.0),
            Vec2(0.0, 1.0),
            Vec2(0.0, 1.0),
            Vec2(1.0, 0.0),
            Vec2(1.0, 1.0),
        )
        uvs: List[Vec2] = []
        uvws: List[Vec3] = []
        for _i in range(num_quads):
            for uv in quad_uvs:
                uvs.append(Vec2(uv.x, uv.y))
                uvws.append(Vec3(uv.x, uv.y, 0.0))
        return {
            "m_NumVerts": num_verts,
            "m_Vertices": [Vec3.zero] * num_verts,
            "m_Tris": list(range(num_verts)),
            "m_Normals": [Vec3.up] * num_verts,
            "m_UVs": uvs,
            "m_UVWs": uvws,
            "m_Colors": [Color32.white] * num_verts,
            "m_Tangents": [Vec4.zero] * num_verts,
        }

    @property
    def NumVerts(self) -> int:
        return self.m_NumVerts

    num_verts = NumVerts

    @property
    def VertexLayout(self) -> Optional[VertexLayout]:
        return self._vertex_layout

    @VertexLayout.setter
    def VertexLayout(self, value: Optional[VertexLayout]):
        if value is not None:
            if value.texcoord0.size not in (2, 3):
                raise ValueError("MasterBrush requires uv0 size 2 or 3")
            if value.texcoord1.size != 0:
                raise ValueError("MasterBrush requires texcoord1 size 0")
        self._vertex_layout = value

    def Reset(self, numVerts: int = -1):
        count = self.m_NumVerts if numVerts < 0 else numVerts
        for i in range(count):
            self.m_Vertices[i] = Vec3.zero
        self._vertex_layout = None

    reset = Reset

    def OnPoolPut(self):
        pass

    def OnPoolGet(self):
        self.Reset()
