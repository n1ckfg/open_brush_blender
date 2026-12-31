"""Deterministic pure-Python 3D convex hull (Quickhull) for HullBrush / ConcaveHullBrush.

Matches the subset of MIConvexHull used by Tilt Brush / Open Brush. Point-to-
face distances, the hot loop, are evaluated with NumPy using the same float
operations as ``Vec3.dot(normal, p - v0)``, so results are bit-identical to a
pure-Python evaluation.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .math3d import Vec3

try:
    import cython
    _CYTHON_COMPILED = cython.compiled
except ImportError:
    _CYTHON_COMPILED = False

try:
    from ._cy_accel import convex_hull_3d_cy as _convex_hull_3d_cy
except ImportError:
    _convex_hull_3d_cy = None

_DEFAULT_NUMPY_MIN_WORK = 256
_USE_CY_HULL = True


@dataclass
class HullVertex:
    """Vertex record corresponding to ``HullBrush.Vertex`` / ``ConcaveHullBrush.Vertex``."""

    position: Vec3 = field(default_factory=lambda: Vec3.zero)
    definitely_interior: bool = False
    temp_index: int = 0
    temp_normal: Vec3 = field(default_factory=lambda: Vec3.zero)

    def set_data(self, v: Vec3) -> None:
        self.position = Vec3(v.x, v.y, v.z)
        self.definitely_interior = False


@dataclass
class HullFace:
    """Triangular convex hull face with outward unit normal.

    Winding invariant: ``Vec3.dot(Vec3.cross(v1 - v0, v2 - v0), normal) > 0``.
    """

    vertices: Tuple[HullVertex, HullVertex, HullVertex]
    normal: Vec3


@dataclass
class ConvexHull3D:
    """Result of :func:`convex_hull_3d`."""

    points: List[HullVertex]
    faces: List[HullFace]


def _signed_distance(normal: Vec3, v0: Vec3, p: Vec3) -> float:
    return Vec3.dot(normal, p - v0)


def _point_to_line_dist_sq(p: Vec3, a: Vec3, b: Vec3) -> float:
    ab = b - a
    ab_sq = ab.sqr_magnitude
    if ab_sq <= 0.0:
        return (p - a).sqr_magnitude
    ap = p - a
    return Vec3.cross(ap, ab).sqr_magnitude / ab_sq


def _make_outward_face(
    verts: Sequence[HullVertex],
    i0: int,
    i1: int,
    i2: int,
    interior_centroid: Vec3,
) -> Optional[Tuple[Tuple[int, int, int], Vec3]]:
    p0 = verts[i0].position
    p1 = verts[i1].position
    p2 = verts[i2].position
    dx1 = p1.x - p0.x
    dy1 = p1.y - p0.y
    dz1 = p1.z - p0.z
    dx2 = p2.x - p0.x
    dy2 = p2.y - p0.y
    dz2 = p2.z - p0.z
    cx = dy1 * dz2 - dz1 * dy2
    cy = dz1 * dx2 - dx1 * dz2
    cz = dx1 * dy2 - dy1 * dx2
    length = math.sqrt(cx * cx + cy * cy + cz * cz)
    if length <= 1e-18:
        return None
    nx = cx / length
    ny = cy / length
    nz = cz / length
    if (
        nx * (interior_centroid.x - p0.x)
        + ny * (interior_centroid.y - p0.y)
        + nz * (interior_centroid.z - p0.z)
        > 0.0
    ):
        i1, i2 = i2, i1
        nx = -nx
        ny = -ny
        nz = -nz
    return (i0, i1, i2), Vec3(nx, ny, nz)


_NUMPY_MIN_WORK = 256  # points x faces below which plain Python is faster


def _np_farthest_face_cy(points, normals, origins, fids, point_ids, tol):
    n_fids = len(fids)
    out = []
    for vi in point_ids:
        px = points[vi, 0]
        py = points[vi, 1]
        pz = points[vi, 2]
        best = -1
        best_d = tol
        for k in range(n_fids):
            fid = fids[k]
            d = (
                normals[fid, 0] * (px - origins[fid, 0])
                + normals[fid, 1] * (py - origins[fid, 1])
                + normals[fid, 2] * (pz - origins[fid, 2])
            )
            if d > best_d:
                best = k
                best_d = d
        out.append(best)
    return out


def _np_farthest_point_cy(points, normals, origins, fid, point_ids, tol):
    nx = normals[fid, 0]
    ny = normals[fid, 1]
    nz = normals[fid, 2]
    ox = origins[fid, 0]
    oy = origins[fid, 1]
    oz = origins[fid, 2]
    best = -1
    best_d = tol
    k = 0
    for vi in point_ids:
        d = (
            nx * (points[vi, 0] - ox)
            + ny * (points[vi, 1] - oy)
            + nz * (points[vi, 2] - oz)
        )
        if d > best_d:
            best = k
            best_d = d
        k += 1
    return best


def _np_visible_from_cy(points, normals, origins, alive, vi, tol):
    px = points[vi, 0]
    py = points[vi, 1]
    pz = points[vi, 2]
    n_alive = alive.shape[0]
    out = []
    for fid in range(n_alive):
        if alive[fid]:
            d = (
                normals[fid, 0] * (px - origins[fid, 0])
                + normals[fid, 1] * (py - origins[fid, 1])
                + normals[fid, 2] * (pz - origins[fid, 2])
            )
            if d > tol:
                out.append(fid)
    return out


class _FaceTable:
    """Face normals and first-vertex positions, indexed by face id.

    Kept as Python tuples, with NumPy arrays allocated lazily only when a query
    reaches ``_NUMPY_MIN_WORK``: small queries (the many 10-point hulls of
    ConcaveHullBrush) run in Python without paying NumPy setup cost, and large
    ones run in NumPy. Both evaluate
    ``n.x * (p.x - o.x) + n.y * (p.y - o.y) + n.z * (p.z - o.z)``,
    the operations of ``Vec3.dot(normal, p - v0)``, so they agree exactly.
    """

    def __init__(self, vertices: Sequence[HullVertex], capacity: int = 64):
        self.py_points = [(v.position.x, v.position.y, v.position.z) for v in vertices]
        self.py_faces: Dict[int, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}
        self._capacity = capacity
        self._np_ready = False
        self.points: Optional[np.ndarray] = None
        self.normals: Optional[np.ndarray] = None
        self.origins: Optional[np.ndarray] = None
        self.alive: Optional[np.ndarray] = None

    def _ensure_np(self) -> None:
        if self._np_ready:
            return
        self.points = np.array(self.py_points, dtype=np.float64).reshape(-1, 3)
        cap = max(self._capacity, (max(self.py_faces) + 1) if self.py_faces else 0)
        normals = np.zeros((cap, 3), dtype=np.float64)
        origins = np.zeros((cap, 3), dtype=np.float64)
        alive = np.zeros(cap, dtype=bool)
        for fid, (n, o) in self.py_faces.items():
            normals[fid] = n
            origins[fid] = o
            alive[fid] = True
        self.normals = normals
        self.origins = origins
        self.alive = alive
        self._np_ready = True

    def add(self, fid: int, tri: Tuple[int, int, int], normal: Vec3) -> None:
        n = (normal.x, normal.y, normal.z)
        o = self.py_points[tri[0]]
        self.py_faces[fid] = (n, o)
        if not self._np_ready:
            return
        if fid >= len(self.alive):
            grow = max(fid + 1, 2 * len(self.alive))
            for name in ("normals", "origins"):
                arr = np.zeros((grow, 3), dtype=np.float64)
                arr[: len(self.alive)] = getattr(self, name)
                setattr(self, name, arr)
            alive = np.zeros(grow, dtype=bool)
            alive[: len(self.alive)] = self.alive
            self.alive = alive
        self.normals[fid] = n
        self.origins[fid] = o
        self.alive[fid] = True

    def remove(self, fid: int) -> None:
        del self.py_faces[fid]
        if self._np_ready:
            self.alive[fid] = False

    def _np_distances(self, fids, point_ids) -> np.ndarray:
        n = self.normals[fids]
        o = self.origins[fids]
        q = self.points[point_ids]
        return (
            n[None, :, 0] * (q[:, None, 0] - o[None, :, 0])
            + n[None, :, 1] * (q[:, None, 1] - o[None, :, 1])
            + n[None, :, 2] * (q[:, None, 2] - o[None, :, 2])
        )

    def _py_distance(self, fid: int, vi: int) -> float:
        (nx, ny, nz), (ox, oy, oz) = self.py_faces[fid]
        px, py, pz = self.py_points[vi]
        return nx * (px - ox) + ny * (py - oy) + nz * (pz - oz)

    def farthest_face(self, fids: Sequence[int], point_ids: Sequence[int], tol: float) -> List[int]:
        """For each point, the position in ``fids`` of the first face it is farthest outside of, or -1."""
        if len(fids) * len(point_ids) < _NUMPY_MIN_WORK:
            py_points = self.py_points
            py_faces = self.py_faces
            face_rows = [py_faces[fid] for fid in fids]
            out = []
            for vi in point_ids:
                px, py, pz = py_points[vi]
                best, best_d = -1, tol
                for k, ((nx, ny, nz), (ox, oy, oz)) in enumerate(face_rows):
                    d = nx * (px - ox) + ny * (py - oy) + nz * (pz - oz)
                    if d > best_d:
                        best, best_d = k, d
                out.append(best)
            return out
        self._ensure_np()
        if _CYTHON_COMPILED:
            return _np_farthest_face_cy(
                self.points, self.normals, self.origins, fids, point_ids, tol
            )
        d = self._np_distances(np.asarray(fids), np.asarray(point_ids))
        best = d.argmax(axis=1)  # first maximum, like a strict ``>`` scan
        hit = d[np.arange(len(point_ids)), best] > tol
        return np.where(hit, best, -1).tolist()

    def farthest_point(self, fid: int, point_ids: Sequence[int], tol: float) -> int:
        """Position in ``point_ids`` of the first point farthest outside face ``fid``, or -1."""
        if len(point_ids) < _NUMPY_MIN_WORK:
            py_points = self.py_points
            (nx, ny, nz), (ox, oy, oz) = self.py_faces[fid]
            best, best_d = -1, tol
            for k, vi in enumerate(point_ids):
                px, py, pz = py_points[vi]
                d = nx * (px - ox) + ny * (py - oy) + nz * (pz - oz)
                if d > best_d:
                    best, best_d = k, d
            return best
        self._ensure_np()
        if _CYTHON_COMPILED:
            return _np_farthest_point_cy(
                self.points, self.normals, self.origins, fid, point_ids, tol
            )
        d = self._np_distances([fid], point_ids)[:, 0]
        k = int(d.argmax())
        return k if d[k] > tol else -1

    def visible_from(self, vi: int, tol: float) -> List[int]:
        """Live faces that point ``vi`` is more than ``tol`` outside of, in increasing id order."""
        if len(self.py_faces) < _NUMPY_MIN_WORK:
            px, py, pz = self.py_points[vi]
            return [
                fid
                for fid, ((nx, ny, nz), (ox, oy, oz)) in self.py_faces.items()
                if nx * (px - ox) + ny * (py - oy) + nz * (pz - oz) > tol
            ]
        self._ensure_np()
        if _CYTHON_COMPILED:
            return _np_visible_from_cy(
                self.points,
                self.normals,
                self.origins,
                self.alive.view(np.uint8),
                vi,
                tol,
            )
        live = np.flatnonzero(self.alive)
        return live[self._np_distances(live, [vi])[0] > tol].tolist()


def _assign_outside_points(
    table: _FaceTable,
    face_indices: Sequence[int],
    outside: Dict[int, List[int]],
    candidate_ids: Sequence[int],
    tol: float,
) -> None:
    """Give each candidate to the first face it is farthest outside of (beyond ``tol``)."""
    if not candidate_ids or not face_indices:
        return
    for vi, k in zip(candidate_ids, table.farthest_face(face_indices, candidate_ids, tol)):
        if k >= 0:
            outside[face_indices[k]].append(vi)


def _order_horizon(edges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Order directed horizon ridge edges into a loop when possible."""
    if not edges:
        return []
    adj: Dict[int, List[Tuple[int, int]]] = {}
    for e in edges:
        adj.setdefault(e[0], []).append(e)
    ordered: List[Tuple[int, int]] = []
    remaining = set(edges)
    scan = 0
    n_edges = len(edges)
    while remaining:
        while scan < n_edges and edges[scan] not in remaining:
            scan += 1
        if scan >= n_edges:
            break
        cur = edges[scan]
        scan += 1
        while cur in remaining:
            remaining.remove(cur)
            ordered.append(cur)
            nxt = None
            for e in adj.get(cur[1], ()):
                if e in remaining:
                    nxt = e
                    break
            if nxt is None:
                break
            cur = nxt
    return ordered


def convex_hull_3d(
    vertices: Sequence[HullVertex],
    plane_distance_tolerance: float = 1e-6,
) -> Optional[ConvexHull3D]:
    """Compute a deterministic 3D convex hull using Quickhull.

    Returns ``None`` if fewer than 4 vertices are provided or the input is
    coincident, collinear, or coplanar within ``plane_distance_tolerance``.
    """
    n = len(vertices)
    if n < 4:
        return None
    if (
        _convex_hull_3d_cy is not None
        and _USE_CY_HULL
        and _NUMPY_MIN_WORK == _DEFAULT_NUMPY_MIN_WORK
    ):
        return _convex_hull_3d_cy(
            vertices, plane_distance_tolerance, HullFace, ConvexHull3D
        )
    tol = max(float(plane_distance_tolerance), 1e-12)

    # Deduplicate exact-coincident positions deterministically (keep first index).
    unique_indices: List[int] = []
    seen_pos: Set[Tuple[float, float, float]] = set()
    for i, v in enumerate(vertices):
        p = v.position
        key = (p.x, p.y, p.z)
        if key not in seen_pos:
            seen_pos.add(key)
            unique_indices.append(i)
    if len(unique_indices) < 4:
        return None

    # 1. Pick extreme pair along X (tie-break along Y, Z via tuple comparison,
    #    keeping earliest index on exact equality).
    i_min = unique_indices[0]
    i_max = unique_indices[0]
    min_key = (vertices[i_min].position.x, vertices[i_min].position.y, vertices[i_min].position.z)
    max_key = min_key
    for i in unique_indices[1:]:
        p = vertices[i].position
        key = (p.x, p.y, p.z)
        if key < min_key:
            min_key = key
            i_min = i
        if key > max_key:
            max_key = key
            i_max = i
    if i_min == i_max or (vertices[i_max].position - vertices[i_min].position).magnitude <= tol:
        return None

    # 2. Pick vertex farthest from line (i_min, i_max).
    p_min = vertices[i_min].position
    p_max = vertices[i_max].position
    i_third = -1
    best_line_dist_sq = tol * tol
    for i in unique_indices:
        if i == i_min or i == i_max:
            continue
        d_sq = _point_to_line_dist_sq(vertices[i].position, p_min, p_max)
        if d_sq > best_line_dist_sq:
            best_line_dist_sq = d_sq
            i_third = i
    if i_third < 0:
        return None

    # 3. Pick vertex farthest from plane (i_min, i_max, i_third).
    p_third = vertices[i_third].position
    plane_cross = Vec3.cross(p_max - p_min, p_third - p_min)
    plane_len = plane_cross.magnitude
    if plane_len <= 1e-18:
        return None
    plane_normal = plane_cross / plane_len
    i_fourth = -1
    best_plane_dist = tol
    for i in unique_indices:
        if i in (i_min, i_max, i_third):
            continue
        d = abs(_signed_distance(plane_normal, p_min, vertices[i].position))
        if d > best_plane_dist:
            best_plane_dist = d
            i_fourth = i
    if i_fourth < 0:
        return None

    # 4. Build initial tetrahedron with outward-facing winding.
    tet = (i_min, i_max, i_third, i_fourth)
    centroid = (
        vertices[i_min].position
        + vertices[i_max].position
        + vertices[i_third].position
        + vertices[i_fourth].position
    ) * 0.25

    table = _FaceTable(vertices)
    # Face ids only increase and both dicts are filled in id order, so
    # iterating them visits faces in increasing id order.
    faces: Dict[int, Tuple[Tuple[int, int, int], Vec3]] = {}
    outside: Dict[int, List[int]] = {}
    next_fid = 0
    tet_tris = (
        (i_min, i_max, i_third),
        (i_min, i_third, i_fourth),
        (i_min, i_fourth, i_max),
        (i_max, i_fourth, i_third),
    )
    for a, b, c in tet_tris:
        res = _make_outward_face(vertices, a, b, c, centroid)
        if res is None:
            return None
        faces[next_fid] = res
        outside[next_fid] = []
        table.add(next_fid, *res)
        next_fid += 1

    # Assign remaining unique vertices to outside sets.
    tet_set = set(tet)
    initial_candidates = [i for i in unique_indices if i not in tet_set]
    initial_fids = list(faces.keys())
    _assign_outside_points(table, initial_fids, outside, initial_candidates, tol)

    used_apices: Set[int] = set(tet)
    max_iterations = max(len(unique_indices) * 4, 64)
    iterations = 0

    # 5. Iterative Quickhull expansion.
    while iterations < max_iterations:
        # Pick the lowest face id with a non-empty outside set (deterministic).
        active_fid: Optional[int] = None
        for fid in outside:
            if outside[fid]:
                active_fid = fid
                break
        if active_fid is None:
            break
        iterations += 1

        cands = [vi for vi in outside[active_fid] if vi not in used_apices]
        k = table.farthest_point(active_fid, cands, tol) if cands else -1
        apex = cands[k] if k >= 0 else -1

        if apex < 0:
            outside[active_fid].clear()
            continue

        used_apices.add(apex)
        # Collect all visible faces from apex, in increasing face id order.
        visible_fids: List[int] = table.visible_from(apex, tol)
        if not visible_fids:
            outside[active_fid].clear()
            continue

        # Collect directed edges of all visible faces.
        # An internal edge shared by two visible faces appears once as (u, v)
        # and once as (v, u); the horizon ridge consists of edges whose reverse
        # does not appear among visible faces.
        edge_counts: Counter[Tuple[int, int]] = Counter()
        for fid in visible_fids:
            a, b, c = faces[fid][0]
            edge_counts[(a, b)] += 1
            edge_counts[(b, c)] += 1
            edge_counts[(c, a)] += 1

        horizon_edges = [
            (u, v)
            for (u, v), count in edge_counts.items()
            if count == 1 and edge_counts.get((v, u), 0) == 0
        ]
        if not horizon_edges:
            # Degenerate visibility set (e.g., all faces visible due to tolerance).
            outside[active_fid].clear()
            continue

        ordered_horizon = _order_horizon(horizon_edges)

        # Gather orphaned outside vertices from visible faces.
        orphans: List[int] = []
        visible_set = set(visible_fids)
        for fid in visible_fids:
            for vi in outside[fid]:
                if vi != apex and vi not in used_apices:
                    orphans.append(vi)
            del faces[fid]
            del outside[fid]
            table.remove(fid)

        # Build new cone faces connecting horizon edges to apex.
        # Keeping (u, v, apex) preserves the outward winding of the removed face.
        new_fids: List[int] = []
        for u, v in ordered_horizon:
            res = _make_outward_face(vertices, u, v, apex, centroid)
            if res is None:
                continue
            fid = next_fid
            next_fid += 1
            faces[fid] = res
            outside[fid] = []
            table.add(fid, *res)
            new_fids.append(fid)

        if not new_fids:
            # Should not occur on valid geometry; stop cleanly rather than loop.
            break

        if orphans:
            _assign_outside_points(table, new_fids, outside, orphans, tol)

        # Safety check: if all faces were removed unexpectedly, abort.
        if not faces:
            return None

    if not faces:
        return None

    # Build output in deterministic face/vertex order.
    used_vert_indices: List[int] = []
    seen_vert_indices: Set[int] = set()
    out_faces: List[HullFace] = []
    for fid in sorted(faces):
        (i0, i1, i2), normal = faces[fid]
        for idx in (i0, i1, i2):
            if idx not in seen_vert_indices:
                seen_vert_indices.add(idx)
                used_vert_indices.append(idx)
        out_faces.append(
            HullFace(
                vertices=(vertices[i0], vertices[i1], vertices[i2]),
                normal=normal,
            )
        )

    out_points = [vertices[idx] for idx in used_vert_indices]
    return ConvexHull3D(points=out_points, faces=out_faces)


__all__ = ["HullVertex", "HullFace", "ConvexHull3D", "convex_hull_3d"]
