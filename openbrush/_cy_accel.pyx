# cython: language_level=3, binding=True
"""C-level Cython acceleration kernels for openbrush meshing.

All kernels preserve exact IEEE-754 float64 operation order and deterministic
tie-breaking to remain bit-identical to the pure-Python fallbacks.
"""

cimport cython
from cpython.list cimport (
    PyList_Check,
    PyList_GET_ITEM,
    PyList_GET_SIZE,
    PyList_SetItem,
)
from cpython.ref cimport Py_INCREF
from libc.math cimport (
    INFINITY,
    acos,
    atan,
    ceil,
    copysign,
    cos,
    fabs,
    pow,
    sin,
    sqrt,
)
from libc.stdint cimport uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc

from openbrush.math3d cimport (
    Color32,
    Quat,
    Vec2,
    Vec3,
    Vec4,
    _quat,
    _vec2,
    _vec3,
    _vec4,
    clamp,
    clamp01,
    sign,
)
from openbrush.rng cimport StatelessRng

cdef double _PI = 3.141592653589793
cdef double _TWOPI = 6.283185307179586
cdef uint64_t _EMPTY_KEY = 0xFFFFFFFFFFFFFFFFULL

cdef Vec2 _UV_00 = _vec2(0.0, 0.0)
cdef Vec2 _UV_01 = _vec2(0.0, 1.0)
cdef Vec2 _UV_10 = _vec2(1.0, 0.0)
cdef Vec2 _UV_11 = _vec2(1.0, 1.0)
cdef Vec3 _V3_ZERO = _vec3(0.0, 0.0, 0.0)
cdef Vec2 _V2_ZERO = _vec2(0.0, 0.0)
cdef Vec4 _V4_ZERO = _vec4(0.0, 0.0, 0.0, 0.0)
cdef Color32 _C32_CLEAR = Color32(0, 0, 0, 0)


cdef inline void _list_set(object lst, Py_ssize_t idx, object val) except *:
    Py_INCREF(val)
    PyList_SetItem(lst, idx, val)


cdef inline object _list_get(object lst, Py_ssize_t idx):
    return <object>PyList_GET_ITEM(lst, idx)


cdef inline double _ieee_inv(double x) noexcept:
    if x == 0.0:
        return copysign(INFINITY, x)
    return 1.0 / x


cdef inline Color32 _make_color32(int r, int g, int b, int a):
    cdef Color32 c = Color32.__new__(Color32)
    c.r = 0 if r < 0 else (255 if r > 255 else r)
    c.g = 0 if g < 0 else (255 if g > 255 else g)
    c.b = 0 if b < 0 else (255 if b > 255 else b)
    c.a = 0 if a < 0 else (255 if a > 255 else a)
    return c


cdef inline int _clamp_byte_d(double v) noexcept:
    cdef int iv = <int>v
    if iv < 0:
        return 0
    if iv > 255:
        return 255
    return iv


cdef inline void _q_mul_v3(
    double qx, double qy, double qz, double qw,
    double vx, double vy, double vz,
    double *ox, double *oy, double *oz,
) noexcept:
    cdef double x2 = qx * 2.0
    cdef double y2 = qy * 2.0
    cdef double z2 = qz * 2.0
    cdef double xx = qx * x2
    cdef double yy = qy * y2
    cdef double zz = qz * z2
    cdef double xy = qx * y2
    cdef double xz = qx * z2
    cdef double yz = qy * z2
    cdef double wx = qw * x2
    cdef double wy = qw * y2
    cdef double wz = qw * z2
    ox[0] = (1.0 - (yy + zz)) * vx + (xy - wz) * vy + (xz + wy) * vz
    oy[0] = (xy + wz) * vx + (1.0 - (xx + zz)) * vy + (yz - wx) * vz
    oz[0] = (xz - wy) * vx + (yz + wx) * vy + (1.0 - (xx + yy)) * vz


cdef inline Vec3 _v3_slerp(Vec3 a, Vec3 b, double t):
    cdef double tt = clamp01(t)
    cdef double ax = a.x, ay = a.y, az = a.z
    cdef double bx = b.x, by = b.y, bz = b.z
    cdef double mag_a = sqrt(ax * ax + ay * ay + az * az)
    cdef double mag_b = sqrt(bx * bx + by * by + bz * bz)
    if mag_a < 1e-5 or mag_b < 1e-5:
        return _vec3(ax + (bx - ax) * tt, ay + (by - ay) * tt, az + (bz - az) * tt)
    cdef double dot = (ax * bx + ay * by + az * bz) / (mag_a * mag_b)
    dot = clamp(dot, -1.0, 1.0)
    if dot > 0.99995 or dot < -0.99995:
        return _vec3(ax + (bx - ax) * tt, ay + (by - ay) * tt, az + (bz - az) * tt)
    cdef double theta = acos(dot)
    cdef double sin_theta = sin(theta)
    if fabs(sin_theta) < 1e-6:
        return _vec3(ax + (bx - ax) * tt, ay + (by - ay) * tt, az + (bz - az) * tt)
    cdef double w1 = sin((1.0 - tt) * theta) / sin_theta
    cdef double w2 = sin(tt * theta) / sin_theta
    cdef double mag = mag_a + (mag_b - mag_a) * tt
    cdef double s1 = w1 / mag_a
    cdef double s2 = w2 / mag_b
    return _vec3(
        (ax * s1 + bx * s2) * mag,
        (ay * s1 + by * s2) * mag,
        (az * s1 + bz * s2) * mag,
    )


cdef inline double _v3_dist(Vec3 a, Vec3 b) noexcept:
    cdef double dx = a.x - b.x
    cdef double dy = a.y - b.y
    cdef double dz = a.z - b.z
    return sqrt(dx * dx + dy * dy + dz * dz)


cdef inline void _commit_min_written(object lst, Py_ssize_t min_w):
    cdef Py_ssize_t old_w = lst._min_written
    if min_w < old_w:
        lst._min_written = min_w


# ======================================================================
# Kernel A: Typed vertex / attribute packers (works on list & subclasses)
# ======================================================================
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void pack_vec2_cy(
    object lst,
    Py_ssize_t start,
    Py_ssize_t count,
    float[:, ::1] out,
):
    if not PyList_Check(lst):
        raise TypeError("Expected list")
    if start < 0 or count < 0 or start + count > PyList_GET_SIZE(lst):
        raise IndexError("pack_vec2_cy range out of bounds")
    cdef Py_ssize_t i
    cdef Vec2 v
    for i in range(count):
        v = <Vec2>PyList_GET_ITEM(lst, start + i)
        out[i, 0] = <float>v.x
        out[i, 1] = <float>v.y


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void pack_vec3_cy(
    object lst,
    Py_ssize_t start,
    Py_ssize_t count,
    float[:, ::1] out,
):
    if not PyList_Check(lst):
        raise TypeError("Expected list")
    if start < 0 or count < 0 or start + count > PyList_GET_SIZE(lst):
        raise IndexError("pack_vec3_cy range out of bounds")
    cdef Py_ssize_t i
    cdef Vec3 v
    for i in range(count):
        v = <Vec3>PyList_GET_ITEM(lst, start + i)
        out[i, 0] = <float>v.x
        out[i, 1] = <float>v.y
        out[i, 2] = <float>v.z


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void pack_vec4_cy(
    object lst,
    Py_ssize_t start,
    Py_ssize_t count,
    float[:, ::1] out,
):
    if not PyList_Check(lst):
        raise TypeError("Expected list")
    if start < 0 or count < 0 or start + count > PyList_GET_SIZE(lst):
        raise IndexError("pack_vec4_cy range out of bounds")
    cdef Py_ssize_t i
    cdef Vec4 v
    for i in range(count):
        v = <Vec4>PyList_GET_ITEM(lst, start + i)
        out[i, 0] = <float>v.x
        out[i, 1] = <float>v.y
        out[i, 2] = <float>v.z
        out[i, 3] = <float>v.w


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void pack_color32_cy(
    object lst,
    Py_ssize_t start,
    Py_ssize_t count,
    unsigned char[:, ::1] out,
):
    if not PyList_Check(lst):
        raise TypeError("Expected list")
    if start < 0 or count < 0 or start + count > PyList_GET_SIZE(lst):
        raise IndexError("pack_color32_cy range out of bounds")
    cdef Py_ssize_t i
    cdef Color32 c
    for i in range(count):
        c = <Color32>PyList_GET_ITEM(lst, start + i)
        out[i, 0] = <unsigned char>c.r
        out[i, 1] = <unsigned char>c.g
        out[i, 2] = <unsigned char>c.b
        out[i, 3] = <unsigned char>c.a


# ======================================================================
# Kernel B: Pure-C deterministic 3D Quickhull
# ======================================================================
cdef inline bint _hull_make_outward_face(
    double *px, double *py, double *pz,
    int i0, int i1, int i2,
    double cx0, double cy0, double cz0,
    int *o0, int *o1, int *o2,
    double *onx, double *ony, double *onz,
) noexcept:
    cdef double p0x = px[i0], p0y = py[i0], p0z = pz[i0]
    cdef double dx1 = px[i1] - p0x, dy1 = py[i1] - p0y, dz1 = pz[i1] - p0z
    cdef double dx2 = px[i2] - p0x, dy2 = py[i2] - p0y, dz2 = pz[i2] - p0z
    cdef double cx = dy1 * dz2 - dz1 * dy2
    cdef double cy = dz1 * dx2 - dx1 * dz2
    cdef double cz = dx1 * dy2 - dy1 * dx2
    cdef double length = sqrt(cx * cx + cy * cy + cz * cz)
    if length <= 1e-18:
        return 0
    cdef double nx = cx / length
    cdef double ny = cy / length
    cdef double nz = cz / length
    cdef int tmp
    if nx * (cx0 - p0x) + ny * (cy0 - p0y) + nz * (cz0 - p0z) > 0.0:
        tmp = i1
        i1 = i2
        i2 = tmp
        nx = -nx
        ny = -ny
        nz = -nz
    o0[0] = i0
    o1[0] = i1
    o2[0] = i2
    onx[0] = nx
    ony[0] = ny
    onz[0] = nz
    return 1


cdef inline int _ht_hash(uint64_t key, int mask) noexcept:
    cdef uint64_t h = key
    h ^= h >> 33
    h *= 0xff51afd7ed558ccdULL
    h ^= h >> 33
    h *= 0xc4ceb9fe1a85ec53ULL
    h ^= h >> 33
    return <int>(h & (<uint64_t>mask))


cdef inline void _ht_inc(uint64_t *keys, int *vals, int mask, uint64_t key) noexcept:
    cdef int slot = _ht_hash(key, mask)
    while True:
        if keys[slot] == _EMPTY_KEY:
            keys[slot] = key
            vals[slot] = 1
            return
        if keys[slot] == key:
            vals[slot] += 1
            return
        slot = (slot + 1) & mask


cdef inline int _ht_get(uint64_t *keys, int *vals, int mask, uint64_t key) noexcept:
    cdef int slot = _ht_hash(key, mask)
    while True:
        if keys[slot] == _EMPTY_KEY:
            return 0
        if keys[slot] == key:
            return vals[slot]
        slot = (slot + 1) & mask


cdef inline int _ensure_face_cap(
    int needed, int *cap_ptr,
    int **f_v0, int **f_v1, int **f_v2,
    double **f_nx, double **f_ny, double **f_nz,
    double **f_ox, double **f_oy, double **f_oz,
    unsigned char **f_alive,
    int ***f_out_data, int **f_out_len, int **f_out_cap,
) noexcept:
    cdef int old_cap = cap_ptr[0]
    if needed <= old_cap:
        return 0
    cdef int new_cap = old_cap * 2
    if new_cap < needed:
        new_cap = needed
    cdef int *tv0 = <int*>realloc(f_v0[0], new_cap * sizeof(int))
    cdef int *tv1 = <int*>realloc(f_v1[0], new_cap * sizeof(int))
    cdef int *tv2 = <int*>realloc(f_v2[0], new_cap * sizeof(int))
    cdef double *tnx = <double*>realloc(f_nx[0], new_cap * sizeof(double))
    cdef double *tny = <double*>realloc(f_ny[0], new_cap * sizeof(double))
    cdef double *tnz = <double*>realloc(f_nz[0], new_cap * sizeof(double))
    cdef double *tox = <double*>realloc(f_ox[0], new_cap * sizeof(double))
    cdef double *toy = <double*>realloc(f_oy[0], new_cap * sizeof(double))
    cdef double *toz = <double*>realloc(f_oz[0], new_cap * sizeof(double))
    cdef unsigned char *ta = <unsigned char*>realloc(f_alive[0], new_cap * sizeof(unsigned char))
    cdef int **tod = <int**>realloc(f_out_data[0], new_cap * sizeof(int*))
    cdef int *tol = <int*>realloc(f_out_len[0], new_cap * sizeof(int))
    cdef int *toc = <int*>realloc(f_out_cap[0], new_cap * sizeof(int))
    if tv0 != NULL:
        f_v0[0] = tv0
    if tv1 != NULL:
        f_v1[0] = tv1
    if tv2 != NULL:
        f_v2[0] = tv2
    if tnx != NULL:
        f_nx[0] = tnx
    if tny != NULL:
        f_ny[0] = tny
    if tnz != NULL:
        f_nz[0] = tnz
    if tox != NULL:
        f_ox[0] = tox
    if toy != NULL:
        f_oy[0] = toy
    if toz != NULL:
        f_oz[0] = toz
    if ta != NULL:
        f_alive[0] = ta
    if tod != NULL:
        f_out_data[0] = tod
    if tol != NULL:
        f_out_len[0] = tol
    if toc != NULL:
        f_out_cap[0] = toc
    if (
        tv0 == NULL or tv1 == NULL or tv2 == NULL
        or tnx == NULL or tny == NULL or tnz == NULL
        or tox == NULL or toy == NULL or toz == NULL
        or ta == NULL or tod == NULL or tol == NULL or toc == NULL
    ):
        return -1
    cdef int k
    for k in range(old_cap, new_cap):
        ta[k] = 0
        tod[k] = NULL
        tol[k] = 0
        toc[k] = 0
    cap_ptr[0] = new_cap
    return 0


cdef inline int _face_outside_push(
    int fid, int vi, int **f_out_data, int *f_out_len, int *f_out_cap
) noexcept:
    cdef int ln = f_out_len[fid]
    cdef int cp = f_out_cap[fid]
    cdef int new_cp
    cdef int *buf
    if ln >= cp:
        new_cp = 8 if cp == 0 else cp * 2
        buf = <int*>realloc(f_out_data[fid], new_cp * sizeof(int))
        if buf == NULL:
            return -1
        f_out_data[fid] = buf
        f_out_cap[fid] = new_cp
    f_out_data[fid][ln] = vi
    f_out_len[fid] = ln + 1
    return 0


cdef inline int _int_buf_push(int **buf, int *ln, int *cp, int val) noexcept:
    cdef int cur = ln[0]
    cdef int new_cp
    cdef int *nb
    if cur >= cp[0]:
        new_cp = 32 if cp[0] == 0 else cp[0] * 2
        nb = <int*>realloc(buf[0], new_cp * sizeof(int))
        if nb == NULL:
            return -1
        buf[0] = nb
        cp[0] = new_cp
    buf[0][cur] = val
    ln[0] = cur + 1
    return 0


cpdef object convex_hull_3d_cy(
    object vertices,
    double plane_distance_tolerance,
    object hull_face_cls,
    object convex_hull_cls,
):
    cdef list verts = vertices if type(vertices) is list else list(vertices)
    cdef int n = <int>PyList_GET_SIZE(verts)
    if n < 4:
        return None
    cdef double tol = plane_distance_tolerance
    if tol < 1e-12:
        tol = 1e-12

    cdef double *px = NULL
    cdef double *py = NULL
    cdef double *pz = NULL
    cdef int *unique_idx = NULL
    cdef unsigned char *used_apices = NULL
    cdef unsigned char *seen_vert = NULL

    cdef int f_cap = 0
    cdef int next_fid = 0
    cdef int *f_v0 = NULL
    cdef int *f_v1 = NULL
    cdef int *f_v2 = NULL
    cdef double *f_nx = NULL
    cdef double *f_ny = NULL
    cdef double *f_nz = NULL
    cdef double *f_ox = NULL
    cdef double *f_oy = NULL
    cdef double *f_oz = NULL
    cdef unsigned char *f_alive = NULL
    cdef int **f_out_data = NULL
    cdef int *f_out_len = NULL
    cdef int *f_out_cap = NULL

    cdef int *vis_buf = NULL
    cdef int vis_cap = 0
    cdef int *eu_buf = NULL
    cdef int *ev_buf = NULL
    cdef int e_cap = 0
    cdef uint64_t *ht_keys = NULL
    cdef int *ht_vals = NULL
    cdef int ht_cap = 0
    cdef int *hu_buf = NULL
    cdef int *hv_buf = NULL
    cdef int *ou_buf = NULL
    cdef int *ov_buf = NULL
    cdef int *adj_head = NULL
    cdef int *adj_tail = NULL
    cdef int *adj_next = NULL
    cdef unsigned char *h_rem = NULL
    cdef int *orph_buf = NULL
    cdef int orph_cap = 0
    cdef int *newf_buf = NULL
    cdef int newf_cap = 0

    cdef int i, j, k, nu, idx, fid, vi
    cdef int i_min, i_max, i_third, i_fourth
    cdef int a, b, c, u, v
    cdef int i0, i1, i2
    cdef double x, y, z
    cdef double min_x, min_y, min_z, max_x, max_y, max_z
    cdef double p_min_x, p_min_y, p_min_z, p_max_x, p_max_y, p_max_z
    cdef double abx, aby, abz, ab_sq, apx, apy, apz, cx, cy, cz, d_sq, best_line_dist_sq
    cdef double dx2, dy2, dz2, plane_len, pnx, pny, pnz, d, best_plane_dist
    cdef double cent_x, cent_y, cent_z
    cdef double nx, ny, nz, ox, oy, oz, best_d
    cdef int best_k, max_iterations, iterations, active_fid, apex
    cdef int n_vis, m_edges, need_ht, ht_mask, h_len, o_len, scan, cur_e, nxt_e, head_e, u_node
    cdef int n_orph, n_newf, n_alive_final, n_cands
    cdef int tet_tris[4][3]
    cdef int o0, o1, o2
    cdef uint64_t ekey, rkey
    cdef Vec3 p
    cdef set seen_pos
    cdef tuple pkey
    cdef list out_faces, out_points
    cdef object hv0, hv1, hv2

    try:
        px = <double*>malloc(n * sizeof(double))
        py = <double*>malloc(n * sizeof(double))
        pz = <double*>malloc(n * sizeof(double))
        unique_idx = <int*>malloc(n * sizeof(int))
        used_apices = <unsigned char*>calloc(n, sizeof(unsigned char))
        if px == NULL or py == NULL or pz == NULL or unique_idx == NULL or used_apices == NULL:
            raise MemoryError()

        seen_pos = set()
        nu = 0
        for i in range(n):
            p = verts[i].position
            x = p.x
            y = p.y
            z = p.z
            px[i] = x
            py[i] = y
            pz[i] = z
            pkey = (x, y, z)
            if pkey not in seen_pos:
                seen_pos.add(pkey)
                unique_idx[nu] = i
                nu += 1

        if nu < 4:
            return None

        # 1. Extreme pair along (X, Y, Z).
        i_min = unique_idx[0]
        i_max = unique_idx[0]
        min_x = px[i_min]; min_y = py[i_min]; min_z = pz[i_min]
        max_x = min_x; max_y = min_y; max_z = min_z
        for k in range(1, nu):
            idx = unique_idx[k]
            x = px[idx]; y = py[idx]; z = pz[idx]
            if (x < min_x) or (x == min_x and (y < min_y or (y == min_y and z < min_z))):
                min_x = x; min_y = y; min_z = z
                i_min = idx
            if (x > max_x) or (x == max_x and (y > max_y or (y == max_y and z > max_z))):
                max_x = x; max_y = y; max_z = z
                i_max = idx

        abx = px[i_max] - px[i_min]
        aby = py[i_max] - py[i_min]
        abz = pz[i_max] - pz[i_min]
        if i_min == i_max or sqrt(abx * abx + aby * aby + abz * abz) <= tol:
            return None

        # 2. Vertex farthest from line (i_min, i_max).
        p_min_x = px[i_min]; p_min_y = py[i_min]; p_min_z = pz[i_min]
        p_max_x = px[i_max]; p_max_y = py[i_max]; p_max_z = pz[i_max]
        ab_sq = abx * abx + aby * aby + abz * abz
        i_third = -1
        best_line_dist_sq = tol * tol
        for k in range(nu):
            idx = unique_idx[k]
            if idx == i_min or idx == i_max:
                continue
            apx = px[idx] - p_min_x
            apy = py[idx] - p_min_y
            apz = pz[idx] - p_min_z
            if ab_sq <= 0.0:
                d_sq = apx * apx + apy * apy + apz * apz
            else:
                cx = apy * abz - apz * aby
                cy = apz * abx - apx * abz
                cz = apx * aby - apy * abx
                d_sq = (cx * cx + cy * cy + cz * cz) / ab_sq
            if d_sq > best_line_dist_sq:
                best_line_dist_sq = d_sq
                i_third = idx
        if i_third < 0:
            return None

        # 3. Vertex farthest from plane (i_min, i_max, i_third).
        dx2 = px[i_third] - p_min_x
        dy2 = py[i_third] - p_min_y
        dz2 = pz[i_third] - p_min_z
        cx = aby * dz2 - abz * dy2
        cy = abz * dx2 - abx * dz2
        cz = abx * dy2 - aby * dx2
        plane_len = sqrt(cx * cx + cy * cy + cz * cz)
        if plane_len <= 1e-18:
            return None
        pnx = cx / plane_len
        pny = cy / plane_len
        pnz = cz / plane_len
        i_fourth = -1
        best_plane_dist = tol
        for k in range(nu):
            idx = unique_idx[k]
            if idx == i_min or idx == i_max or idx == i_third:
                continue
            d = fabs(
                pnx * (px[idx] - p_min_x)
                + pny * (py[idx] - p_min_y)
                + pnz * (pz[idx] - p_min_z)
            )
            if d > best_plane_dist:
                best_plane_dist = d
                i_fourth = idx
        if i_fourth < 0:
            return None

        # 4. Initial tetrahedron (left-to-right addition matches Python Vec3 sum).
        cent_x = (((px[i_min] + px[i_max]) + px[i_third]) + px[i_fourth]) * 0.25
        cent_y = (((py[i_min] + py[i_max]) + py[i_third]) + py[i_fourth]) * 0.25
        cent_z = (((pz[i_min] + pz[i_max]) + pz[i_third]) + pz[i_fourth]) * 0.25

        f_cap = nu * 2
        if f_cap < 64:
            f_cap = 64
        f_v0 = <int*>malloc(f_cap * sizeof(int))
        f_v1 = <int*>malloc(f_cap * sizeof(int))
        f_v2 = <int*>malloc(f_cap * sizeof(int))
        f_nx = <double*>malloc(f_cap * sizeof(double))
        f_ny = <double*>malloc(f_cap * sizeof(double))
        f_nz = <double*>malloc(f_cap * sizeof(double))
        f_ox = <double*>malloc(f_cap * sizeof(double))
        f_oy = <double*>malloc(f_cap * sizeof(double))
        f_oz = <double*>malloc(f_cap * sizeof(double))
        f_alive = <unsigned char*>calloc(f_cap, sizeof(unsigned char))
        f_out_data = <int**>calloc(f_cap, sizeof(int*))
        f_out_len = <int*>calloc(f_cap, sizeof(int))
        f_out_cap = <int*>calloc(f_cap, sizeof(int))
        adj_head = <int*>malloc(n * sizeof(int))
        adj_tail = <int*>malloc(n * sizeof(int))
        if (
            f_v0 == NULL or f_v1 == NULL or f_v2 == NULL
            or f_nx == NULL or f_ny == NULL or f_nz == NULL
            or f_ox == NULL or f_oy == NULL or f_oz == NULL
            or f_alive == NULL or f_out_data == NULL or f_out_len == NULL or f_out_cap == NULL
            or adj_head == NULL or adj_tail == NULL
        ):
            raise MemoryError()
        for i in range(n):
            adj_head[i] = -1
            adj_tail[i] = -1

        tet_tris[0][0] = i_min; tet_tris[0][1] = i_max; tet_tris[0][2] = i_third
        tet_tris[1][0] = i_min; tet_tris[1][1] = i_third; tet_tris[1][2] = i_fourth
        tet_tris[2][0] = i_min; tet_tris[2][1] = i_fourth; tet_tris[2][2] = i_max
        tet_tris[3][0] = i_max; tet_tris[3][1] = i_fourth; tet_tris[3][2] = i_third

        next_fid = 0
        for i in range(4):
            if not _hull_make_outward_face(
                px, py, pz,
                tet_tris[i][0], tet_tris[i][1], tet_tris[i][2],
                cent_x, cent_y, cent_z,
                &o0, &o1, &o2, &nx, &ny, &nz,
            ):
                return None
            f_v0[next_fid] = o0
            f_v1[next_fid] = o1
            f_v2[next_fid] = o2
            f_nx[next_fid] = nx
            f_ny[next_fid] = ny
            f_nz[next_fid] = nz
            f_ox[next_fid] = px[o0]
            f_oy[next_fid] = py[o0]
            f_oz[next_fid] = pz[o0]
            f_alive[next_fid] = 1
            next_fid += 1

        used_apices[i_min] = 1
        used_apices[i_max] = 1
        used_apices[i_third] = 1
        used_apices[i_fourth] = 1

        # Assign remaining unique vertices to initial 4 faces.
        for k in range(nu):
            vi = unique_idx[k]
            if used_apices[vi]:
                continue
            x = px[vi]; y = py[vi]; z = pz[vi]
            best_k = -1
            best_d = tol
            for j in range(4):
                d = (
                    f_nx[j] * (x - f_ox[j])
                    + f_ny[j] * (y - f_oy[j])
                    + f_nz[j] * (z - f_oz[j])
                )
                if d > best_d:
                    best_k = j
                    best_d = d
            if best_k >= 0:
                if _face_outside_push(best_k, vi, f_out_data, f_out_len, f_out_cap) < 0:
                    raise MemoryError()

        # 5. Iterative Quickhull expansion.
        max_iterations = nu * 4
        if max_iterations < 64:
            max_iterations = 64
        iterations = 0
        while iterations < max_iterations:
            active_fid = -1
            for fid in range(next_fid):
                if f_alive[fid] and f_out_len[fid] > 0:
                    active_fid = fid
                    break
            if active_fid < 0:
                break
            iterations += 1

            nx = f_nx[active_fid]; ny = f_ny[active_fid]; nz = f_nz[active_fid]
            ox = f_ox[active_fid]; oy = f_oy[active_fid]; oz = f_oz[active_fid]
            apex = -1
            best_d = tol
            n_cands = f_out_len[active_fid]
            for j in range(n_cands):
                vi = f_out_data[active_fid][j]
                if used_apices[vi]:
                    continue
                d = nx * (px[vi] - ox) + ny * (py[vi] - oy) + nz * (pz[vi] - oz)
                if d > best_d:
                    apex = vi
                    best_d = d
            if apex < 0:
                f_out_len[active_fid] = 0
                continue

            used_apices[apex] = 1
            x = px[apex]; y = py[apex]; z = pz[apex]

            # Collect all visible faces in increasing fid order.
            n_vis = 0
            for fid in range(next_fid):
                if f_alive[fid]:
                    d = (
                        f_nx[fid] * (x - f_ox[fid])
                        + f_ny[fid] * (y - f_oy[fid])
                        + f_nz[fid] * (z - f_oz[fid])
                    )
                    if d > tol:
                        if _int_buf_push(&vis_buf, &n_vis, &vis_cap, fid) < 0:
                            raise MemoryError()
            if n_vis == 0:
                f_out_len[active_fid] = 0
                continue

            # Collect directed edges of visible faces.
            m_edges = n_vis * 3
            if m_edges > e_cap:
                e_cap = m_edges * 2
                if e_cap < 64:
                    e_cap = 64
                eu_buf = <int*>realloc(eu_buf, e_cap * sizeof(int))
                ev_buf = <int*>realloc(ev_buf, e_cap * sizeof(int))
                hu_buf = <int*>realloc(hu_buf, e_cap * sizeof(int))
                hv_buf = <int*>realloc(hv_buf, e_cap * sizeof(int))
                ou_buf = <int*>realloc(ou_buf, e_cap * sizeof(int))
                ov_buf = <int*>realloc(ov_buf, e_cap * sizeof(int))
                adj_next = <int*>realloc(adj_next, e_cap * sizeof(int))
                h_rem = <unsigned char*>realloc(h_rem, e_cap * sizeof(unsigned char))
                if (
                    eu_buf == NULL or ev_buf == NULL or hu_buf == NULL or hv_buf == NULL
                    or ou_buf == NULL or ov_buf == NULL or adj_next == NULL or h_rem == NULL
                ):
                    raise MemoryError()

            need_ht = 16
            while need_ht < m_edges * 2:
                need_ht *= 2
            if need_ht > ht_cap:
                ht_cap = need_ht
                ht_keys = <uint64_t*>realloc(ht_keys, ht_cap * sizeof(uint64_t))
                ht_vals = <int*>realloc(ht_vals, ht_cap * sizeof(int))
                if ht_keys == NULL or ht_vals == NULL:
                    raise MemoryError()
            ht_mask = need_ht - 1
            for j in range(need_ht):
                ht_keys[j] = _EMPTY_KEY
                ht_vals[j] = 0

            j = 0
            for i in range(n_vis):
                fid = vis_buf[i]
                a = f_v0[fid]; b = f_v1[fid]; c = f_v2[fid]
                eu_buf[j] = a; ev_buf[j] = b
                _ht_inc(ht_keys, ht_vals, ht_mask, ((<uint64_t><uint32_t>a) << 32) | (<uint32_t>b))
                j += 1
                eu_buf[j] = b; ev_buf[j] = c
                _ht_inc(ht_keys, ht_vals, ht_mask, ((<uint64_t><uint32_t>b) << 32) | (<uint32_t>c))
                j += 1
                eu_buf[j] = c; ev_buf[j] = a
                _ht_inc(ht_keys, ht_vals, ht_mask, ((<uint64_t><uint32_t>c) << 32) | (<uint32_t>a))
                j += 1

            # Extract horizon edges in exact insertion order.
            h_len = 0
            for j in range(m_edges):
                u = eu_buf[j]; v = ev_buf[j]
                ekey = ((<uint64_t><uint32_t>u) << 32) | (<uint32_t>v)
                rkey = ((<uint64_t><uint32_t>v) << 32) | (<uint32_t>u)
                if _ht_get(ht_keys, ht_vals, ht_mask, ekey) == 1 and _ht_get(ht_keys, ht_vals, ht_mask, rkey) == 0:
                    hu_buf[h_len] = u
                    hv_buf[h_len] = v
                    adj_next[h_len] = -1
                    if adj_head[u] < 0:
                        adj_head[u] = h_len
                    else:
                        adj_next[adj_tail[u]] = h_len
                    adj_tail[u] = h_len
                    h_rem[h_len] = 1
                    h_len += 1

            if h_len == 0:
                for j in range(n_vis):
                    pass
                f_out_len[active_fid] = 0
                continue

            # Order horizon edges deterministically (matches _order_horizon).
            o_len = 0
            scan = 0
            while o_len < h_len:
                while scan < h_len and not h_rem[scan]:
                    scan += 1
                if scan >= h_len:
                    break
                cur_e = scan
                scan += 1
                while cur_e >= 0 and h_rem[cur_e]:
                    h_rem[cur_e] = 0
                    ou_buf[o_len] = hu_buf[cur_e]
                    ov_buf[o_len] = hv_buf[cur_e]
                    o_len += 1
                    nxt_e = -1
                    head_e = adj_head[hv_buf[cur_e]]
                    while head_e >= 0:
                        if h_rem[head_e]:
                            nxt_e = head_e
                            break
                        head_e = adj_next[head_e]
                    cur_e = nxt_e

            # Clear adjacency list entries we touched.
            for j in range(h_len):
                u_node = hu_buf[j]
                adj_head[u_node] = -1
                adj_tail[u_node] = -1

            # Gather orphans & remove visible faces.
            n_orph = 0
            for i in range(n_vis):
                fid = vis_buf[i]
                n_cands = f_out_len[fid]
                for j in range(n_cands):
                    vi = f_out_data[fid][j]
                    if vi != apex and not used_apices[vi]:
                        if _int_buf_push(&orph_buf, &n_orph, &orph_cap, vi) < 0:
                            raise MemoryError()
                f_out_len[fid] = 0
                f_alive[fid] = 0

            # Build new cone faces connecting horizon edges to apex.
            if _ensure_face_cap(
                next_fid + o_len, &f_cap,
                &f_v0, &f_v1, &f_v2,
                &f_nx, &f_ny, &f_nz,
                &f_ox, &f_oy, &f_oz,
                &f_alive,
                &f_out_data, &f_out_len, &f_out_cap,
            ) < 0:
                raise MemoryError()

            n_newf = 0
            for j in range(o_len):
                if not _hull_make_outward_face(
                    px, py, pz,
                    ou_buf[j], ov_buf[j], apex,
                    cent_x, cent_y, cent_z,
                    &o0, &o1, &o2, &nx, &ny, &nz,
                ):
                    continue
                fid = next_fid
                next_fid += 1
                f_v0[fid] = o0
                f_v1[fid] = o1
                f_v2[fid] = o2
                f_nx[fid] = nx
                f_ny[fid] = ny
                f_nz[fid] = nz
                f_ox[fid] = px[o0]
                f_oy[fid] = py[o0]
                f_oz[fid] = pz[o0]
                f_alive[fid] = 1
                if _int_buf_push(&newf_buf, &n_newf, &newf_cap, fid) < 0:
                    raise MemoryError()

            if n_newf == 0:
                break

            # Assign orphans to new faces.
            for i in range(n_orph):
                vi = orph_buf[i]
                x = px[vi]; y = py[vi]; z = pz[vi]
                best_k = -1
                best_d = tol
                for j in range(n_newf):
                    fid = newf_buf[j]
                    d = (
                        f_nx[fid] * (x - f_ox[fid])
                        + f_ny[fid] * (y - f_oy[fid])
                        + f_nz[fid] * (z - f_oz[fid])
                    )
                    if d > best_d:
                        best_k = j
                        best_d = d
                if best_k >= 0:
                    if _face_outside_push(newf_buf[best_k], vi, f_out_data, f_out_len, f_out_cap) < 0:
                        raise MemoryError()

            # Check if any faces remain alive.
            n_alive_final = 0
            for fid in range(next_fid):
                if f_alive[fid]:
                    n_alive_final = 1
                    break
            if not n_alive_final:
                return None

        # Build output in deterministic increasing fid order.
        seen_vert = <unsigned char*>calloc(n, sizeof(unsigned char))
        if seen_vert == NULL:
            raise MemoryError()
        out_faces = []
        out_points = []
        for fid in range(next_fid):
            if not f_alive[fid]:
                continue
            i0 = f_v0[fid]; i1 = f_v1[fid]; i2 = f_v2[fid]
            hv0 = _list_get(verts, i0)
            hv1 = _list_get(verts, i1)
            hv2 = _list_get(verts, i2)
            if not seen_vert[i0]:
                seen_vert[i0] = 1
                out_points.append(hv0)
            if not seen_vert[i1]:
                seen_vert[i1] = 1
                out_points.append(hv1)
            if not seen_vert[i2]:
                seen_vert[i2] = 1
                out_points.append(hv2)
            out_faces.append(
                hull_face_cls((hv0, hv1, hv2), _vec3(f_nx[fid], f_ny[fid], f_nz[fid]))
            )
        if not out_faces:
            return None
        return convex_hull_cls(points=out_points, faces=out_faces)
    finally:
        if f_out_data != NULL:
            for fid in range(next_fid):
                if f_out_data[fid] != NULL:
                    free(f_out_data[fid])
            free(f_out_data)
        free(f_out_len)
        free(f_out_cap)
        free(f_v0); free(f_v1); free(f_v2)
        free(f_nx); free(f_ny); free(f_nz)
        free(f_ox); free(f_oy); free(f_oz)
        free(f_alive)
        free(px); free(py); free(pz)
        free(unique_idx)
        free(used_apices)
        free(seen_vert)
        free(vis_buf)
        free(eu_buf); free(ev_buf)
        free(ht_keys); free(ht_vals)
        free(hu_buf); free(hv_buf)
        free(ou_buf); free(ov_buf)
        free(adj_head); free(adj_tail); free(adj_next)
        free(h_rem)
        free(orph_buf)
        free(newf_buf)


# ======================================================================
# Kernel C: BaseBrushScript & QuadStrip* C kernels
# ======================================================================
cpdef tuple compute_surface_frame_new_cy(Vec3 vPreferredR, Vec3 nMove, Quat ori):
    cdef double fx, fy, fz, ux, uy, uz
    _q_mul_v3(ori.x, ori.y, ori.z, ori.w, 0.0, 0.0, 1.0, &fx, &fy, &fz)
    _q_mul_v3(ori.x, ori.y, ori.z, ori.w, 0.0, 1.0, 0.0, &ux, &uy, &uz)

    cdef double mx = nMove.x, my = nMove.y, mz = nMove.z
    cdef double px = vPreferredR.x, py = vPreferredR.y, pz = vPreferredR.z

    # vRight1 = InDirectionOf(vPreferredR, cross(nPointerF, nMove))
    cdef double r1x = fy * mz - fz * my
    cdef double r1y = fz * mx - fx * mz
    cdef double r1z = fx * my - fy * mx
    if (r1x * px + r1y * py + r1z * pz) < 0.0:
        r1x = -r1x; r1y = -r1y; r1z = -r1z

    # vRight2 = InDirectionOf(vPreferredR, cross(nPointerU, nMove)) * abs(dot(nPointerF, nMove))
    cdef double r2x = uy * mz - uz * my
    cdef double r2y = uz * mx - ux * mz
    cdef double r2z = ux * my - uy * mx
    if (r2x * px + r2y * py + r2z * pz) < 0.0:
        r2x = -r2x; r2y = -r2y; r2z = -r2z
    cdef double d = fabs(fx * mx + fy * my + fz * mz)
    r2x *= d; r2y *= d; r2z *= d

    cdef double rx = r1x + r2x
    cdef double ry = r1y + r2y
    cdef double rz = r1z + r2z
    cdef double m = sqrt(rx * rx + ry * ry + rz * rz)
    if m > 1e-5:
        rx /= m; ry /= m; rz /= m
    else:
        rx = 0.0; ry = 0.0; rz = 0.0

    cdef double nx = my * rz - mz * ry
    cdef double ny = mz * rx - mx * rz
    cdef double nz = mx * ry - my * rx
    return (_vec3(rx, ry, rz), _vec3(nx, ny, nz))


cpdef void mirror_quad_face_cy(object arr, Py_ssize_t index) except *:
    if not PyList_Check(arr):
        arr[index + 6] = arr[index]
        arr[index + 7] = arr[index + 2]
        arr[index + 8] = arr[index + 1]
        arr[index + 9] = arr[index + 3]
        arr[index + 10] = arr[index + 5]
        arr[index + 11] = arr[index + 4]
        return
    cdef Py_ssize_t dst = index + 6
    _list_set(arr, dst, _list_get(arr, index))
    _list_set(arr, dst + 1, _list_get(arr, index + 2))
    _list_set(arr, dst + 2, _list_get(arr, index + 1))
    _list_set(arr, dst + 3, _list_get(arr, index + 3))
    _list_set(arr, dst + 4, _list_get(arr, index + 5))
    _list_set(arr, dst + 5, _list_get(arr, index + 4))
    if type(arr) is not list:
        _commit_min_written(arr, dst)


cpdef void mirror_tangents_cy(object arr, Py_ssize_t index) except *:
    mirror_quad_face_cy(arr, index)
    cdef Py_ssize_t dst = index + 6
    cdef Py_ssize_t i
    cdef Vec4 t
    if not PyList_Check(arr):
        for i in range(6):
            t = <Vec4>arr[dst + i]
            arr[dst + i] = _vec4(t.x, t.y, t.z, -t.w)
        return
    for i in range(6):
        t = <Vec4>PyList_GET_ITEM(arr, dst + i)
        _list_set(arr, dst + i, _vec4(t.x, t.y, t.z, -t.w))
    if type(arr) is not list:
        _commit_min_written(arr, dst)


cpdef void compute_tangent_space_for_quads_cy(
    object aVertices,
    object aUVs,
    object aNormals,
    object aTangents,
    Py_ssize_t stride,
    Py_ssize_t iVert0,
    Py_ssize_t iVert1,
    Py_ssize_t iStart,
) except *:
    if not (
        PyList_Check(aVertices)
        and PyList_Check(aUVs)
        and PyList_Check(aNormals)
        and PyList_Check(aTangents)
    ):
        raise TypeError("Expected lists in compute_tangent_space_for_quads_cy")
    cdef bint track_t = type(aTangents) is not list
    cdef Py_ssize_t min_t = PyList_GET_SIZE(aTangents)
    cdef Py_ssize_t iCur, iPrev
    cdef bint bHavePrev, bHaveNext
    cdef Vec3 n023, n145, v1, v2, v3
    cdef Vec2 w1, w2, w3
    cdef Vec4 prev_t, t_val, t2_val, t45_val
    cdef double x1, x2, y1, y2, z1, z2, s1, s2, t1, t2, r
    cdef double sx, sy, sz, tx, ty, tz, w
    cdef double d02, t02x, t02y, t02z, tmpx, tmpy, tmpz, m
    cdef double t02nx, t02ny, t02nz
    cdef double d1, t1x, t1y, t1z, t45nx, t45ny, t45nz

    iCur = iStart
    while iCur < iVert1:
        n023 = <Vec3>PyList_GET_ITEM(aNormals, iCur)
        n145 = <Vec3>PyList_GET_ITEM(aNormals, iCur + 1)
        iPrev = iCur - stride
        bHavePrev = iPrev >= iVert0
        bHaveNext = (iCur + stride) < iVert1

        v1 = <Vec3>PyList_GET_ITEM(aVertices, iCur)
        v2 = <Vec3>PyList_GET_ITEM(aVertices, iCur + 1)
        v3 = <Vec3>PyList_GET_ITEM(aVertices, iCur + 2)
        w1 = <Vec2>PyList_GET_ITEM(aUVs, iCur)
        w2 = <Vec2>PyList_GET_ITEM(aUVs, iCur + 1)
        w3 = <Vec2>PyList_GET_ITEM(aUVs, iCur + 2)

        x1 = v2.x - v1.x; x2 = v3.x - v1.x
        y1 = v2.y - v1.y; y2 = v3.y - v1.y
        z1 = v2.z - v1.z; z2 = v3.z - v1.z
        s1 = w2.x - w1.x; s2 = w3.x - w1.x
        t1 = w2.y - w1.y; t2 = w3.y - w1.y
        r = _ieee_inv(s1 * t2 - s2 * t1)
        sx = r * (t2 * x1 - t1 * x2)
        sy = r * (t2 * y1 - t1 * y2)
        sz = r * (t2 * z1 - t1 * z2)

        if bHavePrev:
            prev_t = <Vec4>PyList_GET_ITEM(aTangents, iPrev)
            w = prev_t.w
        else:
            tx = r * (s1 * x2 - s2 * x1)
            ty = r * (s1 * y2 - s2 * y1)
            tz = r * (s1 * z2 - s2 * z1)
            # cross(n023, vS_012) dot vT_012
            if (
                (n023.y * sz - n023.z * sy) * tx
                + (n023.z * sx - n023.x * sz) * ty
                + (n023.x * sy - n023.y * sx) * tz
            ) < 0.0:
                w = -1.0
            else:
                w = 1.0

        # Trailing edge: 0, 2, 3 (and previous quad's 1, 4, 5)
        d02 = sx * n023.x + sy * n023.y + sz * n023.z
        t02x = sx - d02 * n023.x
        t02y = sy - d02 * n023.y
        t02z = sz - d02 * n023.z
        tmpx = t02x + t02x
        tmpy = t02y + t02y
        tmpz = t02z + t02z
        m = sqrt(tmpx * tmpx + tmpy * tmpy + tmpz * tmpz)
        if m > 1e-5:
            tmpx /= m; tmpy /= m; tmpz /= m
        else:
            tmpx = 0.0; tmpy = 0.0; tmpz = 0.0
        t2_val = _vec4(tmpx, tmpy, tmpz, w)
        _list_set(aTangents, iCur + 2, t2_val)
        _list_set(aTangents, iCur + 3, t2_val)

        m = sqrt(t02x * t02x + t02y * t02y + t02z * t02z)
        if m > 1e-5:
            t02nx = t02x / m; t02ny = t02y / m; t02nz = t02z / m
        else:
            t02nx = 0.0; t02ny = 0.0; t02nz = 0.0
        t_val = _vec4(t02nx, t02ny, t02nz, w)
        _list_set(aTangents, iCur, t_val)
        if iCur < min_t:
            min_t = iCur

        if bHavePrev:
            _list_set(aTangents, iPrev + 1, t_val)
            _list_set(aTangents, iPrev + 4, t_val)
            _list_set(aTangents, iPrev + 5, t2_val)
            if iPrev + 1 < min_t:
                min_t = iPrev + 1

        # Leading edge: 1, 4, 5
        if not bHaveNext:
            d1 = sx * n145.x + sy * n145.y + sz * n145.z
            t1x = sx - d1 * n145.x
            t1y = sy - d1 * n145.y
            t1z = sz - d1 * n145.z
            tmpx = t1x + t1x
            tmpy = t1y + t1y
            tmpz = t1z + t1z
            m = sqrt(tmpx * tmpx + tmpy * tmpy + tmpz * tmpz)
            if m > 1e-5:
                tmpx /= m; tmpy /= m; tmpz /= m
            else:
                tmpx = 0.0; tmpy = 0.0; tmpz = 0.0
            t_val = _vec4(tmpx, tmpy, tmpz, w)
            _list_set(aTangents, iCur + 1, t_val)
            _list_set(aTangents, iCur + 4, t_val)

            m = sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
            if m > 1e-5:
                t45nx = t1x / m; t45ny = t1y / m; t45nz = t1z / m
            else:
                t45nx = 0.0; t45ny = 0.0; t45nz = 0.0
            t45_val = _vec4(t45nx, t45ny, t45nz, w)
            _list_set(aTangents, iCur + 5, t45_val)

        iCur += stride

    if track_t and min_t < PyList_GET_SIZE(aTangents):
        _commit_min_written(aTangents, min_t)


cdef inline void _qs_position_quad(
    object aVerts, Py_ssize_t iv,
    Vec3 vCenter, Vec3 vForward, Vec3 vRight,
) except *:
    cdef double cx = vCenter.x, cy = vCenter.y, cz = vCenter.z
    cdef double fx = vForward.x, fy = vForward.y, fz = vForward.z
    cdef double rx = vRight.x, ry = vRight.y, rz = vRight.z
    cdef Vec3 p0 = _vec3((cx - fx) - rx, (cy - fy) - ry, (cz - fz) - rz)
    cdef Vec3 p1 = _vec3((cx + fx) - rx, (cy + fy) - ry, (cz + fz) - rz)
    cdef Vec3 p2 = _vec3((cx - fx) + rx, (cy - fy) + ry, (cz - fz) + rz)
    cdef Vec3 p5 = _vec3((cx + fx) + rx, (cy + fy) + ry, (cz + fz) + rz)
    _list_set(aVerts, iv, p0)
    _list_set(aVerts, iv + 1, p1)
    _list_set(aVerts, iv + 2, p2)
    _list_set(aVerts, iv + 3, p2)
    _list_set(aVerts, iv + 4, p1)
    _list_set(aVerts, iv + 5, p5)


cdef inline void _qs_backside(object aVerts, object aNorms, Py_ssize_t f) except *:
    cdef Py_ssize_t b = f + 6
    _list_set(aVerts, b, _list_get(aVerts, f))
    _list_set(aVerts, b + 1, _list_get(aVerts, f + 2))
    _list_set(aVerts, b + 2, _list_get(aVerts, f + 1))
    _list_set(aVerts, b + 3, _list_get(aVerts, f + 3))
    _list_set(aVerts, b + 4, _list_get(aVerts, f + 5))
    _list_set(aVerts, b + 5, _list_get(aVerts, f + 4))
    cdef Vec3 n0 = <Vec3>PyList_GET_ITEM(aNorms, f)
    cdef Vec3 n1 = <Vec3>PyList_GET_ITEM(aNorms, f + 1)
    cdef Vec3 n2 = <Vec3>PyList_GET_ITEM(aNorms, f + 2)
    cdef Vec3 n3 = <Vec3>PyList_GET_ITEM(aNorms, f + 3)
    cdef Vec3 n4 = <Vec3>PyList_GET_ITEM(aNorms, f + 4)
    cdef Vec3 n5 = <Vec3>PyList_GET_ITEM(aNorms, f + 5)
    _list_set(aNorms, b, _vec3(-n0.x, -n0.y, -n0.z))
    _list_set(aNorms, b + 1, _vec3(-n2.x, -n2.y, -n2.z))
    _list_set(aNorms, b + 2, _vec3(-n1.x, -n1.y, -n1.z))
    _list_set(aNorms, b + 3, _vec3(-n3.x, -n3.y, -n3.z))
    _list_set(aNorms, b + 4, _vec3(-n5.x, -n5.y, -n5.z))
    _list_set(aNorms, b + 5, _vec3(-n4.x, -n4.y, -n4.z))


cdef inline void _qs_fuse_quads(
    object aVerts, object aNorms,
    Py_ssize_t bi, Py_ssize_t fi,
    bint alterBackQuad,
) except *:
    cdef Vec3 b1, f0, b5, f2, vTopPos, vBottomPos, nb1, nf0, vNormalAvg, s
    cdef double m
    if alterBackQuad:
        b1 = <Vec3>PyList_GET_ITEM(aVerts, bi + 1)
        f0 = <Vec3>PyList_GET_ITEM(aVerts, fi)
        vTopPos = _vec3((b1.x + f0.x) * 0.5, (b1.y + f0.y) * 0.5, (b1.z + f0.z) * 0.5)
        b5 = <Vec3>PyList_GET_ITEM(aVerts, bi + 5)
        f2 = <Vec3>PyList_GET_ITEM(aVerts, fi + 2)
        vBottomPos = _vec3((b5.x + f2.x) * 0.5, (b5.y + f2.y) * 0.5, (b5.z + f2.z) * 0.5)
    else:
        vTopPos = <Vec3>PyList_GET_ITEM(aVerts, bi + 1)
        vBottomPos = <Vec3>PyList_GET_ITEM(aVerts, bi + 5)
    _list_set(aVerts, bi + 1, vTopPos)
    _list_set(aVerts, bi + 4, vTopPos)
    _list_set(aVerts, bi + 5, vBottomPos)
    _list_set(aVerts, fi, vTopPos)
    _list_set(aVerts, fi + 2, vBottomPos)
    _list_set(aVerts, fi + 3, vBottomPos)

    if alterBackQuad:
        nb1 = <Vec3>PyList_GET_ITEM(aNorms, bi + 1)
        nf0 = <Vec3>PyList_GET_ITEM(aNorms, fi)
        s = _v3_slerp(nb1, nf0, 0.5)
        m = sqrt(s.x * s.x + s.y * s.y + s.z * s.z)
        if m > 1e-5:
            vNormalAvg = _vec3(s.x / m, s.y / m, s.z / m)
        else:
            vNormalAvg = _V3_ZERO
    else:
        vNormalAvg = <Vec3>PyList_GET_ITEM(aNorms, bi + 1)
    _list_set(aNorms, bi + 1, vNormalAvg)
    _list_set(aNorms, bi + 4, vNormalAvg)
    _list_set(aNorms, bi + 5, vNormalAvg)
    _list_set(aNorms, fi, vNormalAvg)
    _list_set(aNorms, fi + 2, vNormalAvg)
    _list_set(aNorms, fi + 3, vNormalAvg)


cdef inline double _qs_solid_length(object aVerts, Py_ssize_t iSolid, Py_ssize_t quadsPerSolid) noexcept:
    cdef Py_ssize_t iVert = iSolid * quadsPerSolid * 6
    cdef Vec3 v0 = <Vec3>PyList_GET_ITEM(aVerts, iVert)
    cdef Vec3 v1 = <Vec3>PyList_GET_ITEM(aVerts, iVert + 1)
    cdef Vec3 v3 = <Vec3>PyList_GET_ITEM(aVerts, iVert + 3)
    cdef Vec3 v5 = <Vec3>PyList_GET_ITEM(aVerts, iVert + 5)
    cdef double la = _v3_dist(v0, v1)
    cdef double lb = _v3_dist(v3, v5)
    return la + (lb - la) * 0.5


cpdef tuple quad_strip_append_leading_quad_cy(
    object aVerts,
    object aNorms,
    object aColors,
    Py_ssize_t leading_quad_idx,
    Py_ssize_t initial_quad_idx,
    Py_ssize_t last_seg_len_solids,
    Py_ssize_t stride,
    bint enable_backfaces,
    bint generate_new,
    Color32 cColor,
    Color32 backColor,
    bint has_hue_shift,
    Vec3 vCenter,
    Vec3 vForward,
    Vec3 vNormal,
    Vec3 vRight,
    Vec3 last_quad_center,
    Vec3 last_quad_forward,
    Vec3 last_quad_right,
):
    cdef bint track_v = type(aVerts) is not list
    cdef bint track_n = type(aNorms) is not list
    cdef Py_ssize_t min_v = PyList_GET_SIZE(aVerts)
    cdef Py_ssize_t min_n = PyList_GET_SIZE(aNorms)

    cdef Py_ssize_t iVertIndex = leading_quad_idx * 6
    cdef Py_ssize_t i
    cdef Py_ssize_t earliest = leading_quad_idx
    _qs_position_quad(aVerts, iVertIndex, vCenter, vForward, vRight)
    if iVertIndex < min_v:
        min_v = iVertIndex
    for i in range(6):
        _list_set(aNorms, iVertIndex + i, vNormal)
    if iVertIndex < min_n:
        min_n = iVertIndex

    cdef Color32 cLastColor = <Color32>PyList_GET_ITEM(aColors, iVertIndex - stride + 4) if (iVertIndex - stride >= 0) else cColor
    _list_set(aColors, iVertIndex, cLastColor)
    _list_set(aColors, iVertIndex + 1, cColor)
    _list_set(aColors, iVertIndex + 2, cLastColor)
    _list_set(aColors, iVertIndex + 3, cLastColor)
    _list_set(aColors, iVertIndex + 4, cColor)
    _list_set(aColors, iVertIndex + 5, cColor)
    leading_quad_idx += 1

    cdef Py_ssize_t iCurrVertIndex, iPrevVertIndex
    cdef Vec3 neg_n
    cdef Color32 bc, lbc
    if enable_backfaces:
        iCurrVertIndex = leading_quad_idx * 6
        iPrevVertIndex = (leading_quad_idx - 1) * 6
        _list_set(aVerts, iCurrVertIndex, _list_get(aVerts, iPrevVertIndex))
        _list_set(aVerts, iCurrVertIndex + 1, _list_get(aVerts, iPrevVertIndex + 2))
        _list_set(aVerts, iCurrVertIndex + 2, _list_get(aVerts, iPrevVertIndex + 1))
        _list_set(aVerts, iCurrVertIndex + 3, _list_get(aVerts, iPrevVertIndex + 3))
        _list_set(aVerts, iCurrVertIndex + 4, _list_get(aVerts, iPrevVertIndex + 5))
        _list_set(aVerts, iCurrVertIndex + 5, _list_get(aVerts, iPrevVertIndex + 4))
        neg_n = _vec3(-vNormal.x, -vNormal.y, -vNormal.z)
        for i in range(6):
            _list_set(aNorms, iCurrVertIndex + i, neg_n)

        if not has_hue_shift:
            bc = cColor
            lbc = cLastColor
        else:
            bc = backColor
            lbc = <Color32>PyList_GET_ITEM(aColors, iCurrVertIndex - stride + 4) if (iCurrVertIndex - stride >= 0) else bc
        _list_set(aColors, iCurrVertIndex, lbc)
        _list_set(aColors, iCurrVertIndex + 1, lbc)
        _list_set(aColors, iCurrVertIndex + 2, bc)
        _list_set(aColors, iCurrVertIndex + 3, lbc)
        _list_set(aColors, iCurrVertIndex + 4, bc)
        _list_set(aColors, iCurrVertIndex + 5, bc)
        leading_quad_idx += 1

    cdef Py_ssize_t iStripLength = leading_quad_idx
    cdef Py_ssize_t iSegmentLength = leading_quad_idx - initial_quad_idx
    cdef Py_ssize_t iIndexingOffset = 1
    cdef Py_ssize_t iBackQuadIndex, iBackQuadVert, iMidQuadIndex, iMidQuadVert, iFrontQuadIndex, iFrontQuadVert
    cdef Py_ssize_t need_uv_quad = -1
    cdef Vec3 va, vb

    if enable_backfaces:
        iStripLength //= 2
        iSegmentLength //= 2
        iIndexingOffset = 2

    if iStripLength > 1:
        iBackQuadIndex = leading_quad_idx - (3 * iIndexingOffset)
        iBackQuadVert = iBackQuadIndex * 6
        iMidQuadIndex = leading_quad_idx - (2 * iIndexingOffset)
        iMidQuadVert = iMidQuadIndex * 6
        iFrontQuadIndex = leading_quad_idx - iIndexingOffset
        iFrontQuadVert = iFrontQuadIndex * 6

        if iSegmentLength == 1:
            _qs_position_quad(aVerts, iMidQuadVert, last_quad_center, last_quad_forward, last_quad_right)
            if iMidQuadVert < min_v:
                min_v = iMidQuadVert
            if iMidQuadIndex < earliest:
                earliest = iMidQuadIndex
            if iStripLength > 2 and last_seg_len_solids > 1:
                _qs_fuse_quads(aVerts, aNorms, iBackQuadVert, iMidQuadVert, generate_new)
                if iBackQuadVert < min_v:
                    min_v = iBackQuadVert
                if iBackQuadVert < min_n:
                    min_n = iBackQuadVert
                if enable_backfaces:
                    _qs_backside(aVerts, aNorms, iBackQuadVert)
            elif generate_new and last_seg_len_solids == 1:
                _qs_position_quad(aVerts, iMidQuadVert, last_quad_center, _V3_ZERO, _V3_ZERO)
            if enable_backfaces:
                _qs_backside(aVerts, aNorms, iMidQuadVert)
        elif iSegmentLength == 2:
            _qs_fuse_quads(aVerts, aNorms, iMidQuadVert, iFrontQuadVert, generate_new)
            if iMidQuadVert < min_v:
                min_v = iMidQuadVert
            if iMidQuadVert < min_n:
                min_n = iMidQuadVert
            if enable_backfaces:
                _qs_backside(aVerts, aNorms, iMidQuadVert)
                _qs_backside(aVerts, aNorms, iFrontQuadVert)
        else:
            for i in range(6):
                va = <Vec3>PyList_GET_ITEM(aVerts, iBackQuadVert + i)
                vb = <Vec3>PyList_GET_ITEM(aVerts, iFrontQuadVert + i)
                _list_set(aVerts, iMidQuadVert + i, _vec3((va.x + vb.x) * 0.5, (va.y + vb.y) * 0.5, (va.z + vb.z) * 0.5))
            _qs_fuse_quads(aVerts, aNorms, iBackQuadVert, iMidQuadVert, generate_new)
            _qs_fuse_quads(aVerts, aNorms, iMidQuadVert, iFrontQuadVert, generate_new)
            if iBackQuadVert < min_v:
                min_v = iBackQuadVert
            if iBackQuadVert < min_n:
                min_n = iBackQuadVert
            if enable_backfaces:
                _qs_backside(aVerts, aNorms, iBackQuadVert)
                _qs_backside(aVerts, aNorms, iMidQuadVert)
                _qs_backside(aVerts, aNorms, iFrontQuadVert)
            need_uv_quad = iMidQuadIndex

    if track_v and min_v < PyList_GET_SIZE(aVerts):
        _commit_min_written(aVerts, min_v)
    if track_n and min_n < PyList_GET_SIZE(aNorms):
        _commit_min_written(aNorms, min_n)

    return (leading_quad_idx, earliest, need_uv_quad)


cpdef void quad_strip_distance_uv_segment_cy(
    object aVerts,
    object aUVs,
    object aColors,
    StatelessRng rng,
    Py_ssize_t iQuad0,
    Py_ssize_t iQuad1,
    double size,
    double fadeDistance,
    double tileRate,
    int numV,
    bint enable_backfaces,
) except *:
    cdef Py_ssize_t quadsPerSolid = 2 if enable_backfaces else 1
    cdef Py_ssize_t stride = 6 * quadsPerSolid
    cdef Py_ssize_t iSolid0 = iQuad0 // quadsPerSolid
    cdef Py_ssize_t iSolid1 = iQuad1 // quadsPerSolid
    cdef Py_ssize_t start_solid = iSolid1 - 3
    if start_solid < iSolid0:
        start_solid = iSolid0

    cdef Py_ssize_t iSolid, iVert, idx
    cdef double random01, prevU, prevV0, prevV1, length, nextU, totalDist, frac
    cdef int iAtlas, leadingA, trailingA
    cdef Vec2 uv_p0, uv_p1, uv_p2, uv_p3, uv_ref
    cdef Color32 c, last_col
    cdef int lr, lg, lb
    cdef bint has_last

    for iSolid in range(start_solid, iSolid1):
        iVert = iSolid * stride
        if iSolid == iSolid0:
            random01 = rng.in01(iSolid0 * stride)
            prevU = random01
            iAtlas = (<int>(random01 * 3331.0)) % numV
            prevV0 = iAtlas / <double>numV
            prevV1 = (iAtlas + 1) / <double>numV
        else:
            uv_ref = <Vec2>PyList_GET_ITEM(aUVs, iVert - stride + 4)
            prevU = uv_ref.x
            prevV0 = uv_ref.y
            prevV1 = (<Vec2>PyList_GET_ITEM(aUVs, iVert - stride + 5)).y
        length = _qs_solid_length(aVerts, iSolid, quadsPerSolid)
        nextU = prevU + tileRate * (length / size)
        uv_p0 = _vec2(prevU, prevV0)
        uv_p1 = _vec2(prevU, prevV1)
        uv_p2 = _vec2(nextU, prevV0)
        uv_p3 = _vec2(nextU, prevV1)
        _list_set(aUVs, iVert, uv_p0)
        _list_set(aUVs, iVert + 2, uv_p1)
        _list_set(aUVs, iVert + 3, uv_p1)
        _list_set(aUVs, iVert + 1, uv_p2)
        _list_set(aUVs, iVert + 4, uv_p2)
        _list_set(aUVs, iVert + 5, uv_p3)
        if enable_backfaces:
            mirror_quad_face_cy(aUVs, iVert)

    totalDist = 0.0
    iSolid = iSolid1 - 1
    while iSolid >= iSolid0:
        frac = totalDist / fadeDistance
        if frac > 1.0:
            frac = 1.0
        leadingA = _clamp_byte_d(255.0 * frac)
        totalDist += _qs_solid_length(aVerts, iSolid, quadsPerSolid)
        frac = totalDist / fadeDistance
        if frac > 1.0:
            frac = 1.0
        trailingA = _clamp_byte_d(255.0 * frac)
        if iSolid == iSolid0:
            trailingA = 0

        iVert = iSolid * stride
        has_last = 0
        lr = lg = lb = -1
        last_col = None
        for idx in (iVert, iVert + 2, iVert + 3):
            c = <Color32>PyList_GET_ITEM(aColors, idx)
            if c.a != trailingA:
                if not has_last or c.r != lr or c.g != lg or c.b != lb:
                    lr = c.r; lg = c.g; lb = c.b; has_last = 1
                    last_col = _make_color32(c.r, c.g, c.b, trailingA)
                _list_set(aColors, idx, last_col)
        has_last = 0
        lr = lg = lb = -1
        last_col = None
        for idx in (iVert + 1, iVert + 4, iVert + 5):
            c = <Color32>PyList_GET_ITEM(aColors, idx)
            if c.a != leadingA:
                if not has_last or c.r != lr or c.g != lg or c.b != lb:
                    lr = c.r; lg = c.g; lb = c.b; has_last = 1
                    last_col = _make_color32(c.r, c.g, c.b, leadingA)
                _list_set(aColors, idx, last_col)
        if enable_backfaces:
            mirror_quad_face_cy(aColors, iVert)

        if iSolid != iSolid0:
            if (<Color32>PyList_GET_ITEM(aColors, iVert - 6 + 5)).a == trailingA:
                break
        iSolid -= 1


cpdef void quad_strip_stretch_uv_flush_cy(
    object aVerts,
    object aUVs,
    object aUVWs,
    object aNormals,
    object aTangents,
    object quad_lengths,
    StatelessRng rng,
    Py_ssize_t iSegmentBack,
    Py_ssize_t iSegmentFront,
    int numV,
    bint enable_backfaces,
    bint store_width_z,
) except *:
    cdef Py_ssize_t quadsPerSolid = 2 if enable_backfaces else 1
    cdef Py_ssize_t numSolids = (iSegmentFront - iSegmentBack) // quadsPerSolid
    cdef double random01 = rng.in01(iSegmentBack * 6)
    cdef int iAtlas = <int>(random01 * numV)
    cdef double fYStart = iAtlas / <double>numV
    cdef double fYEnd = (iAtlas + 1) / <double>numV

    cdef Py_ssize_t iSolid, iQuadIndex, iVertIndex, i
    cdef double fSegmentLength = 0.0
    cdef double fRunningLength = 0.0
    cdef double thisLen, fXStart, fXEnd, width
    cdef Vec2 uv00, uv10, uv01, uv11, uv
    cdef Vec3 va, vb, uvw

    for iSolid in range(numSolids):
        fSegmentLength += <double>(<object>PyList_GET_ITEM(quad_lengths, iSegmentBack + iSolid * quadsPerSolid))
    if fSegmentLength == 0.0:
        fSegmentLength = 1.0

    for iSolid in range(numSolids):
        iQuadIndex = iSegmentBack + iSolid * quadsPerSolid
        iVertIndex = iQuadIndex * 6
        thisLen = <double>(<object>PyList_GET_ITEM(quad_lengths, iQuadIndex))
        fXStart = fRunningLength / fSegmentLength
        fXEnd = (fRunningLength + thisLen) / fSegmentLength
        fRunningLength += thisLen
        uv00 = _vec2(fXStart, fYStart)
        uv10 = _vec2(fXEnd, fYStart)
        uv01 = _vec2(fXStart, fYEnd)
        uv11 = _vec2(fXEnd, fYEnd)
        _list_set(aUVs, iVertIndex, uv00)
        _list_set(aUVs, iVertIndex + 1, uv10)
        _list_set(aUVs, iVertIndex + 2, uv01)
        _list_set(aUVs, iVertIndex + 3, uv01)
        _list_set(aUVs, iVertIndex + 4, uv10)
        _list_set(aUVs, iVertIndex + 5, uv11)
        if store_width_z:
            for i in range(6):
                uv = <Vec2>PyList_GET_ITEM(aUVs, iVertIndex + i)
                _list_set(aUVWs, iVertIndex + i, _vec3(uv.x, uv.y, 0.0))

    compute_tangent_space_for_quads_cy(
        aVerts, aUVs, aNormals, aTangents,
        quadsPerSolid * 6, iSegmentBack * 6, iSegmentFront * 6, iSegmentBack * 6,
    )

    if store_width_z:
        for iSolid in range(numSolids):
            iQuadIndex = iSegmentBack + iSolid * quadsPerSolid
            iVertIndex = iQuadIndex * 6
            va = <Vec3>PyList_GET_ITEM(aVerts, iVertIndex)
            vb = <Vec3>PyList_GET_ITEM(aVerts, iVertIndex + 2)
            width = _v3_dist(va, vb)
            for i in range(6):
                uvw = <Vec3>PyList_GET_ITEM(aUVWs, iVertIndex + i)
                _list_set(aUVWs, iVertIndex + i, _vec3(uvw.x, uvw.y, width))

    if enable_backfaces:
        for iSolid in range(numSolids):
            iQuadIndex = iSegmentBack + iSolid * quadsPerSolid
            iVertIndex = iQuadIndex * 6
            if store_width_z:
                mirror_quad_face_cy(aUVWs, iVertIndex)
            else:
                mirror_quad_face_cy(aUVs, iVertIndex)
            mirror_tangents_cy(aTangents, iVertIndex)


cpdef void quad_strip_unitized_uv_cy(
    object aVerts,
    object aUVs,
    object aNormals,
    object aTangents,
    Py_ssize_t iQuad0,
    Py_ssize_t iQuad1,
    Py_ssize_t iStart,
    bint enable_backfaces,
) except *:
    cdef Py_ssize_t quadsPerSolid = 2 if enable_backfaces else 1
    cdef Py_ssize_t iQuad, iIndex, mStart
    iQuad = iStart
    while iQuad < iQuad1:
        iIndex = iQuad * 6
        _list_set(aUVs, iIndex, _UV_01)
        _list_set(aUVs, iIndex + 1, _UV_11)
        _list_set(aUVs, iIndex + 2, _UV_00)
        _list_set(aUVs, iIndex + 3, _UV_00)
        _list_set(aUVs, iIndex + 4, _UV_11)
        _list_set(aUVs, iIndex + 5, _UV_10)
        iQuad += quadsPerSolid

    compute_tangent_space_for_quads_cy(
        aVerts, aUVs, aNormals, aTangents,
        quadsPerSolid * 6, iQuad0 * 6, iQuad1 * 6, iStart * 6,
    )

    if enable_backfaces:
        mStart = iStart - quadsPerSolid
        if mStart < iQuad0:
            mStart = iQuad0
        iQuad = mStart
        while iQuad < iQuad1:
            iIndex = iQuad * 6
            mirror_quad_face_cy(aUVs, iIndex)
            mirror_tangents_cy(aTangents, iIndex)
            iQuad += quadsPerSolid


# ======================================================================
# Kernel D: TubeBrush C kernels
# ======================================================================
cdef inline void _tube_write_vert(
    object verts, object norms, object cols, object tans,
    object uv_v2, object uv_v3, object txc1,
    int use_norms, int use_cols, int use_tans, int use_v3_uv0, int info1_size,
    Py_ssize_t idx,
    Vec3 v, Vec3 n, Color32 c, Vec3 tan, Vec2 uv, double radius,
) except *:
    cdef Py_ssize_t cur_len = PyList_GET_SIZE(verts)
    if idx >= cur_len:
        while PyList_GET_SIZE(verts) < idx:
            verts.append(_V3_ZERO)
            if use_norms:
                norms.append(_V3_ZERO)
            if use_cols:
                cols.append(_C32_CLEAR)
            if use_tans:
                tans.append(_V4_ZERO)
            if use_v3_uv0:
                uv_v3.append(_V3_ZERO)
            else:
                uv_v2.append(_V2_ZERO)
            if info1_size == 2:
                txc1.v2.append(_V2_ZERO)
            elif info1_size == 3:
                txc1.v3.append(_V3_ZERO)
            elif info1_size == 4:
                txc1.v4.append(_V4_ZERO)
        verts.append(v)
        if use_norms:
            norms.append(n)
        if use_cols:
            cols.append(c)
        if use_v3_uv0:
            uv_v3.append(_vec3(uv.x, uv.y, radius))
        else:
            uv_v2.append(uv)
        if use_tans:
            tans.append(_vec4(tan.x, tan.y, tan.z, 1.0))
        if info1_size == 2:
            txc1.v2.append(_V2_ZERO)
        elif info1_size == 3:
            txc1.v3.append(_V3_ZERO)
        elif info1_size == 4:
            txc1.v4.append(_V4_ZERO)
    else:
        _list_set(verts, idx, v)
        if use_norms:
            _list_set(norms, idx, n)
        if use_cols:
            _list_set(cols, idx, c)
        if use_v3_uv0:
            _list_set(uv_v3, idx, _vec3(uv.x, uv.y, radius))
        else:
            _list_set(uv_v2, idx, uv)
        if use_tans:
            _list_set(tans, idx, _vec4(tan.x, tan.y, tan.z, 1.0))


cdef inline void _tube_write_disp(object displacements, int shape_mod, Py_ssize_t idx, Vec3 v) except *:
    if shape_mod == 0 or displacements is None:
        return
    if idx >= PyList_GET_SIZE(displacements):
        displacements.append(v)
    else:
        _list_set(displacements, idx, v)


cpdef void tube_make_cap_verts_cy(
    object k, object geom, object displacements, int shape_mod,
    int numPoints,
    Vec3 tip, Vec3 circleCenter, double radius,
    double u0, double v0, double v1, double uRate,
    Vec3 up, Vec3 rt, Vec3 fwd,
    Color32 color, bint hard_edges,
) except *:
    cdef double dx = (circleCenter.x + up.x * radius) - tip.x
    cdef double dy = (circleCenter.y + up.y * radius) - tip.y
    cdef double dz = (circleCenter.z + up.z * radius) - tip.z
    cdef double u = u0 + uRate * sqrt(dx * dx + dy * dy + dz * dz)
    cdef double sgn = sign(
        (tip.x - circleCenter.x) * fwd.x
        + (tip.y - circleCenter.y) * fwd.y
        + (tip.z - circleCenter.z) * fwd.z
    )
    cdef Vec3 fwdNormal = _vec3(fwd.x * sgn, fwd.y * sgn, fwd.z * sgn)

    cdef object layout = geom.m_Layout
    cdef int use_norms = 1 if layout.bUseNormals else 0
    cdef int use_cols = 1 if layout.bUseColors else 0
    cdef int use_tans = 1 if layout.bUseTangents else 0
    cdef int use_v3_uv0 = 1 if layout.texcoord0.size == 3 else 0
    cdef int info1_size = layout.texcoord1.size
    cdef object verts = geom.m_Vertices
    cdef object norms = geom.m_Normals
    cdef object cols = geom.m_Colors
    cdef object tans = geom.m_Tangents
    cdef object uv_v2 = geom.m_Texcoord0.v2
    cdef object uv_v3 = geom.m_Texcoord0.v3
    cdef object txc1 = geom.m_Texcoord1

    cdef Py_ssize_t base_i = k.iVert
    cdef Py_ssize_t n_vert = k.nVert
    cdef int i
    cdef double t, theta, cth, sth, tx, ty, tz, m
    cdef Vec3 tan, normal
    cdef Vec2 uv

    for i in range(numPoints):
        t = (i + 0.5) / numPoints
        theta = _TWOPI * t
        cth = -cos(theta)
        sth = -sin(theta)
        tx = up.x * cth + rt.x * sth
        ty = up.y * cth + rt.y * sth
        tz = up.z * cth + rt.z * sth
        tan = _vec3(tx, ty, tz)
        uv = _vec2(u, v0 + (v1 - v0) * clamp01(t))
        if hard_edges:
            m = sqrt(tx * tx + ty * ty + tz * tz)
            normal = _vec3(tx / m, ty / m, tz / m) if m > 1e-5 else _V3_ZERO
        else:
            m = sqrt(fwdNormal.x * fwdNormal.x + fwdNormal.y * fwdNormal.y + fwdNormal.z * fwdNormal.z)
            normal = _vec3(fwdNormal.x / m, fwdNormal.y / m, fwdNormal.z / m) if m > 1e-5 else _V3_ZERO
        _tube_write_vert(
            verts, norms, cols, tans, uv_v2, uv_v3, txc1,
            use_norms, use_cols, use_tans, use_v3_uv0, info1_size,
            base_i + n_vert, tip, normal, color, tan, uv, 0.0,
        )
        n_vert += 1
        _tube_write_disp(displacements, shape_mod, base_i + n_vert - 1, fwdNormal)
    k.nVert = n_vert


cpdef void tube_make_closed_circle_soft_cy(
    object k, object geom, object displacements, int shape_mod,
    Vec3 center, double radius, int numPoints,
    Vec3 up, Vec3 rt, Vec3 fwd,
    double u, double v0, double v1, Color32 color,
) except *:
    cdef object layout = geom.m_Layout
    cdef int use_norms = 1 if layout.bUseNormals else 0
    cdef int use_cols = 1 if layout.bUseColors else 0
    cdef int use_tans = 1 if layout.bUseTangents else 0
    cdef int use_v3_uv0 = 1 if layout.texcoord0.size == 3 else 0
    cdef int info1_size = layout.texcoord1.size
    cdef object verts = geom.m_Vertices
    cdef object norms = geom.m_Normals
    cdef object cols = geom.m_Colors
    cdef object tans = geom.m_Tangents
    cdef object uv_v2 = geom.m_Texcoord0.v2
    cdef object uv_v3 = geom.m_Texcoord0.v3
    cdef object txc1 = geom.m_Texcoord1

    cdef Py_ssize_t base_i = k.iVert
    cdef Py_ssize_t n_vert = k.nVert
    cdef int numVerts = numPoints + 1
    cdef int i
    cdef double t, theta, cth, sth, ox, oy, oz, m
    cdef Vec3 off, pos, off_n
    cdef Vec2 uv

    for i in range(numVerts):
        t = <double>i / <double>(numVerts - 1)
        theta = 0.0 if t == 1.0 else _TWOPI * t
        uv = _vec2(u, v0 + (v1 - v0) * clamp01(t))
        cth = -cos(theta)
        sth = -sin(theta)
        ox = up.x * cth + rt.x * sth
        oy = up.y * cth + rt.y * sth
        oz = up.z * cth + rt.z * sth
        off = _vec3(ox, oy, oz)
        pos = _vec3(center.x + radius * ox, center.y + radius * oy, center.z + radius * oz)
        _tube_write_vert(
            verts, norms, cols, tans, uv_v2, uv_v3, txc1,
            use_norms, use_cols, use_tans, use_v3_uv0, info1_size,
            base_i + n_vert, pos, off, color, fwd, uv, radius,
        )
        n_vert += 1
        if shape_mod != 0 and displacements is not None:
            m = sqrt(ox * ox + oy * oy + oz * oz)
            off_n = _vec3(ox / m, oy / m, oz / m) if m > 1e-5 else _V3_ZERO
            _tube_write_disp(displacements, shape_mod, base_i + n_vert - 1, off_n)
    k.nVert = n_vert


cpdef void tube_make_closed_circle_hard_cy(
    object k, object geom, object displacements, int shape_mod,
    Vec3 center, double radius, int numPoints,
    Vec3 up, Vec3 rt, Vec3 fwd,
    double u, double v0, double v1, Color32 color,
) except *:
    cdef object layout = geom.m_Layout
    cdef int use_norms = 1 if layout.bUseNormals else 0
    cdef int use_cols = 1 if layout.bUseColors else 0
    cdef int use_tans = 1 if layout.bUseTangents else 0
    cdef int use_v3_uv0 = 1 if layout.texcoord0.size == 3 else 0
    cdef int info1_size = layout.texcoord1.size
    cdef object verts = geom.m_Vertices
    cdef object norms = geom.m_Normals
    cdef object cols = geom.m_Colors
    cdef object tans = geom.m_Tangents
    cdef object uv_v2 = geom.m_Texcoord0.v2
    cdef object uv_v3 = geom.m_Texcoord0.v3
    cdef object txc1 = geom.m_Texcoord1

    cdef Py_ssize_t base_i = k.iVert
    cdef Py_ssize_t n_vert = k.nVert
    cdef double dTheta = _TWOPI / numPoints * 0.5
    cdef double inv_n = 1.0 / numPoints
    cdef int i, prevFace
    cdef double t, theta, cth, sth, ox, oy, oz, c1, s1, c2, s2, vv
    cdef Vec3 off1, pos, nCur, nPrev

    for i in range(numPoints):
        t = <double>i / <double>numPoints
        theta = 0.0 if t == 0.0 else _TWOPI * t
        cth = -cos(theta)
        sth = -sin(theta)
        ox = up.x * cth + rt.x * sth
        oy = up.y * cth + rt.y * sth
        oz = up.z * cth + rt.z * sth
        off1 = _vec3(ox, oy, oz)
        pos = _vec3(center.x + radius * ox, center.y + radius * oy, center.z + radius * oz)

        c1 = -cos(theta + dTheta); s1 = -sin(theta + dTheta)
        nCur = _vec3(up.x * c1 + rt.x * s1, up.y * c1 + rt.y * s1, up.z * c1 + rt.z * s1)
        c2 = -cos(theta - dTheta); s2 = -sin(theta - dTheta)
        nPrev = _vec3(up.x * c2 + rt.x * s2, up.y * c2 + rt.y * s2, up.z * c2 + rt.z * s2)

        prevFace = (i + (numPoints - 1)) % numPoints
        vv = v0 + (v1 - v0) * clamp01(<double>prevFace / <double>numPoints + inv_n)
        _tube_write_vert(
            verts, norms, cols, tans, uv_v2, uv_v3, txc1,
            use_norms, use_cols, use_tans, use_v3_uv0, info1_size,
            base_i + n_vert, pos, nPrev, color, off1, _vec2(u, vv), radius,
        )
        n_vert += 1
        _tube_write_disp(displacements, shape_mod, base_i + n_vert - 1, off1)

        vv = v0 + (v1 - v0) * clamp01(<double>i / <double>numPoints)
        _tube_write_vert(
            verts, norms, cols, tans, uv_v2, uv_v3, txc1,
            use_norms, use_cols, use_tans, use_v3_uv0, info1_size,
            base_i + n_vert, pos, nCur, color, off1, _vec2(u, vv), radius,
        )
        n_vert += 1
        _tube_write_disp(displacements, shape_mod, base_i + n_vert - 1, off1)
    k.nVert = n_vert


cpdef Py_ssize_t tube_stretch_uvs_segment_cy(
    object knots,
    object geom,
    Py_ssize_t initialSegmentKnot,
    bint store_radius_z,
) except -1:
    cdef Py_ssize_t n_knots = PyList_GET_SIZE(knots)
    cdef Py_ssize_t totalNumKnots = 0
    cdef Py_ssize_t endSegmentKnot = initialSegmentKnot
    cdef object cur
    while endSegmentKnot < n_knots:
        cur = <object>PyList_GET_ITEM(knots, endSegmentKnot)
        if cur.nVert <= 0:
            break
        totalNumKnots += 1
        endSegmentKnot += 1

    cdef object uvs = geom.m_Texcoord0.v3 if store_radius_z else geom.m_Texcoord0.v2
    cdef Py_ssize_t iKnot, numVerts, iVert, i, vert, numKnots = 0
    cdef double u
    cdef Vec3 t3
    cdef Vec2 t2

    for iKnot in range(initialSegmentKnot, endSegmentKnot):
        cur = <object>PyList_GET_ITEM(knots, iKnot)
        u = (numKnots / <double>totalNumKnots) if totalNumKnots != 0 else 0.0
        numVerts = cur.nVert
        iVert = cur.iVert
        if store_radius_z:
            for i in range(numVerts):
                vert = iVert + i
                t3 = <Vec3>PyList_GET_ITEM(uvs, vert)
                _list_set(uvs, vert, _vec3(u, t3.y, t3.z))
        else:
            for i in range(numVerts):
                vert = iVert + i
                t2 = <Vec2>PyList_GET_ITEM(uvs, vert)
                _list_set(uvs, vert, _vec2(u, t2.y))
        numKnots += 1
    return endSegmentKnot + 1


cdef inline double _lofted_curve(
    Py_ssize_t iKnot, Py_ssize_t firstKnotIndex,
    int knotCount, double partialProgress,
) noexcept:
    if knotCount < 3:
        return 0.0
    cdef double halfCount = ceil(5.0 if 5.0 < (knotCount / 2.0) else (knotCount / 2.0))
    cdef double nextHalfCount = ceil(5.0 if 5.0 < ((knotCount + 1) / 2.0) else ((knotCount + 1) / 2.0))
    cdef Py_ssize_t localIndex = iKnot - firstKnotIndex
    cdef Py_ssize_t reverseIndex = knotCount - localIndex - 1
    cdef Py_ssize_t nextReverseIndex = (knotCount + 1) - localIndex - 1
    cdef double curValue = 1.0
    cdef double nextValue = 1.0
    cdef double denom, atten

    if localIndex < halfCount:
        curValue = localIndex / (halfCount - 1.0)
    elif reverseIndex < halfCount:
        denom = halfCount - 1.0
        if denom < 1.0:
            denom = 1.0
        curValue = (0.0 if (reverseIndex - 1.0) < 0.0 else (reverseIndex - 1.0)) / denom

    if localIndex < nextHalfCount:
        nextValue = localIndex / (nextHalfCount - 1.0)
    elif nextReverseIndex < nextHalfCount:
        denom = nextHalfCount - 1.0
        if denom < 1.0:
            denom = 1.0
        nextValue = (0.0 if (nextReverseIndex - 1.0) < 0.0 else (nextReverseIndex - 1.0)) / denom

    curValue = curValue + (nextValue - curValue) * clamp01(0.185)
    curValue = curValue + (nextValue - curValue) * clamp01(partialProgress)
    atten = clamp01((knotCount - 3.0 + partialProgress) / (5.0 * 2.0 - 3.0))
    curValue *= atten
    return clamp01(curValue)


cpdef Py_ssize_t tube_modify_silhouette_segment_cy(
    object brush,
    object knots,
    object geom,
    object displacements,
    Py_ssize_t initialSegmentKnot,
    int shape_mod,
    bint end_caps,
    int verts_in_cap,
    int verts_in_circle,
    double taper_scalar,
    double petal_amt_cache,
    double petal_exp,
) except -1:
    cdef Py_ssize_t n_knots = PyList_GET_SIZE(knots)
    cdef double totalLength = 0.0
    cdef Py_ssize_t endSegmentKnot = initialSegmentKnot
    cdef object cur, prev
    while endSegmentKnot < n_knots:
        cur = <object>PyList_GET_ITEM(knots, endSegmentKnot)
        if cur.nVert <= 0:
            break
        totalLength += <double>cur.length
        endSegmentKnot += 1

    cdef double partialProgress = 0.0
    cdef int knotCount = <int>(endSegmentKnot - initialSegmentKnot)
    cdef double lastLength, spawn
    if shape_mod == 1:
        lastLength = brush.DistanceFromKnot(
            0 if (endSegmentKnot - 2) < 0 else (endSegmentKnot - 2),
            (<object>PyList_GET_ITEM(knots, endSegmentKnot - 1)).point.m_Pos,
        )
        spawn = brush.GetSpawnInterval((<object>PyList_GET_ITEM(knots, endSegmentKnot - 1)).smoothedPressure)
        if spawn == 0.0:
            partialProgress = 1.0 if lastLength > 0.0 else 0.0
        else:
            partialProgress = lastLength / spawn
        partialProgress = clamp01(partialProgress)

    cdef object verts = geom.m_Vertices
    cdef object norms = geom.m_Normals
    cdef double distance = 0.0
    cdef Py_ssize_t iKnot, i, vert, numVerts, iVert
    cdef bint isStart, isEnd, end_cap_complete
    cdef double t, radius, curve, displacement, smoothed_p, off_scale
    cdef double offx, offy, offz
    cdef Vec3 sp, dvec, nvec

    for iKnot in range(initialSegmentKnot, endSegmentKnot):
        cur = <object>PyList_GET_ITEM(knots, iKnot)
        prev = <object>PyList_GET_ITEM(knots, iKnot - 1)
        isStart = prev.nVert <= 0
        isEnd = (iKnot + 1 == n_knots) or ((<object>PyList_GET_ITEM(knots, iKnot + 1)).nVert <= 0)
        distance += <double>cur.length
        t = (distance / totalLength) if totalLength != 0.0 else 0.0
        numVerts = cur.nVert
        iVert = cur.iVert
        smoothed_p = <double>cur.smoothedPressure
        radius = (<double>brush.PressuredSize(smoothed_p)) / 2.0
        sp = <Vec3>cur.smoothedPos
        end_cap_complete = (verts_in_circle * 2 + verts_in_cap) == numVerts

        for i in range(numVerts):
            if end_caps:
                if isStart and i < verts_in_cap:
                    continue
                if isEnd and end_cap_complete and i >= verts_in_circle * 2:
                    continue
            vert = iVert + i
            dvec = <Vec3>PyList_GET_ITEM(displacements, vert)
            offx = 0.0; offy = 0.0; offz = 0.0
            curve = 0.0
            if shape_mod == 1:
                curve = _lofted_curve(iKnot, initialSegmentKnot, knotCount, partialProgress)
            elif shape_mod == 2:
                curve = fabs(sin(t * _PI))
            elif shape_mod == 3:
                curve = sin(t * 1.5 + 1.55)
            elif shape_mod == 4:
                curve = taper_scalar * (1.0 - t)
            elif shape_mod == 5:
                curve = fabs(sin(t * _PI))
                displacement = pow(t, petal_exp)
                nvec = <Vec3>PyList_GET_ITEM(norms, vert)
                off_scale = displacement * petal_amt_cache * smoothed_p
                offx = (nvec.x * displacement) * petal_amt_cache * smoothed_p
                offy = (nvec.y * displacement) * petal_amt_cache * smoothed_p
                offz = (nvec.z * displacement) * petal_amt_cache * smoothed_p
            _list_set(
                verts, vert,
                _vec3(
                    (offx + sp.x) + (radius * dvec.x) * curve,
                    (offy + sp.y) + (radius * dvec.y) * curve,
                    (offz + sp.z) + (radius * dvec.z) * curve,
                ),
            )
    return endSegmentKnot + 1
