# cython: language_level=3, binding=True

from libc.math cimport sqrt, fabs
from openbrush.math3d cimport Vec3, _vec3


cpdef list _np_farthest_face_cy(
    double[:, ::1] points,
    double[:, ::1] normals,
    double[:, ::1] origins,
    object fids,
    object point_ids,
    double tol,
)

cpdef int _np_farthest_point_cy(
    double[:, ::1] points,
    double[:, ::1] normals,
    double[:, ::1] origins,
    int fid,
    object point_ids,
    double tol,
)

cpdef list _np_visible_from_cy(
    double[:, ::1] points,
    double[:, ::1] normals,
    double[:, ::1] origins,
    unsigned char[::1] alive,
    int vi,
    double tol,
)


cdef class _FaceTable:
    cdef public list py_points
    cdef public dict py_faces
    cdef int _capacity
    cdef public bint _np_ready
    cdef public object points
    cdef public object normals
    cdef public object origins
    cdef public object alive

    cpdef _ensure_np(self)
    cpdef add(self, int fid, object tri, Vec3 normal)
    cpdef remove(self, int fid)
    cpdef double _py_distance(self, int fid, int vi)
    cpdef list farthest_face(self, object fids, object point_ids, double tol)
    cpdef int farthest_point(self, int fid, object point_ids, double tol)
    cpdef list visible_from(self, int vi, double tol)
