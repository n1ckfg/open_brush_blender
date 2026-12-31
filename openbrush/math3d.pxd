# cython: language_level=3, binding=True

from cpython.object cimport PyTypeObject
from cpython.dict cimport PyDict_SetItemString

cdef extern from "Python.h":
    void PyType_Modified(PyTypeObject *type)


cdef inline void _c_set_type_attr(type cls, bytes name, object value) except *:
    PyDict_SetItemString(<object>(<PyTypeObject*>cls).tp_dict, <const char*>name, value)
    PyType_Modified(<PyTypeObject*>cls)


cpdef double clamp(double x, double lo, double hi)
cpdef double clamp01(double x)
cpdef double inverse_lerp(double a, double b, double value)
cpdef double sign(double x)


cdef class Vec2:
    cdef public double x
    cdef public double y


cdef class Vec3:
    cdef public double x
    cdef public double y
    cdef public double z


cdef class Vec4:
    cdef public double x
    cdef public double y
    cdef public double z
    cdef public double w


cdef class Quat:
    cdef public double x
    cdef public double y
    cdef public double z
    cdef public double w


cdef class TrTransform:
    cdef public Vec3 translation
    cdef public Quat rotation
    cdef public double scale


cdef class Color:
    cdef public double r
    cdef public double g
    cdef public double b
    cdef public double a


cdef class Color32:
    cdef public int r
    cdef public int g
    cdef public int b
    cdef public int a


cpdef Vec2 _vec2(double x, double y)
cpdef Vec3 _vec3(double x, double y, double z)
cpdef Vec4 _vec4(double x, double y, double z, double w)
cpdef Quat _quat(double x, double y, double z, double w)

cpdef Quat compute_minimal_rotation_frame(
    Vec3 tangent,
    object previous_frame,
    Quat bootstrap_orientation,
)
