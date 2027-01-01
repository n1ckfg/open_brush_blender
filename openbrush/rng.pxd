# cython: language_level=3, binding=True

from openbrush.math3d cimport Vec2, Vec3, Quat, _vec2, _vec3, _quat


cdef inline double _c_f32(double x) noexcept:
    return <double>(<float>x)


cpdef double _f32(double x)


cdef class StatelessRng:
    cdef unsigned int _seed

    cpdef double in01(self, long long salt)
    cpdef double in_range(self, long long salt, double minimum, double maximum)
    cpdef long long in_int_range(self, long long salt, long long minimum, long long maximum)
    cpdef Vec2 on_unit_circle(self, long long salt)
    cpdef Vec2 in_unit_circle(self, long long salt)
    cpdef Vec3 on_unit_sphere(self, long long salt)
    cpdef Vec3 in_unit_sphere(self, long long salt)
    cpdef Quat rotation(self, long long salt)
