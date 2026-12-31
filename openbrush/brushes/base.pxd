# cython: language_level=3, binding=True, annotation_typing=False

from openbrush.math3d cimport Color32, Quat, TrTransform, Vec2, Vec3, Vec4, _vec2, _vec3, _vec4
from openbrush.rng cimport StatelessRng


cdef inline double _c_f32(double x) noexcept:
    return <double>(<float>x)
