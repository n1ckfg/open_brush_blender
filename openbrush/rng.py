"""Stateless deterministic RNG port of Assets/Scripts/Util/StatelessRng.cs."""

from __future__ import annotations

import math
import struct

from .math3d import Quat, Vec2, Vec3


try:
    import cython
    _CYTHON_COMPILED = cython.compiled
except ImportError:
    _CYTHON_COMPILED = False

_F32_STRUCT = struct.Struct("<f")
_pack_f32 = _F32_STRUCT.pack
_unpack_f32 = _F32_STRUCT.unpack


def _f32(x: float) -> float:
    """Round a Python float through IEEE-754 binary32 like C# float."""
    if _CYTHON_COMPILED:
        return _c_f32(x)
    return _unpack_f32(_pack_f32(x))[0]


_TWO_TO_NEGATIVE_24 = _f32(2.0 ** -24)
_TWO_TO_NEGATIVE_32 = _f32(2.0 ** -32)
# 1 minus ulp/2, matching StatelessRng.kLargestFloatLessThanOne
K_LARGEST_FLOAT_LESS_THAN_ONE = _f32(1.0 - _TWO_TO_NEGATIVE_24)
_TWO_PI = _f32(2.0 * math.pi)


class StatelessRng:
    """Deterministic O(1) salted random generator.

    Matches lowbias32(seed ^ salt) with 32-bit unsigned wraparound and
    float32 In01 conversion.
    """

    kLargestFloatLessThanOne = K_LARGEST_FLOAT_LESS_THAN_ONE

    __slots__ = ("_seed",)

    def __init__(self, seed: int):
        # C# int seed is 32-bit signed; identity is preserved bit-wise.
        self._seed = int(seed) & 0xFFFFFFFF
        if self._seed >= 0x80000000:
            # keep as raw 32-bit unsigned internally; Seed returns signed int
            pass

    @property
    def seed(self) -> int:
        s = self._seed
        return s - 0x100000000 if s >= 0x80000000 else s

    @property
    def Seed(self) -> int:
        s = self._seed
        return s - 0x100000000 if s >= 0x80000000 else s

    @staticmethod
    def _lowbias32(x: int) -> int:
        x &= 0xFFFFFFFF
        x ^= x >> 16
        x = (x * 0x7FEB352D) & 0xFFFFFFFF
        x ^= x >> 15
        x = (x * 0x846CA68B) & 0xFFFFFFFF
        x ^= x >> 16
        return x & 0xFFFFFFFF

    lowbias32 = _lowbias32

    @staticmethod
    def uint32_to_float01(a: int) -> float:
        # ((float)a) * 2^-32 in float32 arithmetic, clamped below 1.0.
        f = _f32(float(a & 0xFFFFFFFF))
        ret = _f32(f * _TWO_TO_NEGATIVE_32)
        return ret if ret < K_LARGEST_FLOAT_LESS_THAN_ONE else K_LARGEST_FLOAT_LESS_THAN_ONE

    UInt32ToFloat01 = uint32_to_float01

    def in01(self, salt: int) -> float:
        raw = (self._seed ^ (int(salt) & 0xFFFFFFFF)) & 0xFFFFFFFF
        h = self._lowbias32(raw)
        return self.uint32_to_float01(h)

    In01 = in01

    def in_range(self, salt: int, minimum: float, maximum: float) -> float:
        delta = _f32(_f32(maximum) - _f32(minimum))
        return _f32(_f32(minimum) + _f32(delta * self.in01(salt)))

    InRange = in_range

    def in_int_range(self, salt: int, minimum: int, maximum: int) -> int:
        delta = maximum - minimum
        # C# (int)(delta * In01(salt)) truncates toward zero.
        return minimum + int(_f32(_f32(delta) * self.in01(salt)))

    InIntRange = in_int_range

    def on_unit_circle(self, salt: int) -> Vec2:
        angle = self.in_range(salt, 0.0, _TWO_PI)
        return Vec2(_f32(math.sin(angle)), _f32(math.cos(angle)))

    OnUnitCircle = on_unit_circle

    def in_unit_circle(self, salt: int) -> Vec2:
        k = _f32(math.sqrt(self.in01(salt + 1)))
        return self.on_unit_circle(salt) * k

    InUnitCircle = in_unit_circle

    def on_unit_sphere(self, salt: int) -> Vec3:
        u = self.in_range(salt, -1.0, 1.0)
        theta = self.in_range(salt + 1, 0.0, _TWO_PI)
        k = _f32(math.sqrt(_f32(1.0 - _f32(u * u))))
        return Vec3(
            _f32(k * _f32(math.cos(theta))),
            _f32(k * _f32(math.sin(theta))),
            u,
        )

    OnUnitSphere = on_unit_sphere

    def in_unit_sphere(self, salt: int) -> Vec3:
        k = _f32(_f32(self.in01(salt + 2)) ** _f32(1.0 / 3.0))
        return self.on_unit_sphere(salt) * k

    InUnitSphere = in_unit_sphere

    def rotation(self, salt: int) -> Quat:
        v12 = self.in_unit_circle(salt)
        s1 = _f32(v12.x * v12.x + v12.y * v12.y)
        v34 = self.on_unit_circle(salt + 2) * _f32(math.sqrt(max(_f32(1.0 - s1), 0.0)))
        return Quat(v12.x, v12.y, v34.x, v34.y)

    Rotation = rotation

    # Salt-reuse check is a no-op outside the Unity editor.
    @staticmethod
    def begin_salt_reuse_check():
        return None

    @staticmethod
    def end_salt_reuse_check():
        return None
