"""Math primitives matching the Unity semantics used by Open Brush.

This is deliberately pure Python (no numpy in the hot geometry paths).
All vector/quaternion/transform objects are immutable value objects,
mirroring the value semantics of Unity's structs.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Union

EPSILON = 1e-5
K_EPSILON = 1.0e-5
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

_new = object.__new__


def _set_class_const(cls, name: str, value) -> None:
    try:
        setattr(cls, name, value)
    except TypeError:
        _c_set_type_attr(cls, name.encode("ascii"), value)


def _vec2(x: float, y: float) -> "Vec2":
    v = Vec2.__new__(Vec2)
    v.x = x
    v.y = y
    return v


def _vec3(x: float, y: float, z: float) -> "Vec3":
    v = Vec3.__new__(Vec3)
    v.x = x
    v.y = y
    v.z = z
    return v


def _vec4(x: float, y: float, z: float, w: float) -> "Vec4":
    v = Vec4.__new__(Vec4)
    v.x = x
    v.y = y
    v.z = z
    v.w = w
    return v


def _quat(x: float, y: float, z: float, w: float) -> "Quat":
    q = Quat.__new__(Quat)
    q.x = x
    q.y = y
    q.z = z
    q.w = w
    return q


def clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def clamp01(x: float) -> float:
    return clamp(x, 0.0, 1.0)


def lerp(a: float, b: float, t: float) -> float:
    """Unity Mathf.Lerp: clamped interpolation."""
    return a + (b - a) * clamp01(t)


def lerp_unclamped(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def inverse_lerp(a: float, b: float, value: float) -> float:
    # Unity Mathf.InverseLerp returns 0 (not 1) when a == b.
    if a == b:
        return 0.0
    return clamp01((value - a) / (b - a))


def sign(x: float) -> float:
    if x >= 0.0:
        return 1.0
    return -1.0


def approximately(a: float, b: float) -> bool:
    return abs(a - b) < max(1e-6 * max(abs(a), abs(b)), 1.0e-6)


class Vec2:
    __slots__ = ("x", "y")

    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.x = float(x)
        self.y = float(y)

    def __repr__(self) -> str:
        return f"Vec2({self.x!r}, {self.y!r})"

    def __iter__(self):
        yield self.x
        yield self.y

    def __getitem__(self, i: int) -> float:
        return (self.x, self.y)[i]

    def __add__(self, o: "Vec2") -> "Vec2":
        if not isinstance(self, Vec2) or not isinstance(o, Vec2):
            return NotImplemented
        return _vec2(self.x + o.x, self.y + o.y)

    def __sub__(self, o: "Vec2") -> "Vec2":
        if not isinstance(self, Vec2) or not isinstance(o, Vec2):
            return NotImplemented
        return _vec2(self.x - o.x, self.y - o.y)

    def __mul__(self, s):
        ts = type(s)
        if ts is float or ts is int:
            return _vec2(self.x * s, self.y * s)
        if isinstance(s, Vec2):
            return _vec2(self.x * s.x, self.y * s.y)
        if isinstance(s, (int, float)):
            return Vec2(self.x * s, self.y * s)
        return NotImplemented

    def __rmul__(self, s):
        ts = type(s)
        if ts is float or ts is int:
            return _vec2(self.x * s, self.y * s)
        if isinstance(s, (int, float)):
            return Vec2(self.x * s, self.y * s)
        return NotImplemented

    def __truediv__(self, s: float) -> "Vec2":
        if not isinstance(self, Vec2):
            return NotImplemented
        ts = type(s)
        if ts is float or ts is int:
            return _vec2(self.x / s, self.y / s)
        if isinstance(s, (int, float)):
            return Vec2(self.x / s, self.y / s)
        return NotImplemented

    def __neg__(self) -> "Vec2":
        return _vec2(-self.x, -self.y)

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Vec2):
            return NotImplemented
        dx = self.x - o.x
        dy = self.y - o.y
        return (dx * dx + dy * dy) < 9.99999944e-11

    def __hash__(self):
        return hash((self.x, self.y))

    @property
    def sqr_magnitude(self) -> float:
        return self.x * self.x + self.y * self.y

    @property
    def magnitude(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y)

    @property
    def normalized(self) -> "Vec2":
        x = self.x
        y = self.y
        m = math.sqrt(x * x + y * y)
        if m > 1e-5:
            return _vec2(x / m, y / m)
        return _vec2(0.0, 0.0)

    def set(self, x: float, y: float) -> "Vec2":
        return Vec2(x, y)

    @staticmethod
    def dot(a: "Vec2", b: "Vec2") -> float:
        return a.x * b.x + a.y * b.y

    @staticmethod
    def lerp(a: "Vec2", b: "Vec2", t: float) -> "Vec2":
        t = clamp01(t)
        return _vec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)


_set_class_const(Vec2, "zero", Vec2(0.0, 0.0))
_set_class_const(Vec2, "one", Vec2(1.0, 1.0))


class Vec3:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self) -> str:
        return f"Vec3({self.x!r}, {self.y!r}, {self.z!r})"

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.z

    def __getitem__(self, i: int) -> float:
        return (self.x, self.y, self.z)[i]

    def __add__(self, o: "Vec3") -> "Vec3":
        if not isinstance(self, Vec3) or not isinstance(o, Vec3):
            return NotImplemented
        return _vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: "Vec3") -> "Vec3":
        if not isinstance(self, Vec3) or not isinstance(o, Vec3):
            return NotImplemented
        return _vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s):
        ts = type(s)
        if ts is float or ts is int:
            return _vec3(self.x * s, self.y * s, self.z * s)
        if isinstance(s, Vec3):
            return _vec3(self.x * s.x, self.y * s.y, self.z * s.z)
        if isinstance(s, (int, float)):
            return Vec3(self.x * s, self.y * s, self.z * s)
        return NotImplemented

    def __rmul__(self, s):
        ts = type(s)
        if ts is float or ts is int:
            return _vec3(self.x * s, self.y * s, self.z * s)
        if isinstance(s, (int, float)):
            return Vec3(self.x * s, self.y * s, self.z * s)
        return NotImplemented

    def __truediv__(self, s: float) -> "Vec3":
        if not isinstance(self, Vec3):
            return NotImplemented
        ts = type(s)
        if ts is float or ts is int:
            return _vec3(self.x / s, self.y / s, self.z / s)
        if isinstance(s, (int, float)):
            return Vec3(self.x / s, self.y / s, self.z / s)
        return NotImplemented

    def __neg__(self) -> "Vec3":
        return _vec3(-self.x, -self.y, -self.z)

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Vec3):
            return NotImplemented
        dx = self.x - o.x
        dy = self.y - o.y
        dz = self.z - o.z
        return (dx * dx + dy * dy + dz * dz) < 9.99999944e-11

    def __hash__(self):
        return hash((self.x, self.y, self.z))

    @property
    def sqr_magnitude(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    @property
    def magnitude(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @property
    def normalized(self) -> "Vec3":
        x = self.x
        y = self.y
        z = self.z
        m = math.sqrt(x * x + y * y + z * z)
        if m > 1e-5:
            return _vec3(x / m, y / m, z / m)
        return _vec3(0.0, 0.0, 0.0)

    def with_x(self, x: float) -> "Vec3":
        return Vec3(x, self.y, self.z)

    def with_y(self, y: float) -> "Vec3":
        return Vec3(self.x, y, self.z)

    def with_z(self, z: float) -> "Vec3":
        return Vec3(self.x, self.y, z)

    @staticmethod
    def dot(a: "Vec3", b: "Vec3") -> float:
        return a.x * b.x + a.y * b.y + a.z * b.z

    @staticmethod
    def cross(a: "Vec3", b: "Vec3") -> "Vec3":
        return _vec3(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        )

    @staticmethod
    def distance(a: "Vec3", b: "Vec3") -> float:
        dx = a.x - b.x
        dy = a.y - b.y
        dz = a.z - b.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @staticmethod
    def lerp(a: "Vec3", b: "Vec3", t: float) -> "Vec3":
        t = clamp01(t)
        return _vec3(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
        )

    @staticmethod
    def lerp_unclamped(a: "Vec3", b: "Vec3", t: float) -> "Vec3":
        return _vec3(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
        )

    @staticmethod
    def slerp(a: "Vec3", b: "Vec3", t: float) -> "Vec3":
        """Spherical interpolation, matching Unity's Vector3.Slerp semantics."""
        t = clamp01(t)
        ax, ay, az = a.x, a.y, a.z
        bx, by, bz = b.x, b.y, b.z
        mag_a = math.sqrt(ax * ax + ay * ay + az * az)
        mag_b = math.sqrt(bx * bx + by * by + bz * bz)
        if mag_a < 1e-5 or mag_b < 1e-5:
            return _vec3(ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t)
        dot = (ax * bx + ay * by + az * bz) / (mag_a * mag_b)
        dot = clamp(dot, -1.0, 1.0)
        if dot > 0.99995:
            return _vec3(ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t)
        if dot < -0.99995:
            # Antipodal; Unity's behavior is unstable here, fall back to lerp.
            return _vec3(ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t)
        theta = math.acos(dot)
        sin_theta = math.sin(theta)
        if abs(sin_theta) < 1e-6:
            return _vec3(ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t)
        w1 = math.sin((1.0 - t) * theta) / sin_theta
        w2 = math.sin(t * theta) / sin_theta
        mag = mag_a + (mag_b - mag_a) * t
        s1 = w1 / mag_a
        s2 = w2 / mag_b
        return _vec3(
            (ax * s1 + bx * s2) * mag,
            (ay * s1 + by * s2) * mag,
            (az * s1 + bz * s2) * mag,
        )

    @staticmethod
    def scale(a: "Vec3", b: "Vec3") -> "Vec3":
        return _vec3(a.x * b.x, a.y * b.y, a.z * b.z)

    @staticmethod
    def angle(from_v: "Vec3", to_v: "Vec3") -> float:
        """Unity Vector3.Angle: unsigned angle in degrees."""
        fx, fy, fz = from_v.x, from_v.y, from_v.z
        tx, ty, tz = to_v.x, to_v.y, to_v.z
        denom = math.sqrt((fx * fx + fy * fy + fz * fz) * (tx * tx + ty * ty + tz * tz))
        if denom < 1e-15:
            return 0.0
        dot = clamp((fx * tx + fy * ty + fz * tz) / denom, -1.0, 1.0)
        return math.acos(dot) * RAD2DEG

    Angle = angle


_set_class_const(Vec3, "zero", Vec3(0.0, 0.0, 0.0))
_set_class_const(Vec3, "one", Vec3(1.0, 1.0, 1.0))
_set_class_const(Vec3, "up", Vec3(0.0, 1.0, 0.0))
_set_class_const(Vec3, "down", Vec3(0.0, -1.0, 0.0))
_set_class_const(Vec3, "forward", Vec3(0.0, 0.0, 1.0))
_set_class_const(Vec3, "back", Vec3(0.0, 0.0, -1.0))
_set_class_const(Vec3, "right", Vec3(1.0, 0.0, 0.0))
_set_class_const(Vec3, "left", Vec3(-1.0, 0.0, 0.0))


class Vec4:
    __slots__ = ("x", "y", "z", "w")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.w = float(w)

    def __repr__(self) -> str:
        return f"Vec4({self.x!r}, {self.y!r}, {self.z!r}, {self.w!r})"

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.z
        yield self.w

    def __getitem__(self, i: int) -> float:
        return (self.x, self.y, self.z, self.w)[i]

    def __add__(self, o: "Vec4") -> "Vec4":
        if not isinstance(self, Vec4) or not isinstance(o, Vec4):
            return NotImplemented
        return _vec4(self.x + o.x, self.y + o.y, self.z + o.z, self.w + o.w)

    def __sub__(self, o: "Vec4") -> "Vec4":
        if not isinstance(self, Vec4) or not isinstance(o, Vec4):
            return NotImplemented
        return _vec4(self.x - o.x, self.y - o.y, self.z - o.z, self.w - o.w)

    def __mul__(self, s):
        ts = type(s)
        if ts is float or ts is int:
            return _vec4(self.x * s, self.y * s, self.z * s, self.w * s)
        if isinstance(s, (int, float)):
            return Vec4(self.x * s, self.y * s, self.z * s, self.w * s)
        return NotImplemented

    def __rmul__(self, s):
        ts = type(s)
        if ts is float or ts is int:
            return _vec4(self.x * s, self.y * s, self.z * s, self.w * s)
        if isinstance(s, (int, float)):
            return Vec4(self.x * s, self.y * s, self.z * s, self.w * s)
        return NotImplemented

    def __truediv__(self, s: float) -> "Vec4":
        if not isinstance(self, Vec4):
            return NotImplemented
        ts = type(s)
        if ts is float or ts is int:
            return _vec4(self.x / s, self.y / s, self.z / s, self.w / s)
        if isinstance(s, (int, float)):
            return Vec4(self.x / s, self.y / s, self.z / s, self.w / s)
        return NotImplemented

    def __neg__(self) -> "Vec4":
        return _vec4(-self.x, -self.y, -self.z, -self.w)

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Vec4):
            return NotImplemented
        dx = self.x - o.x
        dy = self.y - o.y
        dz = self.z - o.z
        dw = self.w - o.w
        return (dx * dx + dy * dy + dz * dz + dw * dw) < 9.99999944e-11

    def __hash__(self):
        return hash((self.x, self.y, self.z, self.w))

    @property
    def sqr_magnitude(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w

    @property
    def magnitude(self) -> float:
        return math.sqrt(self.sqr_magnitude)

    def with_w(self, w: float) -> "Vec4":
        return Vec4(self.x, self.y, self.z, w)

    def with_xyz(self, v: Vec3) -> "Vec4":
        return Vec4(v.x, v.y, v.z, self.w)

    @staticmethod
    def dot(a: "Vec4", b: "Vec4") -> float:
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w


_set_class_const(Vec4, "zero", Vec4(0.0, 0.0, 0.0, 0.0))
_set_class_const(Vec4, "one", Vec4(1.0, 1.0, 1.0, 1.0))


class Quat:
    __slots__ = ("x", "y", "z", "w")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 1.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.w = float(w)

    def __repr__(self) -> str:
        return f"Quat({self.x!r}, {self.y!r}, {self.z!r}, {self.w!r})"

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.z
        yield self.w

    def __neg__(self) -> "Quat":
        return _quat(-self.x, -self.y, -self.z, -self.w)

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Quat):
            return NotImplemented
        # Unity's Quaternion == is approximate: IsEqualUsingDot(dot) => dot > 0.999999f.
        return Quat.dot(self, o) > 0.999999

    def __mul__(self, other):
        if not isinstance(self, Quat):
            return NotImplemented
        if type(other) is Vec3:
            sx, sy, sz, sw = self.x, self.y, self.z, self.w
            x2 = sx * 2.0
            y2 = sy * 2.0
            z2 = sz * 2.0
            xx = sx * x2
            yy = sy * y2
            zz = sz * z2
            xy = sx * y2
            xz = sx * z2
            yz = sy * z2
            wx = sw * x2
            wy = sw * y2
            wz = sw * z2
            ox, oy, oz = other.x, other.y, other.z
            return _vec3(
                (1.0 - (yy + zz)) * ox + (xy - wz) * oy + (xz + wy) * oz,
                (xy + wz) * ox + (1.0 - (xx + zz)) * oy + (yz - wx) * oz,
                (xz - wy) * ox + (yz + wx) * oy + (1.0 - (xx + yy)) * oz,
            )
        if type(other) is Quat:
            sx, sy, sz, sw = self.x, self.y, self.z, self.w
            ox, oy, oz, ow = other.x, other.y, other.z, other.w
            return _quat(
                sw * ox + sx * ow + sy * oz - sz * oy,
                sw * oy + sy * ow + sz * ox - sx * oz,
                sw * oz + sz * ow + sx * oy - sy * ox,
                sw * ow - sx * ox - sy * oy - sz * oz,
            )
        if isinstance(other, Quat):
            return _quat(
                self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
                self.w * other.y + self.y * other.w + self.z * other.x - self.x * other.z,
                self.w * other.z + self.z * other.w + self.x * other.y - self.y * other.x,
                self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            )
        if isinstance(other, Vec3):
            x2 = self.x * 2.0
            y2 = self.y * 2.0
            z2 = self.z * 2.0
            xx = self.x * x2
            yy = self.y * y2
            zz = self.z * z2
            xy = self.x * y2
            xz = self.x * z2
            yz = self.y * z2
            wx = self.w * x2
            wy = self.w * y2
            wz = self.w * z2
            return _vec3(
                (1.0 - (yy + zz)) * other.x + (xy - wz) * other.y + (xz + wy) * other.z,
                (xy + wz) * other.x + (1.0 - (xx + zz)) * other.y + (yz - wx) * other.z,
                (xz - wy) * other.x + (yz + wx) * other.y + (1.0 - (xx + yy)) * other.z,
            )
        return NotImplemented

    @property
    def sqr_magnitude(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w

    @property
    def magnitude(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)

    @property
    def normalized(self) -> "Quat":
        x, y, z, w = self.x, self.y, self.z, self.w
        m = math.sqrt(x * x + y * y + z * z + w * w)
        if m < 1e-5:
            return _quat(0.0, 0.0, 0.0, 1.0)
        return _quat(x / m, y / m, z / m, w / m)

    @property
    def im(self) -> Vec3:
        return _vec3(self.x, self.y, self.z)

    def negated(self) -> "Quat":
        return -self

    def true_inverse(self) -> "Quat":
        x, y, z, w = self.x, self.y, self.z, self.w
        sqr = x * x + y * y + z * z + w * w
        if sqr == 0.0:
            return _quat(0.0, 0.0, 0.0, 1.0)
        f = 1.0 / sqr
        return _quat(-x * f, -y * f, -z * f, w * f)

    inverse = true_inverse

    def log(self) -> "Quat":
        vec_len_sq = self.x * self.x + self.y * self.y + self.z * self.z
        len_sq = vec_len_sq + self.w * self.w
        if abs(len_sq - 1.0) > 3e-3:
            raise ValueError("Quaternion must be unit")
        sin_theta = math.sqrt(vec_len_sq)
        theta = math.atan2(sin_theta, self.w)
        if sin_theta < 1e-5:
            if self.w > 0:
                return Quat(self.x, self.y, self.z, 0.0)
            axis = Vec3(self.x, self.y, self.z).normalized
            if axis == Vec3.zero:
                axis = Vec3.up
            axis = axis * theta
            return Quat(axis.x, axis.y, axis.z, 0.0)
        k = theta / sin_theta
        return Quat(k * self.x, k * self.y, k * self.z, 0.0)

    def exp(self) -> "Quat":
        if self.w != 0.0:
            raise ValueError("Quaternion must be pure (w=0)")
        v = Vec3(self.x, self.y, self.z)
        v_len = v.magnitude
        if v_len < 1e-4:
            # Faithful to QuaternionExtensions.Exp (which sets this to vLen).
            sin_v_over_v = v_len
        else:
            sin_v_over_v = math.sin(v_len) / v_len
        v = v * sin_v_over_v
        return Quat(v.x, v.y, v.z, math.cos(v_len))

    @staticmethod
    def dot(a: "Quat", b: "Quat") -> float:
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w

    @staticmethod
    def angle_axis(angle_degrees: float, axis: Vec3) -> "Quat":
        a = axis.normalized
        half = angle_degrees * DEG2RAD * 0.5
        s = math.sin(half)
        return _quat(a.x * s, a.y * s, a.z * s, math.cos(half))

    @staticmethod
    def axis_angle(axis: Vec3, angle_radians: float) -> "Quat":
        a = axis.normalized
        half = angle_radians * 0.5
        s = math.sin(half)
        return _quat(a.x * s, a.y * s, a.z * s, math.cos(half))

    @staticmethod
    def angle_axis_rad(angle_radians: float, axis: Vec3) -> "Quat":
        return Quat.axis_angle(axis, angle_radians)

    @staticmethod
    def from_rotation_matrix(m00, m01, m02, m10, m11, m12, m20, m21, m22) -> "Quat":
        trace = m00 + m11 + m22
        if trace > 0.0:
            root = math.sqrt(trace + 1.0)
            w = 0.5 * root
            s = 0.5 / root
            x = (m21 - m12) * s
            y = (m02 - m20) * s
            z = (m10 - m01) * s
        elif m00 > m11 and m00 > m22:
            root = math.sqrt(max(1.0 + m00 - m11 - m22, 0.0))
            x = 0.5 * root
            s = 0.5 / root if root > 0 else 0.0
            w = (m21 - m12) * s
            y = (m01 + m10) * s
            z = (m02 + m20) * s
        elif m11 > m22:
            root = math.sqrt(max(1.0 + m11 - m00 - m22, 0.0))
            y = 0.5 * root
            s = 0.5 / root if root > 0 else 0.0
            w = (m02 - m20) * s
            x = (m01 + m10) * s
            z = (m12 + m21) * s
        else:
            root = math.sqrt(max(1.0 + m22 - m00 - m11, 0.0))
            z = 0.5 * root
            s = 0.5 / root if root > 0 else 0.0
            w = (m10 - m01) * s
            x = (m02 + m20) * s
            y = (m12 + m21) * s
        m = math.sqrt(x * x + y * y + z * z + w * w)
        if m < 1e-5:
            return _quat(0.0, 0.0, 0.0, 1.0)
        return _quat(x / m, y / m, z / m, w / m)

    @staticmethod
    def look_rotation(forward: Vec3, upwards: Vec3 = Vec3.up) -> "Quat":
        f = forward.normalized
        if f.sqr_magnitude < 1e-10:
            return Quat(0.0, 0.0, 0.0, 1.0)
        right = Vec3.cross(upwards, f)
        if right.sqr_magnitude < 1e-10:
            # Collinear up vector. Choose a stable orthogonal fallback axis.
            up_hint = Vec3.right if abs(f.x) < 0.9 else Vec3.up
            right = Vec3.cross(up_hint, f)
            if right.sqr_magnitude < 1e-10:
                right = Vec3.cross(Vec3.up, f)
        right = right.normalized
        up = Vec3.cross(f, right)
        # Columns are right, up, forward.
        return Quat.from_rotation_matrix(
            right.x, up.x, f.x,
            right.y, up.y, f.y,
            right.z, up.z, f.z,
        )

    @staticmethod
    def from_to_rotation(from_v: Vec3, to_v: Vec3) -> "Quat":
        a = from_v.normalized
        b = to_v.normalized
        if a.sqr_magnitude < 1e-10 or b.sqr_magnitude < 1e-10:
            return _quat(0.0, 0.0, 0.0, 1.0)
        dot = clamp(a.x * b.x + a.y * b.y + a.z * b.z, -1.0, 1.0)
        if dot > 0.999999:
            return _quat(0.0, 0.0, 0.0, 1.0)
        if dot < -0.999999:
            axis = Vec3.cross(Vec3.right, a)
            if axis.sqr_magnitude < 1e-10:
                axis = Vec3.cross(Vec3.up, a)
            return Quat.angle_axis(180.0, axis)
        cx = a.y * b.z - a.z * b.y
        cy = a.z * b.x - a.x * b.z
        cz = a.x * b.y - a.y * b.x
        cw = 1.0 + dot
        m = math.sqrt(cx * cx + cy * cy + cz * cz + cw * cw)
        if m < 1e-5:
            return _quat(0.0, 0.0, 0.0, 1.0)
        return _quat(cx / m, cy / m, cz / m, cw / m)

    @staticmethod
    def slerp(a: "Quat", b: "Quat", t: float) -> "Quat":
        t = clamp01(t)
        cos_half = Quat.dot(a, b)
        if cos_half < 0.0:
            b = -b
            cos_half = -cos_half
        if cos_half > 0.9995:
            q = Quat(
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
                a.w + (b.w - a.w) * t,
            )
            return q.normalized
        theta = math.acos(clamp(cos_half, -1.0, 1.0))
        sin_theta = math.sin(theta)
        w1 = math.sin((1.0 - t) * theta) / sin_theta
        w2 = math.sin(t * theta) / sin_theta
        return Quat(
            a.x * w1 + b.x * w2,
            a.y * w1 + b.y * w2,
            a.z * w1 + b.z * w2,
            a.w * w1 + b.w * w2,
        )

    @staticmethod
    def angle(a: "Quat", b: "Quat") -> float:
        """Unity Quaternion.Angle: angle in degrees (always non-negative)."""
        dot = min(abs(Quat.dot(a, b)), 1.0)
        return 2.0 * math.acos(dot) * RAD2DEG

    Angle = angle


_set_class_const(Quat, "identity", Quat(0.0, 0.0, 0.0, 1.0))


def compute_minimal_rotation_frame(
    tangent: Vec3,
    previous_frame: Optional[Quat],
    bootstrap_orientation: Quat,
) -> Quat:
    """Port of MathUtils.ComputeMinimalRotationFrame."""
    if previous_frame is None:
        desired_up = bootstrap_orientation * Vec3.up
        if Vec3.dot(desired_up, tangent) < 0.01:
            desired_up = bootstrap_orientation * Vec3.right
        return Quat.look_rotation(tangent, desired_up)
    n_prev_tangent = previous_frame * Vec3.forward
    minimal = Quat.from_to_rotation(n_prev_tangent, tangent)
    return minimal * previous_frame


class Mat4:
    """Row-major 4x4 matrix matching UnityEngine.Matrix4x4 conventions."""

    __slots__ = ("m",)

    def __init__(self, values: Optional[Iterable[float]] = None):
        if values is None:
            self.m = (
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            )
        else:
            vals = tuple(float(v) for v in values)
            if len(vals) != 16:
                raise ValueError("Mat4 requires 16 values")
            self.m = vals

    def __repr__(self) -> str:
        return f"Mat4({self.m!r})"

    def __getitem__(self, rc):
        r, c = rc
        return self.m[r * 4 + c]

    @property
    def m00(self):
        return self.m[0]

    @property
    def m01(self):
        return self.m[1]

    @property
    def m02(self):
        return self.m[2]

    @property
    def m03(self):
        return self.m[3]

    @property
    def m10(self):
        return self.m[4]

    @property
    def m11(self):
        return self.m[5]

    @property
    def m12(self):
        return self.m[6]

    @property
    def m13(self):
        return self.m[7]

    @property
    def m20(self):
        return self.m[8]

    @property
    def m21(self):
        return self.m[9]

    @property
    def m22(self):
        return self.m[10]

    @property
    def m23(self):
        return self.m[11]

    @property
    def m30(self):
        return self.m[12]

    @property
    def m31(self):
        return self.m[13]

    @property
    def m32(self):
        return self.m[14]

    @property
    def m33(self):
        return self.m[15]

    def get_column(self, c: int) -> Vec4:
        return Vec4(self.m[c], self.m[4 + c], self.m[8 + c], self.m[12 + c])

    def __mul__(self, other):
        if isinstance(other, Mat4):
            a = self.m
            b = other.m
            out = [0.0] * 16
            for r in range(4):
                for c in range(4):
                    out[r * 4 + c] = (
                        a[r * 4 + 0] * b[0 * 4 + c]
                        + a[r * 4 + 1] * b[1 * 4 + c]
                        + a[r * 4 + 2] * b[2 * 4 + c]
                        + a[r * 4 + 3] * b[3 * 4 + c]
                    )
            return Mat4(out)
        if isinstance(other, Vec4):
            out = []
            for r in range(4):
                out.append(
                    self.m[r * 4 + 0] * other.x
                    + self.m[r * 4 + 1] * other.y
                    + self.m[r * 4 + 2] * other.z
                    + self.m[r * 4 + 3] * other.w
                )
            return Vec4(*out)
        return NotImplemented

    def multiply_point(self, p: Vec3) -> Vec3:
        v = self * Vec4(p.x, p.y, p.z, 1.0)
        if v.w != 1.0 and v.w != 0.0:
            return Vec3(v.x / v.w, v.y / v.w, v.z / v.w)
        return Vec3(v.x, v.y, v.z)

    def multiply_vector(self, p: Vec3) -> Vec3:
        v = self * Vec4(p.x, p.y, p.z, 0.0)
        return Vec3(v.x, v.y, v.z)

    @property
    def transpose(self) -> "Mat4":
        m = self.m
        return Mat4((
            m[0], m[4], m[8], m[12],
            m[1], m[5], m[9], m[13],
            m[2], m[6], m[10], m[14],
            m[3], m[7], m[11], m[15],
        ))

    @property
    def inverse(self) -> "Mat4":
        # Gauss-Jordan on [A | I].
        a = [list(self.m[r * 4:(r + 1) * 4]) + [1.0 if r == c else 0.0 for c in range(4)]
             for r in range(4)]
        for col in range(4):
            pivot = max(range(col, 4), key=lambda r: abs(a[r][col]))
            if abs(a[pivot][col]) < 1e-12:
                raise ValueError("Singular matrix")
            if pivot != col:
                a[col], a[pivot] = a[pivot], a[col]
            pv = a[col][col]
            a[col] = [v / pv for v in a[col]]
            for r in range(4):
                if r != col:
                    factor = a[r][col]
                    if factor != 0.0:
                        a[r] = [a[r][c] - factor * a[col][c] for c in range(8)]
        return Mat4((a[r][c] for r in range(4) for c in range(4, 8)))

    @staticmethod
    def trs(translation: Vec3, rotation: Quat, scale: Vec3) -> "Mat4":
        c0 = rotation * Vec3(scale.x, 0.0, 0.0)
        c1 = rotation * Vec3(0.0, scale.y, 0.0)
        c2 = rotation * Vec3(0.0, 0.0, scale.z)
        return Mat4((
            c0.x, c1.x, c2.x, translation.x,
            c0.y, c1.y, c2.y, translation.y,
            c0.z, c1.z, c2.z, translation.z,
            0.0, 0.0, 0.0, 1.0,
        ))


Mat4.identity = Mat4()


class TrTransform:
    """Port of Assets/Scripts/Util/TrTransform.cs."""

    __slots__ = ("translation", "rotation", "scale")

    def __init__(self, translation: Vec3 = Vec3.zero, rotation: Quat = Quat.identity, scale: float = 1.0):
        self.translation = translation
        self.rotation = rotation
        self.scale = float(scale)

    def __repr__(self) -> str:
        return f"TrTransform(T={self.translation!r}, R={self.rotation!r}, S={self.scale!r})"

    @staticmethod
    def T(t: Vec3) -> "TrTransform":
        return TrTransform(t, Quat.identity, 1.0)

    @staticmethod
    def R(r_or_angle, axis: Optional[Vec3] = None) -> "TrTransform":
        if isinstance(r_or_angle, Quat):
            return TrTransform(Vec3.zero, r_or_angle, 1.0)
        if axis is None:
            raise ValueError("TrTransform.R(angle, axis) requires axis")
        return TrTransform(Vec3.zero, Quat.angle_axis(r_or_angle, axis), 1.0)

    @staticmethod
    def S(s: float) -> "TrTransform":
        return TrTransform(Vec3.zero, Quat.identity, s)

    @staticmethod
    def TR(t: Vec3, r: Quat) -> "TrTransform":
        return TrTransform(t, r, 1.0)

    @staticmethod
    def TRS(t: Vec3, r: Quat, scale: float) -> "TrTransform":
        return TrTransform(t, r, scale)

    @staticmethod
    def from_matrix4x4(m: Mat4) -> "TrTransform":
        translation, rotation, scale = decompose_matrix4x4(m)
        return TrTransform(translation, rotation, scale)

    @staticmethod
    def inv_mul(a: "TrTransform", b: "TrTransform") -> "TrTransform":
        a_invrot = a.rotation.true_inverse()
        return TrTransform(
            a_invrot * ((b.translation - a.translation) / a.scale),
            a_invrot * b.rotation,
            b.scale / a.scale,
        )

    # Alias matching C# method name.
    InvMul = inv_mul

    @staticmethod
    def lerp(a: "TrTransform", b: "TrTransform", t: float) -> "TrTransform":
        return TrTransform(
            Vec3.lerp(a.translation, b.translation, t),
            Quat.slerp(a.rotation, b.rotation, t),
            math.exp(lerp(math.log(a.scale), math.log(b.scale), t)),
        )

    Lerp = lerp

    def __mul__(self, other):
        if not isinstance(self, TrTransform):
            return NotImplemented
        if isinstance(other, TrTransform):
            return TrTransform(
                self.rotation * (self.scale * other.translation) + self.translation,
                self.rotation * other.rotation,
                self.scale * other.scale,
            )
        if isinstance(other, Vec3):
            return self.multiply_point(other)
        return NotImplemented

    def multiply_point(self, p: Vec3) -> Vec3:
        return self.translation + self.rotation * (self.scale * p)

    MultiplyPoint = multiply_point

    def multiply_vector(self, v: Vec3) -> Vec3:
        return self.rotation * (self.scale * v)

    MultiplyVector = multiply_vector

    def multiply_bivector(self, v: Vec3) -> Vec3:
        return self.rotation * ((self.scale * self.scale) * v)

    MultiplyBivector = multiply_bivector

    def multiply_normal(self, v: Vec3) -> Vec3:
        return self.rotation * v

    MultiplyNormal = multiply_normal

    @property
    def inverse(self) -> "TrTransform":
        rinv = self.rotation.true_inverse()
        inv_scale = 1.0 / self.scale
        return TrTransform((rinv * self.translation) * (-inv_scale), rinv, inv_scale)

    @property
    def forward(self) -> Vec3:
        return self.rotation * Vec3.forward

    @property
    def up(self) -> Vec3:
        return self.rotation * Vec3.up

    @property
    def right(self) -> Vec3:
        return self.rotation * Vec3.right

    def is_finite(self) -> bool:
        vals = (
            self.translation.x, self.translation.y, self.translation.z,
            self.rotation.x, self.rotation.y, self.rotation.z, self.rotation.w,
            self.scale,
        )
        return all(math.isfinite(v) for v in vals)

    IsFinite = is_finite

    def to_matrix4x4(self) -> Mat4:
        return Mat4.trs(self.translation, self.rotation, Vec3(self.scale, self.scale, self.scale))

    ToMatrix4x4 = to_matrix4x4

    def transform_by(self, rhs: "TrTransform") -> "TrTransform":
        similar = rhs.rotation * self.rotation * rhs.rotation.true_inverse()
        ret_trans = (
            similar * (-self.scale * rhs.translation)
            + rhs.rotation * (rhs.scale * self.translation)
            + rhs.translation
        )
        return TrTransform(ret_trans, similar, self.scale)

    TransformBy = transform_by

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, TrTransform):
            return NotImplemented
        return (
            self.translation.x == o.translation.x
            and self.translation.y == o.translation.y
            and self.translation.z == o.translation.z
            and self.rotation.x == o.rotation.x
            and self.rotation.y == o.rotation.y
            and self.rotation.z == o.rotation.z
            and self.rotation.w == o.rotation.w
            and self.scale == o.scale
        )

    def __ne__(self, o: object) -> bool:
        eq = self.__eq__(o)
        if eq is NotImplemented:
            return NotImplemented
        return not eq

    @staticmethod
    def approximately(lhs: "TrTransform", rhs: "TrTransform") -> bool:
        return (
            lhs.translation == rhs.translation
            and lhs.rotation == rhs.rotation
            and approximately(lhs.scale, rhs.scale)
        )

    Approximately = approximately

    def __hash__(self):
        return hash((self.translation, self.rotation, self.scale))


_set_class_const(TrTransform, "identity", TrTransform(Vec3.zero, Quat.identity, 1.0))


def decompose_matrix4x4(m: Mat4):
    """Port of MathUtils.DecomposeMatrix4x4."""
    translation = m.get_column(3)
    fwd = m.get_column(2)
    up = m.get_column(1)
    # Triple product determines handedness / mirroring.
    c1v = Vec3(up.x, up.y, up.z)
    c2v = Vec3(fwd.x, fwd.y, fwd.z)
    dot0 = Vec3.dot(
        Vec3(m.get_column(0).x, m.get_column(0).y, m.get_column(0).z),
        Vec3.cross(c1v, c2v),
    )
    scale_sign = sign(dot0)
    fwd_v = Vec3(fwd.x, fwd.y, fwd.z) * scale_sign
    up_v = Vec3(up.x, up.y, up.z) * scale_sign
    rotation = Quat.look_rotation(fwd_v, up_v)
    x0 = m.m00
    x1 = m.m10
    x2 = m.m20
    uniform_scale = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2) * scale_sign
    return (
        Vec3(translation.x, translation.y, translation.z),
        rotation,
        uniform_scale,
    )


class Color:
    __slots__ = ("r", "g", "b", "a")

    def __init__(self, r: float = 0.0, g: float = 0.0, b: float = 0.0, a: float = 1.0):
        self.r = float(r)
        self.g = float(g)
        self.b = float(b)
        self.a = float(a)

    def __repr__(self) -> str:
        return f"Color({self.r!r}, {self.g!r}, {self.b!r}, {self.a!r})"

    def __iter__(self):
        yield self.r
        yield self.g
        yield self.b
        yield self.a

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Color):
            return NotImplemented
        return (self.r, self.g, self.b, self.a) == (o.r, o.g, o.b, o.a)

    def to_color32(self) -> "Color32":
        # Unity's Color -> Color32 implicit conversion truncates (byte) after
        # clamping the float channel to [0, 1] and scaling by 255.
        def conv(v: float) -> int:
            v = clamp01(v) * 255.0
            return int(clamp(v, 0.0, 255.0))

        return Color32(conv(self.r), conv(self.g), conv(self.b), conv(self.a))

    @staticmethod
    def lerp(a: "Color", b: "Color", t: float) -> "Color":
        t = clamp01(t)
        return Color(
            a.r + (b.r - a.r) * t,
            a.g + (b.g - a.g) * t,
            a.b + (b.b - a.b) * t,
            a.a + (b.a - a.a) * t,
        )


_set_class_const(Color, "white", Color(1.0, 1.0, 1.0, 1.0))
_set_class_const(Color, "black", Color(0.0, 0.0, 0.0, 1.0))
_set_class_const(Color, "blue", Color(0.0, 0.0, 1.0, 1.0))
_set_class_const(Color, "red", Color(1.0, 0.0, 0.0, 1.0))
_set_class_const(Color, "green", Color(0.0, 1.0, 0.0, 1.0))
_set_class_const(Color, "clear", Color(0.0, 0.0, 0.0, 0.0))


class Color32:
    __slots__ = ("r", "g", "b", "a")

    def __init__(self, r: int = 0, g: int = 0, b: int = 0, a: int = 255):
        r = int(r)
        g = int(g)
        b = int(b)
        a = int(a)
        self.r = 0 if r < 0 else (255 if r > 255 else r)
        self.g = 0 if g < 0 else (255 if g > 255 else g)
        self.b = 0 if b < 0 else (255 if b > 255 else b)
        self.a = 0 if a < 0 else (255 if a > 255 else a)

    def __repr__(self) -> str:
        return f"Color32({self.r}, {self.g}, {self.b}, {self.a})"

    def __iter__(self):
        yield self.r
        yield self.g
        yield self.b
        yield self.a

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Color32):
            return NotImplemented
        return (self.r, self.g, self.b, self.a) == (o.r, o.g, o.b, o.a)

    def __hash__(self):
        return hash((self.r, self.g, self.b, self.a))

    def to_color(self) -> Color:
        return Color(self.r / 255.0, self.g / 255.0, self.b / 255.0, self.a / 255.0)

    def with_alpha(self, a: int) -> "Color32":
        return Color32(self.r, self.g, self.b, a)

    @staticmethod
    def from_color(c: Color) -> "Color32":
        return c.to_color32()


_set_class_const(Color32, "white", Color32(255, 255, 255, 255))
_set_class_const(Color32, "black", Color32(0, 0, 0, 255))
_set_class_const(Color32, "blue", Color32(0, 0, 255, 255))
_set_class_const(Color32, "clear", Color32(0, 0, 0, 0))


class HSLColor:
    """Port of Assets/Scripts/HSLColor.cs."""

    HUE_MAX = 6.0
    __slots__ = ("h", "s", "l", "a")

    def __init__(self, H: float = 0.0, S: float = 0.0, L: float = 0.0, alpha: float = 1.0):
        h = math.fmod(H, self.HUE_MAX)
        if h < 0.0:
            h += self.HUE_MAX
        self.h = h
        self.s = float(S)
        self.l = float(L)
        self.a = float(alpha)

    def __repr__(self) -> str:
        return f"HSLColor({self.h!r}, {self.s!r}, {self.l!r}, {self.a!r})"

    @property
    def hue_degrees(self) -> float:
        return self.h * (360.0 / self.HUE_MAX)

    @hue_degrees.setter
    def hue_degrees(self, value: float):
        value = math.fmod((value * self.HUE_MAX) / 360.0, self.HUE_MAX)
        if value < 0.0:
            value += self.HUE_MAX
        self.h = value

    @property
    def hue01(self) -> float:
        return self.h * (1.0 / self.HUE_MAX)

    @hue01.setter
    def hue01(self, value: float):
        value = math.fmod(value * self.HUE_MAX, self.HUE_MAX)
        if value < 0.0:
            value += self.HUE_MAX
        self.h = value

    @staticmethod
    def from_color(color: Color) -> "HSLColor":
        r, g, b, a = color.r, color.g, color.b, color.a
        mn = min(r, g, b)
        if mn > 1.0:
            mn = 1.0
            r = min(r, mn)
            g = min(g, mn)
            b = min(b, mn)
            a = min(a, mn)
        mx = max(r, g, b)
        delta = mx - mn
        h = 0.0
        s = 0.0
        l = (mx + mn) * 0.5
        if delta != 0.0:
            if l < 0.5:
                s = delta / (mx + mn)
            else:
                s = delta / (2.0 - mx - mn)
            if r == mx:
                h = (g - b) / delta
            elif g == mx:
                h = 2.0 + (b - r) / delta
            elif b == mx:
                h = 4.0 + (r - g) / delta
        h *= HSLColor.HUE_MAX / 6.0
        return HSLColor(h, s, l, a)

    @staticmethod
    def from_color32(color: Color32) -> "HSLColor":
        return HSLColor.from_color(color.to_color())

    @staticmethod
    def _color_calc(c: float, t1: float, t2: float) -> float:
        if c < 0.0:
            c += 6.0
        elif c >= 6.0:
            c -= 6.0
        if c < 1.0:
            return t1 + (t2 - t1) * c
        if c < 3.0:
            return t2
        if c < 4.0:
            return t1 + (t2 - t1) * (4.0 - c)
        return t1

    def to_color(self) -> Color:
        if self.s == 0.0:
            return Color(self.l, self.l, self.l, self.a)
        if self.l < 0.5:
            t2 = self.l * (1.0 + self.s)
        else:
            t2 = (self.l + self.s) - (self.l * self.s)
        t1 = 2.0 * self.l - t2
        th = self.h * (6.0 / self.HUE_MAX)
        tr = th + 2.0
        tg = th
        tb = th - 2.0
        return Color(
            self._color_calc(tr, t1, t2),
            self._color_calc(tg, t1, t2),
            self._color_calc(tb, t1, t2),
            self.a,
        )

    def to_color32(self) -> Color32:
        return self.to_color().to_color32()

    def get_base_color(self) -> "HSLColor":
        return HSLColor(self.h, self.s, 0.5, self.a)

    @staticmethod
    def from_hsv(h: float, s: float, v: float, a: float = 1.0) -> "HSLColor":
        h = math.fmod(h, HSLColor.HUE_MAX)
        if h < 0.0:
            h += HSLColor.HUE_MAX
        hsl = HSLColor()
        hsl.a = a
        hsl.h = h
        hsl.l = v - 0.5 * s * v
        if hsl.l <= 0.5:
            hsl.s = s / (2.0 - s)
        else:
            if s == 0.0:
                hsl.s = 0.0
            else:
                vs = v * s
                vinv = 1.0 - v
                hsl.s = vs / (2.0 * vinv + vs)
        return hsl

    def to_hsv(self):
        out_h = self.h
        if self.l <= 0.5:
            out_v = self.l + self.s * self.l
            out_s = 2.0 * self.s / (1.0 + self.s)
        else:
            slinv = self.s * (1.0 - self.l)
            out_v = self.l + slinv
            out_s = 2.0 * slinv / (self.l + slinv)
        return out_h, out_s, out_v
