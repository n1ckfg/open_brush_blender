"""Port of Assets/Scripts/Brushes/BaseBrushScript.cs."""

from __future__ import annotations

import math
import struct
from typing import Any, List, Optional, Sequence, Tuple

from ..math3d import (
    Color,
    Color32,
    Quat,
    TrTransform,
    Vec2,
    Vec3,
    Vec4,
    clamp01,
    lerp,
)
from ..rng import StatelessRng

# Constants from Assets/Scripts/App.cs
METERS_TO_UNITS = 10.0
UNITS_TO_METERS = 0.1


try:
    import cython
    _CYTHON_COMPILED = cython.compiled
except ImportError:
    _CYTHON_COMPILED = False

try:
    from .._cy_accel import (
        compute_surface_frame_new_cy as _compute_surface_frame_new_cy,
        compute_tangent_space_for_quads_cy as _compute_tangent_space_for_quads_cy,
        mirror_quad_face_cy as _mirror_quad_face_cy,
        mirror_tangents_cy as _mirror_tangents_cy,
    )
except ImportError:
    _compute_surface_frame_new_cy = None
    _compute_tangent_space_for_quads_cy = None
    _mirror_quad_face_cy = None
    _mirror_tangents_cy = None

_F32_STRUCT = struct.Struct("<f")
_pack_f32 = _F32_STRUCT.pack
_unpack_f32 = _F32_STRUCT.unpack
_D_STRUCT = struct.Struct("<d")
_pack_d = _D_STRUCT.pack
_unpack_d = _D_STRUCT.unpack
_Q_STRUCT = struct.Struct("<q")
_pack_q = _Q_STRUCT.pack
_unpack_q = _Q_STRUCT.unpack


def _f32(x: float) -> float:
    if _CYTHON_COMPILED:
        return _c_f32(x)
    return _unpack_f32(_pack_f32(x))[0]


def _ieee_inv(x: float) -> float:
    if x == 0.0:
        return math.copysign(math.inf, x)
    return 1.0 / x


def _ensure_color32(color: Any) -> Color32:
    if isinstance(color, Color32):
        return Color32(color.r, color.g, color.b, color.a)
    if isinstance(color, Color):
        return color.to_color32()
    if isinstance(color, (tuple, list)) and len(color) == 4:
        return Color(*[float(x) for x in color]).to_color32()
    raise TypeError(f"Cannot convert {color!r} to Color32")


class BaseBrushScript:
    """Base class for brush stroke generators.

    The Unity GameObject/Transform/Renderer plumbing is omitted; geometry and
    state live directly on the Python object.  Coordinates follow the C# code:
    ``m_LastSpawnXf`` is the pointer transform in parent-local (canvas) space.
    """

    kPreviewDuration = 0.2

    def __init__(self, b_can_batch: bool = False):
        self.m_bCanBatch = b_can_batch
        self.m_Desc = None
        self.m_EnableBackfaces = False
        self.m_PreviewMode = False
        self.m_IsLoading = False
        self.m_Color = Color32(0, 0, 0, 0)
        self.m_LastSpawnXf = TrTransform.identity
        self.m_BaseSize_PS = 0.0
        self.m_rng = StatelessRng(0)
        self.m_Stroke = None

    # ------------------------------------------------------------------
    # Construction matching BaseBrushScript.Create
    # ------------------------------------------------------------------
    @classmethod
    def Create(
        cls,
        parent: Any,
        xfInParentSpace: TrTransform,
        desc: Any,
        color: Any,
        size_PS: float,
    ) -> "BaseBrushScript":
        # Imported lazily to avoid a circular import with brushes/__init__.py.
        from . import create_brush_for_descriptor

        return create_brush_for_descriptor(
            xfInParentSpace, desc, color, size_PS, parent=parent
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def m_LastSpawnPos(self) -> Vec3:
        return self.m_LastSpawnXf.translation

    @property
    def last_spawn_pos(self) -> Vec3:
        return self.m_LastSpawnXf.translation

    @property
    def StrokeScale(self) -> float:
        return self.m_LastSpawnXf.scale

    stroke_scale = StrokeScale

    @property
    def LOCAL_TO_POINTER(self) -> float:
        return 1.0 / self.m_LastSpawnXf.scale

    local_to_pointer = LOCAL_TO_POINTER

    @property
    def POINTER_TO_LOCAL(self) -> float:
        return self.m_LastSpawnXf.scale

    pointer_to_local = POINTER_TO_LOCAL

    @property
    def BaseSize_PS(self) -> float:
        return self.m_BaseSize_PS

    @BaseSize_PS.setter
    def BaseSize_PS(self, value: float):
        self.m_BaseSize_PS = float(value)

    @property
    def BaseSize_LS(self) -> float:
        return self.m_BaseSize_PS * self.POINTER_TO_LOCAL

    @property
    def Descriptor(self):
        return self.m_Desc

    @property
    def CurrentColor(self) -> Color32:
        return self.m_Color

    @property
    def RandomSeed(self) -> int:
        return self.m_rng.seed

    @RandomSeed.setter
    def RandomSeed(self, value: int):
        self.m_rng = StatelessRng(value)

    @property
    def Stroke(self):
        return self.m_Stroke

    @Stroke.setter
    def Stroke(self, value):
        self.m_Stroke = value

    # ------------------------------------------------------------------
    # Initialization / update
    # ------------------------------------------------------------------
    def SetIsLoading(self):
        self.m_IsLoading = True

    set_is_loading = SetIsLoading

    def SetPreviewMode(self):
        self.m_PreviewMode = True

    set_preview_mode = SetPreviewMode

    def UpdatePosition_LS(self, xf: TrTransform, fPressure: float) -> bool:
        if self.IsOutOfVerts():
            return False
        ret = self.UpdatePositionImpl(xf.translation, xf.rotation, fPressure)
        if ret:
            self.m_LastSpawnXf = xf
        return ret

    update_position_ls = UpdatePosition_LS

    def SetPreviewProperties(self, rColor: Any, fSize: float):
        self.m_Color = _ensure_color32(rColor)
        self.m_BaseSize_PS = float(fSize)

    def DestroyMesh(self):
        # No native mesh resource to destroy in the Python port.
        self.mesh_data = None

    # ------------------------------------------------------------------
    # Overridable API
    # ------------------------------------------------------------------
    def InitBrush(self, desc: Any, localPointerXf: TrTransform):
        self.m_Desc = desc
        self.m_EnableBackfaces = bool(desc.m_RenderBackfaces)
        # The Unity version calls MathUtils.RandomInt(); replay always
        # overwrites this via RandomSeed.  Use a deterministic default.
        self.m_rng = StatelessRng(0)
        self.m_LastSpawnXf = localPointerXf

    init_brush = InitBrush

    def ResetBrushForPreview(self, localPointerXf: TrTransform):
        self.m_LastSpawnXf = localPointerXf

    reset_brush_for_preview = ResetBrushForPreview

    def GetVertexLayout(self, desc: Any):
        raise NotImplementedError

    get_vertex_layout = GetVertexLayout

    def ApplyChangesToVisuals(self):
        pass

    apply_changes_to_visuals = ApplyChangesToVisuals

    def HideBrush(self, bHide: bool):
        self.m_Hidden = bool(bHide)

    def GetNumUsedVerts(self) -> int:
        raise NotImplementedError

    get_num_used_verts = GetNumUsedVerts

    def GetSpawnInterval(self, pressure01: float) -> float:
        raise NotImplementedError

    get_spawn_interval = GetSpawnInterval

    def AlwaysRebuildPreviewBrush(self) -> bool:
        return False

    def DecayBrush(self):
        pass

    def NeedsStraightEdgeProxy(self) -> bool:
        return False

    def UpdatePositionImpl(self, vPos: Vec3, ori: Quat, fPressure: float) -> bool:
        raise NotImplementedError

    def IsOutOfVerts(self) -> bool:
        return False

    is_out_of_verts = IsOutOfVerts

    def ShouldCurrentLineEnd(self) -> bool:
        return self.IsOutOfVerts()

    def ShouldDiscard(self) -> bool:
        return False

    should_discard = ShouldDiscard

    def FinalizeSolitaryBrush(self):
        raise NotImplementedError

    finalize_solitary_brush = FinalizeSolitaryBrush

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------
    def PressuredSize(self, pressure01: float) -> float:
        multiplier = lerp(self.m_Desc.PressureSizeMin(self.m_PreviewMode), 1.0, pressure01)
        return self.m_BaseSize_PS * self.POINTER_TO_LOCAL * multiplier

    pressured_size = PressuredSize

    def PressuredRandomSize(self, pressure01: float, salt: int) -> float:
        randomness = 1.0 + self.m_rng.In01(salt) * self.m_Desc.m_SizeVariance
        return self.PressuredSize(pressure01) * randomness

    pressured_random_size = PressuredRandomSize

    def PressuredOpacity(self, pressure01: float) -> float:
        r = self.m_Desc.m_PressureOpacityRange
        multiplier = lerp(r.x, r.y, pressure01)
        return clamp01(self.m_Desc.m_Opacity * multiplier)

    pressured_opacity = PressuredOpacity

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------
    @staticmethod
    def InDirectionOf(desired: Vec3, v: Vec3) -> Vec3:
        return v if Vec3.dot(v, desired) >= 0 else -v

    @staticmethod
    def ComputeSurfaceFrameNew(
        vPreferredR: Vec3, nMove: Vec3, ori: Quat
    ) -> Tuple[Vec3, Vec3]:
        if _compute_surface_frame_new_cy is not None:
            return _compute_surface_frame_new_cy(vPreferredR, nMove, ori)
        nPointerF = ori * Vec3.forward
        nPointerU = ori * Vec3.up

        vRight1 = BaseBrushScript.InDirectionOf(
            vPreferredR, Vec3.cross(nPointerF, nMove)
        )
        vRight2 = BaseBrushScript.InDirectionOf(
            vPreferredR, Vec3.cross(nPointerU, nMove)
        )
        vRight2 = vRight2 * abs(Vec3.dot(nPointerF, nMove))

        nRight = (vRight1 + vRight2).normalized
        nNormal = Vec3.cross(nMove, nRight)
        return nRight, nNormal

    compute_surface_frame_new = ComputeSurfaceFrameNew

    @staticmethod
    def _SetExponent(x: float, exp: int) -> float:
        exp_mask = ((1 << 11) - 1) << 52
        exp_bits = ((exp + 1023) << 52) & exp_mask
        bits = _unpack_q(_pack_d(x))[0]
        bits = (bits & ~exp_mask) | exp_bits
        return _unpack_d(_pack_q(bits))[0]

    @staticmethod
    def HashFloat01(f: float) -> float:
        k = 0.6180339887498949
        val = k * _f32(f)
        val = abs(math.fmod(BaseBrushScript._SetExponent(val, 23), 1.0))
        return _f32(val)

    hash_float01 = HashFloat01

    @staticmethod
    def MirrorQuadFace(array: List[Any], index: int):
        if _mirror_quad_face_cy is not None:
            _mirror_quad_face_cy(array, index)
            return
        dst = index + 6
        array[dst] = array[index]
        array[dst + 1] = array[index + 2]
        array[dst + 2] = array[index + 1]
        array[dst + 3] = array[index + 3]
        array[dst + 4] = array[index + 5]
        array[dst + 5] = array[index + 4]

    mirror_quad_face = MirrorQuadFace

    @staticmethod
    def MirrorTangents(array: List[Vec4], index: int):
        if _mirror_tangents_cy is not None:
            _mirror_tangents_cy(array, index)
            return
        BaseBrushScript.MirrorQuadFace(array, index)
        dst = index + 6
        for i in range(6):
            t = array[dst + i]
            array[dst + i] = Vec4(t.x, t.y, t.z, -t.w)

    mirror_tangents = MirrorTangents

    @staticmethod
    def CreateDuplicateQuad(
        aVertArray: List[Vec3],
        aNormArray: List[Vec3],
        iQuadIndex: int,
        vQuadNormal: Vec3,
    ):
        iPrevVertIndex = (iQuadIndex - 1) * 6
        iCurrVertIndex = iQuadIndex * 6
        BaseBrushScript.MirrorQuadFace(aVertArray, iPrevVertIndex)
        for i in range(6):
            aNormArray[iCurrVertIndex + i] = -vQuadNormal

    create_duplicate_quad = CreateDuplicateQuad

    @staticmethod
    def ComputeTangentSpaceForQuads(
        aVertices: Sequence[Vec3],
        aUVs: Sequence[Vec2],
        aNormals: Sequence[Vec3],
        aTangents: List[Vec4],
        stride: int,
        iVert0: int,
        iVert1: int,
        iStart: Optional[int] = None,
    ):
        """Tangents for quads ``iVert0 .. iVert1`` (vertex indices, one quad per ``stride``).

        ``iStart`` resumes the loop part-way: quads before it are assumed to
        hold the tangents a full pass would give them, so the result equals a
        full pass while their inputs are unchanged.
        """
        if _compute_tangent_space_for_quads_cy is not None:
            _compute_tangent_space_for_quads_cy(
                aVertices,
                aUVs,
                aNormals,
                aTangents,
                stride,
                iVert0,
                iVert1,
                iVert0 if iStart is None else iStart,
            )
            return
        # See http://www.terathon.com/code/tangent.html
        for iCur in range(iVert0 if iStart is None else iStart, iVert1, stride):
            n023 = aNormals[iCur]
            n145 = aNormals[iCur + 1]

            iPrev = iCur - stride
            bHavePreviousQuad = iPrev >= iVert0
            bHaveNextQuad = (iCur + stride) < iVert1

            if bHavePreviousQuad:
                vS_012 = BaseBrushScript.ComputeS(aVertices, aUVs, iCur)
                w = aTangents[iPrev].w
            else:
                vS_012, vT_012 = BaseBrushScript.ComputeST(
                    aVertices, aUVs, iCur
                )
                w = (
                    -1.0
                    if Vec3.dot(Vec3.cross(n023, vS_012), vT_012) < 0.0
                    else 1.0
                )
            vS_345 = vS_012

            # Trailing edge: 0, 2, 3 (and previous quad's 1, 4, 5)
            t02 = vS_012 - Vec3.dot(vS_012, n023) * n023
            t3 = vS_345 - Vec3.dot(vS_345, n023) * n023
            tmp = (t02 + t3).normalized
            aTangents[iCur + 2] = Vec4(tmp.x, tmp.y, tmp.z, w)
            aTangents[iCur + 3] = aTangents[iCur + 2]
            t02n = t02.normalized
            aTangents[iCur] = Vec4(t02n.x, t02n.y, t02n.z, w)
            if bHavePreviousQuad:
                aTangents[iPrev + 1] = aTangents[iCur]
                aTangents[iPrev + 4] = aTangents[iCur]
                aTangents[iPrev + 5] = aTangents[iCur + 2]

            # Leading edge: 1, 4, 5
            if not bHaveNextQuad:
                t1 = vS_012 - Vec3.dot(vS_012, n145) * n145
                t45 = vS_345 - Vec3.dot(vS_345, n145) * n145
                tmp = (t1 + t45).normalized
                aTangents[iCur + 1] = Vec4(tmp.x, tmp.y, tmp.z, w)
                aTangents[iCur + 4] = aTangents[iCur + 1]
                t45n = t45.normalized
                aTangents[iCur + 5] = Vec4(t45n.x, t45n.y, t45n.z, w)

    compute_tangent_space_for_quads = ComputeTangentSpaceForQuads

    @staticmethod
    def ComputeST(
        aVert: Sequence[Vec3],
        aUV: Sequence[Vec2],
        iBaseVert: int,
        iv0: Optional[int] = None,
        iv1: Optional[int] = None,
        iv2: Optional[int] = None,
    ) -> Tuple[Vec3, Vec3]:
        if iv0 is None and iv1 is None and iv2 is None:
            i0, i1, i2 = iBaseVert, iBaseVert + 1, iBaseVert + 2
        else:
            # Explicit-index overload from BaseBrushScript.cs: indices are
            # relative to iBaseVert.
            i0 = iBaseVert + int(iv0)
            i1 = iBaseVert + int(iv1)
            i2 = iBaseVert + int(iv2)
        v1 = aVert[i0]
        v2 = aVert[i1]
        v3 = aVert[i2]

        w1 = aUV[i0]
        w2 = aUV[i1]
        w3 = aUV[i2]

        x1 = v2.x - v1.x
        x2 = v3.x - v1.x
        y1 = v2.y - v1.y
        y2 = v3.y - v1.y
        z1 = v2.z - v1.z
        z2 = v3.z - v1.z

        s1 = w2.x - w1.x
        s2 = w3.x - w1.x
        t1 = w2.y - w1.y
        t2 = w3.y - w1.y

        r = _ieee_inv(s1 * t2 - s2 * t1)
        vS = Vec3(
            r * (t2 * x1 - t1 * x2),
            r * (t2 * y1 - t1 * y2),
            r * (t2 * z1 - t1 * z2),
        )
        vT = Vec3(
            r * (s1 * x2 - s2 * x1),
            r * (s1 * y2 - s2 * y1),
            r * (s1 * z2 - s2 * z1),
        )
        return vS, vT

    compute_st = ComputeST

    @staticmethod
    def ComputeS(
        aVert: Sequence[Vec3], aUV: Sequence[Vec2], iBaseVert: int
    ) -> Vec3:
        v1 = aVert[iBaseVert]
        v2 = aVert[iBaseVert + 1]
        v3 = aVert[iBaseVert + 2]

        w1 = aUV[iBaseVert]
        w2 = aUV[iBaseVert + 1]
        w3 = aUV[iBaseVert + 2]

        x1 = v2.x - v1.x
        x2 = v3.x - v1.x
        y1 = v2.y - v1.y
        y2 = v3.y - v1.y
        z1 = v2.z - v1.z
        z2 = v3.z - v1.z

        s1 = w2.x - w1.x
        s2 = w3.x - w1.x
        t1 = w2.y - w1.y
        t2 = w3.y - w1.y

        r = _ieee_inv(s1 * t2 - s2 * t1)
        return Vec3(
            r * (t2 * x1 - t1 * x2),
            r * (t2 * y1 - t1 * y2),
            r * (t2 * z1 - t1 * z2),
        )

    compute_s = ComputeS
