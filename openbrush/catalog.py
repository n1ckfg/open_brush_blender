"""Brush catalog loader for the extracted Open Brush asset data.

The heavy lifting (parsing Unity YAML, resolving GUIDs, copying textures) lives
in ``tools/extract_assets.py``.  This module loads ``data/catalog.json`` and
exposes :class:`BrushDescriptor` objects with the same field names and helper
properties as ``Assets/Scripts/Brushes/BrushDescriptor.cs``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .math3d import Vec2

_PACKAGE_DIR = Path(__file__).resolve().parent
_DEFAULT_DATA_DIR = _PACKAGE_DIR.parents[1] / "data"


def data_dir() -> Path:
    """Return the extracted data directory (override with OPENBRUSH_DATA_DIR)."""
    override = os.environ.get("OPENBRUSH_DATA_DIR")
    if override:
        return Path(override)
    # Also support running from an installed package where data/ was placed
    # alongside the package.
    local = _PACKAGE_DIR / "data"
    if (local / "catalog.json").is_file():
        return local
    return _DEFAULT_DATA_DIR


def _vec2(value: Any, default: Vec2) -> Vec2:
    if isinstance(value, Vec2):
        return value
    if isinstance(value, dict):
        return Vec2(float(value.get("x", default.x)), float(value.get("y", default.y)))
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return Vec2(float(value[0]), float(value[1]))
    return Vec2(default.x, default.y)


class BrushDescriptor:
    """Read-only view over a catalog entry, mirroring BrushDescriptor.cs.

    Unity's serialized ``m_Foo`` fields are available as attributes as well as
    the Pythonic aliases (``durable_name``, ``brush_guid``, ...).
    """

    # Defaults from BrushDescriptor.cs for fields missing in older assets.
    _DEFAULTS: Dict[str, Any] = {
        "m_TextureAtlasV": 1,
        "m_TileRate": 1.0,
        "m_BrushSizeRange": Vec2(0.0, 0.0),
        "m_PressureSizeRange": Vec2(0.1, 1.0),
        "m_SizeVariance": 0.0,
        "m_PreviewPressureSizeMin": 0.001,
        "m_Opacity": 1.0,
        "m_PressureOpacityRange": Vec2(1.0, 1.0),
        "m_ColorLuminanceMin": 0.0,
        "m_ColorSaturationMax": 1.0,
        "m_ParticleSpeed": 0.0,
        "m_ParticleRate": 0.0,
        "m_ParticleInitialRotationRange": 0.0,
        "m_RandomizeAlpha": False,
        "m_SprayRateMultiplier": 1.0,
        "m_RotationVariance": 0.0,
        "m_PositionVariance": 0.0,
        "m_SizeRatio": Vec2(1.0, 1.0),
        "m_M11Compatibility": False,
        "m_SolidMinLengthMeters_PS": 0.002,
        "m_TubeStoreRadiusInTexcoord0Z": False,
        "m_RenderBackfaces": False,
        "m_BackIsInvisible": False,
        "m_BackfaceHueShift": 0.0,
        "m_BoundsPadding": 0.0,
        "m_BlendMode": 0,
        "m_EmissiveFactor": 0.0,
        "m_Nondeterministic": False,
        "m_LooksIdentical": False,
        "m_HiddenInGui": False,
        # Brush-script serialized tuning fields (Flat/Thick/Tube GeometryBrush
        # subclasses); prefab extraction overlays per-prefab values.
        "m_CapAspect": 0.8,
        "m_PointsInClosedCircle": 8,
        "m_EndCaps": True,
        "m_HardEdges": False,
        "m_uvStyle": 0,
        "m_ShapeModifier": 0,
        "m_TaperScalar": 1.0,
        "m_PetalDisplacementAmt": 0.5,
        "m_PetalDisplacementExp": 3.0,
        "m_BreakAngleMultiplier": 2.0,
        "m_bOffsetInTexcoord1": False,
        "m_TextureEdgeChop": 0.1,
        # Hull / ConcaveHull / Environment / Square3DPrint prefab script fields.
        "m_Faceted": False,
        "m_TrackInterior": False,
        "m_KnotConversion": 0,
        "m_Simplification_PS": 0.0,
        "m_SimplifyMode": 0,
        "m_KnotsInHull": 1,
        "m_UvSetCount": 0,
        "m_debugShowSurfaceOrientation": False,
    }

    def __init__(self, raw: Dict[str, Any]):
        # Keep a shallow copy so callers cannot mutate the cached source JSON.
        self.raw: Dict[str, Any] = dict(raw)
        self.asset_guid: Optional[str] = raw.get("asset_guid")
        self.brush_guid: Optional[str] = raw.get("brush_guid")
        self.durable_name: str = raw.get("durable_name", "") or ""
        self.asset_path: Optional[str] = raw.get("asset_path")
        self.prefab_guid: Optional[str] = raw.get("prefab_guid")
        self.prefab_path: Optional[str] = raw.get("prefab_path")
        self.prefab_class: Optional[str] = raw.get("prefab_class")
        self.prefab_script_path: Optional[str] = raw.get("prefab_script_path")
        self.material_guid: Optional[str] = raw.get("material_guid")
        self.material_path: Optional[str] = raw.get("material_path")
        self.shader_name: Optional[str] = raw.get("shader_name")
        self.shader_path: Optional[str] = raw.get("shader_path")
        self.tags: List[str] = list(raw.get("tags") or [])
        self.hidden_in_gui: bool = bool(raw.get("hidden_in_gui", False))
        self.in_manifest: bool = bool(raw.get("in_manifest", False))
        self.supersedes: Optional[str] = raw.get("supersedes")
        self.superseded_by: Optional[str] = raw.get("superseded_by")
        self.description: str = raw.get("description") or self.durable_name
        self.store_width_in_texcoord0z: bool = bool(
            raw.get("store_width_in_texcoord0z", False)
        )
        # Prefab-serialized tuning field exposed under its Unity name too.
        self.m_StoreWidthInTexcoord0Z: bool = self.store_width_in_texcoord0z

        # Normalize all known Vector2 fields.
        _vec2_keys = (
            "m_BrushSizeRange",
            "m_PressureSizeRange",
            "m_PressureOpacityRange",
            "m_SizeRatio",
        )
        for key in _vec2_keys:
            default = self._DEFAULTS[key]
            setattr(self, key, _vec2(raw.get(key, default), default))

        # Populate remaining default fields directly to avoid __getattr__ in hot loops.
        for key, default in self._DEFAULTS.items():
            if key in _vec2_keys:
                continue
            setattr(self, key, raw[key] if key in raw else default)

        # Unity identity aliases used by brush code.
        self.m_Guid = self.brush_guid
        self.m_DurableName = self.durable_name
        self.m_Name = raw.get("m_Name", self.durable_name)
        self.m_HiddenInGui = self.hidden_in_gui
        self.m_SupersededBy = self.superseded_by

    def __getattr__(self, name: str) -> Any:
        # Only called when normal attribute lookup failed.
        raw = self.__dict__.get("raw")
        if raw is not None:
            if name in raw:
                return raw[name]
            # Allow Pythonic access without the leading m_ for tuning fields.
            alt = "m_" + name
            if alt in raw:
                return raw[alt]
            if name in self._DEFAULTS:
                default = self._DEFAULTS[name]
                if isinstance(default, Vec2):
                    return Vec2(default.x, default.y)
                return default
        if name in self._DEFAULTS:
            default = self._DEFAULTS[name]
            if isinstance(default, Vec2):
                return Vec2(default.x, default.y)
            return default
        raise AttributeError(name)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self.raw:
            return self.raw[key]
        try:
            return getattr(self, key)
        except AttributeError:
            return default

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.raw)

    # BrushDescriptor.cs helpers -------------------------------------------
    def PressureSizeMin(self, preview_mode: bool) -> float:
        if preview_mode:
            return float(self.m_PreviewPressureSizeMin)
        return float(self.m_PressureSizeRange.x)

    pressure_size_min = PressureSizeMin

    @property
    def Description(self) -> str:
        return self.description

    @property
    def Material(self):
        # Materials are represented in data/materials.json, not instantiated here.
        return self.material_guid

    @property
    def m_Material(self):
        return self.material_guid

    @property
    def m_BrushPrefab(self):
        return self.prefab_guid

    def __repr__(self) -> str:
        return (
            f"BrushDescriptor<{self.brush_guid} {self.durable_name!r} "
            f"{self.prefab_class}>"
        )


def load_catalog(directory: Optional[str | os.PathLike] = None) -> List[BrushDescriptor]:
    path = Path(directory) if directory is not None else data_dir()
    catalog_path = path / "catalog.json" if path.is_dir() else path
    with open(catalog_path, "r", encoding="utf-8") as f:
        raw_entries = json.load(f)
    return [BrushDescriptor(entry) for entry in raw_entries]


def load_materials(directory: Optional[str | os.PathLike] = None) -> Dict[str, Any]:
    path = Path(directory) if directory is not None else data_dir()
    materials_path = path / "materials.json" if path.is_dir() else path
    with open(materials_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_shaders(directory: Optional[str | os.PathLike] = None) -> Dict[str, Any]:
    path = Path(directory) if directory is not None else data_dir()
    shaders_path = path / "shaders.json" if path.is_dir() else path
    with open(shaders_path, "r", encoding="utf-8") as f:
        return json.load(f)


class BrushCatalog:
    """Port of Assets/Scripts/BrushCatalog.cs (static catalog facade)."""

    m_GuidToBrush: Dict[str, BrushDescriptor] = {}
    m_GuiBrushList: List[BrushDescriptor] = []
    m_Brushes: List[BrushDescriptor] = []
    _initialized: bool = False

    @classmethod
    def init(cls, brushes: Optional[Iterable[BrushDescriptor]] = None) -> None:
        if brushes is None:
            descriptors = load_catalog()
        else:
            descriptors = list(brushes)
        cls.m_Brushes = descriptors
        cls.m_GuidToBrush = {}
        cls.m_GuiBrushList = []
        for brush in descriptors:
            guid = (brush.brush_guid or "").lower()
            if guid in cls.m_GuidToBrush and cls.m_GuidToBrush[guid] is not brush:
                continue
            cls.m_GuidToBrush[guid] = brush
        for brush in descriptors:
            if not brush.hidden_in_gui:
                cls.m_GuiBrushList.append(brush)
        cls._initialized = True

    @classmethod
    def _ensure_init(cls) -> None:
        if not cls._initialized:
            cls.init()

    @classmethod
    def get_brush(cls, guid: Optional[str]) -> Optional[BrushDescriptor]:
        cls._ensure_init()
        if guid is None:
            return None
        key = str(guid).lower()
        return cls.m_GuidToBrush.get(key)

    GetBrush = get_brush

    @classmethod
    def get_brush_by_name(cls, durable_name: str) -> Optional[BrushDescriptor]:
        cls._ensure_init()
        for brush in cls.m_Brushes:
            if brush.durable_name == durable_name and not brush.hidden_in_gui:
                return brush
        for brush in cls.m_Brushes:
            if brush.durable_name == durable_name:
                return brush
        return None

    @classmethod
    def all_brushes(cls) -> List[BrushDescriptor]:
        cls._ensure_init()
        return list(cls.m_Brushes)

    @classmethod
    def gui_brushes(cls) -> List[BrushDescriptor]:
        cls._ensure_init()
        return list(cls.m_GuiBrushList)

    @classmethod
    def manifest_brushes(cls) -> List[BrushDescriptor]:
        """Descriptors that came from the manifest (including compat-only)."""
        cls._ensure_init()
        return [b for b in cls.m_Brushes if b.in_manifest]

    @classmethod
    def reset(cls) -> None:
        cls.m_GuidToBrush = {}
        cls.m_GuiBrushList = []
        cls.m_Brushes = []
        cls._initialized = False


# Convenience module-level functions.
def get_brush(guid: Optional[str]) -> Optional[BrushDescriptor]:
    return BrushCatalog.get_brush(guid)


def all_brushes() -> List[BrushDescriptor]:
    return BrushCatalog.all_brushes()


def gui_brushes() -> List[BrushDescriptor]:
    return BrushCatalog.gui_brushes()


__all__ = [
    "BrushDescriptor",
    "BrushCatalog",
    "load_catalog",
    "load_materials",
    "load_shaders",
    "get_brush",
    "all_brushes",
    "gui_brushes",
    "data_dir",
]
