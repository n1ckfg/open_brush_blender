# Architecture

**Open Brush Render Engine for Blender** renders meshes, curves, and Grease
Pencil objects using the deterministic stroke geometry generator and WGSL
shader library from
[open-brush-stroke-gen-py](https://github.com/n1ckfg/open-brush-stroke-gen-py)
via headless `wgpu`. Tested with Blender 5.3 (targets 4.2+). Licensed under
GPL v3 or later (see [LICENSE.txt](LICENSE.txt)).

```text
Blender depsgraph (main thread)
   | scene_graph.py     capture meshes, curves, GP, camera, settings -> NumPy
   v
plain SimpleNamespace snapshots (no bpy past this point)
   | strokes.py         extract contours/edges, orient polylines, triangulate GP fills
   |   openbrush/       vendored open-brush-stroke-gen-py + data/
   v
depth_only_items + draw_items (Open Brush DrawItem + MeshData)
   | renderer.py        thread-safe wgpu offscreen renderer (rgba8unorm + depth32float)
   |   png_loader.py    pure-Python/NumPy PNG decoder for Blender without Pillow
   v
scene-linear premultiplied RGBA + optional Depth (meters) -> engine.py
```

| File | Role |
| --- | --- |
| `__init__.py` | Add-on metadata, reload support, `register()` / `unregister()` |
| `engine.py` | `OpenBrushRenderEngine`: `render`, `update_render_passes`, debounced background `view_draw` |
| `scene_graph.py` | Depsgraph capture for meshes, curves, GP (`GPENCIL` & `GREASEPENCIL`), cameras |
| `strokes.py` | Blender→Open Brush conversion, contour/edge chaining, stroke chunking, GP fill ear-clipping, bake helper |
| `renderer.py` | `BlenderRenderer` extending `openbrush.render.Renderer` with resize, depth readback, depth-only occlusion, premultiplied alpha |
| `png_loader.py` | PNG decoder using stdlib `struct`/`zlib` + NumPy (uses Pillow if installed) |
| `properties.py` | Static `BRUSH_ITEMS` / `SHADER_ITEMS` enums, `scene.openbrush`, `material.openbrush` |
| `ui.py` | Preferences, `install_gpu`, `standard_view`, `bake_strokes`, property panels |
| `openbrush/` | Vendored `open-brush-stroke-gen-py` package and `openbrush/data/` assets |
| `tools/sync_upstream.py` | Refreshes `openbrush/` and `openbrush/data/` from upstream checkout |

## Features

- **Vendored brushes, shaders & textures**: 100 stroke-generating brushes
  across `QuadStrip`, `Flat`, `Thick`, `Tube`, `Spray`,
  `MidpointPlusLifetimeSpray`, `GeniusParticles`, `Hull`, `Slice`, `Square`,
  and `Tetra` families; 74 WGSL shaders (including multi-pass `Toon`,
  `TubeToonInverted`, and `Electricity`); and 86 brush textures loaded with
  zero Pillow dependency via `png_loader.py`.
- **Meshes**: Shade faces with any Open Brush WGSL shader (`Shader`), write
  depth-only occlusion (`Occlude`), or skip (`None`). Generate Open Brush
  strokes along silhouette/boundary/crease/sharp edges (`Contours`), all
  polygon edges (`Edges`), or `None`.
- **Curves & Hair**: Renders Poly, Bezier, and NURBS `CURVE` splines (with
  radius and tilt) and `CURVES` objects as Open Brush strokes.
- **Grease Pencil**: Supports legacy `GPENCIL` (`<=4.2`) and `GREASEPENCIL`
  v3 (`4.3+`), including strokes, cyclic loops, opacity, and triangulated
  fills.
- **Baking**: **Bake Open Brush Strokes to Mesh** (`bake_strokes`) converts
  selected Curve and Grease Pencil objects to Blender meshes with `Col` color
  attributes and `UVMap`.
- **Passes & Camera**: Supports `Film > Transparent`, render borders,
  `Depth`/`Z` pass (exact linear distance in meters), perspective and
  orthographic cameras, camera shift, supersampling, animated shader time,
  and the rendered 3D viewport.

## Coordinate & Camera Convention

- Blender is right-handed **Z-up, meters**; Open Brush is right-handed **Y-up,
  decimeters** (`scene_scale = 10.0`).
- Pure rotation `R_B2OB = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]` (`det = +1`) maps
  `(x, y, z)_b -> (-x, z, y)_ob` without inverting triangle winding, aligning
  Blender's front camera (`-Y`) with Open Brush's `-Z` shader light direction.
- `view_ob[:3, :3]` stays strictly orthonormal (`R_v @ R_B2OB.T`) while
  `scene_scale` is applied to `view_ob[:3, 3]` and absorbed into `proj_ob`
  (`proj_ob[:, 3] *= s` for perspective, `proj_ob[:, :3] /= s` for ortho).
  This ensures `_common.wgsl`'s `camera_pos_ws()` (which uses `-r3.w` directly)
  reconstructs the exact camera position in Open Brush world space.
- OpenGL clip depth `[-1, 1]` is remapped to WebGPU `[0, 1]` via
  `D_GL2WGPU`. `Depth` pass unprojects WebGPU NDC back to linear Blender meters
  using `proj_wgpu`, with background set to `1e10`.

## Thread Safety & Viewport

- All `bpy` access happens in `scene_graph.py` on the main thread.
- `renderer._lock` serializes all `wgpu` calls across final and viewport
  threads, reusing a single cached `BlenderRenderer` (resized only on size
  changes) so compiled shader modules, textures, pipelines, and draw slots stay
  resident.
- `view_draw` debounces camera changes (`VIEWPORT_DELAY = 0.2`), dispatches
  `_ViewportJob` on a background daemon thread, and polls from a main-thread
  timer so background threads never touch a freed `RenderEngine`. Per-viewport
  state lives in a module-level `_viewports` dict keyed by viewport pointer.
- Optional `viewport_material_preview` drops `'RENDERED'` viewports to
  `'MATERIAL'` on scene edits, timeline frame changes, or camera moves
  (deferred via `bpy.app.timers`), uses `depsgraph_update_post`,
  `frame_change_post`, and a monitor timer to debounce and render in the
  background, and restores `'RENDERED'` once the new frame is ready. When
  `gp_blender_rendering` is off, Blender's Grease Pencil preview appears while
  dropped to `'MATERIAL'`, while Open Brush still renders Grease Pencil
  strokes in the background without triggering a redundant re-render on
  restore.
- The viewport keeps its scene capture across camera-only changes.
  `view_update` folds `depsgraph.updates` into a dirty set
  (`scene_graph.collect_updates`), and `capture_scene(cache=, dirty=)` then
  recaptures only instances whose object, data or instancer changed. Material
  and node-tree edits, frame changes, and `use_curves`/Grease Pencil toggles
  recapture everything.
- Camera-independent results (surface meshes, EDGES-mode chains, contour
  adjacency, GP fills) are memoised on the capture records, so they live
  exactly as long as the record they came from.
- `render_scene` caches `resolve_material` results (it re-reads the catalogue
  JSON on every call) and merges items with the same material and transform
  into one buffer and draw. Opaque items merge across the whole frame; blended
  items merge only with identical neighbours, so compositing order is kept. A
  draw slot remembers the meshes it was filled from, and a group with the same
  meshes reuses it without rebuilding or uploading vertices.
- Readback reuses staging buffers and copies color and depth in the same
  submit as the draw; sRGB→linear decoding uses lookup tables.
- Per-viewport Grease Pencil mode (`View3DShading.openbrush.gp_blender_rendering`)
  suppresses Blender's `show_object_viewport_grease_pencil` only while a
  viewport is in `RENDERED` mode under Open Brush (via `msgbus` plus a
  read-only `SpaceView3D` draw-handler fallback), keeping Blender's Grease
  Pencil preview active in Wireframe, Solid, and Material Preview and restoring
  it on mode/engine switches, save (`save_pre`/`save_post`), and add-on
  unregister.
- Grease Pencil vertex groups whose names match an Open Brush stroke brush
  override the brush for vertices in that group (highest weight wins, ties
  broken by earlier vertex-group index). Mixed strokes are split into
  contiguous runs joined at midpoints; unassigned vertices keep the
  material/scene brush. Legacy `GPENCIL` reads weights via
  `stroke.points.weight_get`, while `GREASEPENCIL` v3 uses a transient
  pinned-to-last Geometry Nodes modifier (`.OpenBrush_VG`) that writes the
  winning group index to `__openbrush_vg_brush` and is stripped on `save_pre`,
  engine switch, and add-on unregister.

## Color Management

- Blender material colors are scene-linear; `strokes.py` converts them to sRGB
  for `Stroke.m_Color` and mesh vertex colors.
- Open Brush renders in sRGB into `rgba8unorm`. `renderer.py` converts output
  back to scene-linear premultiplied RGBA (un-premultiplying before transfer
  when `film_transparent` is enabled).
- Click **Use Standard View Transform** (`standard_view`) in the Open Brush
  panel so AgX/Filmic do not alter brush colors.

## Limits

- `QuadStripBrush` uses a fixed 1000-quad `MasterBrush` scratch buffer, so
  polylines longer than `MAX_CHUNK_PTS = 250` are split into overlapping chunks.
  Upstream copies its lists from a prebuilt template, and tracks vertex
  writes so UV/tangent passes skip unchanged quads (see the upstream
  ARCHITECTURE.md); fixes to `openbrush/` belong upstream, then
  `tools/sync_upstream.py`.
- `Brush/Special/Intersection` (Unity geometry shader) resolves to
  `Fallback.wgsl`.
- No cast shadows, volumes, or motion blur.

## Setup & Development

### Install

Put this folder (or a symlink to it) in Blender's `scripts/addons` directory
as `open_brush_blender`, and enable **Open Brush Render Engine** in
*Preferences > Add-ons*.

In the add-on's preferences, click **Install GPU Support (wgpu)** to install
`wgpu` into Blender's user `scripts/modules` folder using `--no-deps` (so
Blender's bundled NumPy is not shadowed). Or install manually:

```bash
/Applications/blender-5.3/Blender.app/Contents/Resources/5.3/python/bin/python3.13 \
  -m pip install --no-deps \
  --target "$HOME/Library/Application Support/Blender/5.3/scripts/modules" \
  wgpu cffi pycparser rubicon-objc
```

Then choose **Open Brush** as the Render Engine and click **Use Standard View
Transform** in the Open Brush panel.

### Sync Upstream

Refresh the vendored `openbrush/` package and `openbrush/data/` from an
upstream checkout:

```bash
python3 tools/sync_upstream.py --source /path/to/open-brush-stroke-gen-py
```

### Tests

```bash
PYTHONPATH="$HOME/.local/lib/python3.13/site-packages" \
  /Applications/blender-5.3/Blender.app/Contents/MacOS/Blender \
  -b --factory-startup --python-use-system-env --python-exit-code 1 \
  -P tests/test_render.py
```
