# Performance Report

Profiled outside Blender (with a stand-in `bpy` module) on a 48×24 UV sphere
(2,208 triangles, 3,312 edges) in `EDGES` mode: 71 stroke chunks, ~40k
vertices, about 1.5 s under cProfile. `CONTOURS` mode on the same mesh took
30 ms. Nearly all of the time is pure-Python stroke generation in
`openbrush/`. Profiling script: `prof.py` (scratchpad, not committed).

Suggestions, biggest win first.

**Status:** all six items are implemented, with byte-identical stroke
geometry and pixel-identical renders (opaque, additive and alpha brushes,
transparent film, depth pass). The 20 headless Blender tests pass.

| Measurement | Before | After |
| --- | --- | --- |
| Stroke building, test sphere (no profiler) | 0.66 s | 0.38 s |
| `render_scene`, 265 items at 720p, unchanged items | ~900 ms | 3 ms |
| `render_scene`, same scene, fresh stroke meshes | ~915 ms | 10–80 ms |
| Draw calls for that scene | 265 | 4 |
| 4K sRGB decode, opaque / transparent | 318 / 490 ms | 102 / 149 ms |
| Edge chaining, 65k-triangle sphere (EDGES) | 1.06 s | 0.16 s |
| Contour extraction, same mesh (CONTOURS) | 0.12 s | 0.03 s |
| Ribbon orientation, same mesh (EDGES) | 0.58 s | 0.44 s |
| GP fill triangulation, 400 / 1,500 points | 148 ms / 2.1 s | 6 / 26 ms |

Item 5's NumPy code repeats `math3d.Vec3`'s float operations in the same
order, so stroke geometry stays byte-identical. That was checked against the
old code on perspective and ortho cameras, with sharp, multi-material and
non-manifold meshes, tilted curves and strokes pointing at the camera.
Orientation gains least because the per-point `Quat.look_rotation` call
(vendored) remains. Item 6's triangulator gives the same triangle count and
total area as the old one on simple polygons (noisy circles, stars, a comb,
collinear and duplicate points, non-planar loops) and falls back to the same
fan on self-intersecting loops.

## Upstream: `Stroke.Recreate` (open-brush-stroke-gen-py)

At 65k triangles in EDGES mode, ~95% of stroke time was `Stroke.Recreate`.
Fixed upstream and synced back with `tools/sync_upstream.py`:

- **Quadratic UV passes.** Unity's `UpdateUVs` reprocesses every quad from the
  segment start on each new point. `MasterBrush.m_Vertices` is now a
  `WriteTrackedList` recording the lowest index written, and
  `QuadStripBrushStretchUV` (Ink and 21 others) and `QuadStripUnitizedUVBrush`
  (Wireframe) resume at the first quad whose inputs changed.
- **`MasterBrush` template** moved upstream (the add-on wrapper is removed).
- **Convex hull** distance tests run in NumPy for large inputs, plain Python
  for small ones (ConcaveHull builds 250 hulls of 10 points per chunk).

| Measurement | Before | After |
| --- | --- | --- |
| Stroke building, 65k-triangle mesh, EDGES (Ink) | 15.96 s | 6.99 s |
| QuadStripBrushStretchUV class, per 250-point chunk | 45 ms | 19 ms |
| Wireframe, per 250-point chunk | 258 ms | 23 ms |
| Hull brushes, per 250-point chunk | 121 ms | 44 ms |

All 100 stroke brushes produce byte-identical meshes (vertices, triangles,
normals, colors, tangents, UVs) on three test paths, with back faces as
shipped, forced on and forced off. Upstream has a new
`tests/test_performance_invariants.py` that compares every QuadStrip brush
against a forced full recompute and the two hull paths against each other; a
planted off-by-one fails 44 of its cases. Renders in the add-on are
pixel-identical.

What remains is general Python overhead in the brush code (`Vec3` allocation
and arithmetic, `AppendLeadingQuad`, `_fuse_quads`), not an algorithmic issue.
Particle (~87 ms), Spray (~50 ms) and Tube (~24 ms) brushes are now the
slowest per chunk.

Incremental recapture matches a fresh capture for moves, mesh edits, modifier
dependencies, instances, material edits and visibility changes.

## 1. The viewport redoes everything on every camera move

Any change to the view matrix makes `view_draw` call `_viewport_job`, which
runs `capture_scene` (`ob.to_mesh()` and a full copy of every object) and then
`build_draw_items`, which rebuilds every surface and stroke.

- **Cache the capture.** Only capture again when `view_update` fires, and then
  only the objects listed in `depsgraph.updates`. Orbiting the camera doesn't
  change any geometry.
- **Cache camera-independent work.** `_mesh_surface_items` (surface meshes)
  and edge chaining in `EDGES` mode don't depend on the camera. Only ribbon
  orientation (`_orient_polyline`) and contour selection do. Caching per
  object, keyed on the geometry update, leaves only the camera-dependent part
  to run while orbiting.

## 2. Each stroke chunk allocates 6,000-vertex scratch buffers (measured)

`MasterBrush.__init__` (`openbrush/brushes/master_brush.py`) builds about
42,000 Python objects for every chunk: **3.8 ms per chunk**, about a third of
the profile. Copying a prebuilt template (`list(template.m_UVs)` and so on)
takes **0.12 ms**, about 30× faster. The brush code never changes these
vectors in place, so a shallow copy is safe. `openbrush/` is overwritten by
`tools/sync_upstream.py`, so the fix belongs upstream or in a wrapper on this
side.

## 3. Too many draws, and everything is re-uploaded each frame

Profiling in Blender showed the real cost: `resolve_material` re-parses the
brush catalogue JSON on every call, about 3.4 ms per item, so 265 items cost
~900 ms per frame before any GPU work.

In `renderer.py`'s `render_scene`, every item gets its own buffer slot: a
104-byte-per-vertex upload, a matrix inversion, a `resolve_material` call and
a draw call per item, every frame.

- **Merge items** that share shader, blend mode and textures into one vertex
  and index buffer. The sphere test produced 71 chunks with the same brush,
  which could be one draw.
- **Share the frame uniform.** `view_proj` is the same for every item and the
  model matrix is always the identity.
- **Cache `resolve_material`** results by descriptor, shader and blend mode.
- **Skip re-uploading unchanged geometry.** With item 1 in place, surface
  meshes needn't be uploaded again on a camera move.

## 4. Readback and pixel conversion

- **Reuse staging buffers.** `read_back` and `read_back_depth` each create and
  destroy one per frame, in separate submits, after
  `on_submitted_work_done_sync`. Keep the buffers alive, record both copies in
  the same encoder as the render pass, and wait once.
- **Use a lookup table for sRGB→linear (measured).** On a 4K frame,
  `srgb_to_linear_array` with `np.power` takes **272 ms**; a 256-entry table
  indexed by the uint8 values takes **53 ms**. With 2× supersampling there are
  4× as many pixels. Converting and downsampling on the GPU would remove the
  step entirely.

## 5. Vectorise the Python loops in `strokes.py`

- **`_extract_contour_edges`** loops over triangles and builds a dict per
  edge. `np.unique` on sorted edge pairs (`return_inverse`, counts) finds the
  adjacency in a few array operations; this matters at 100k+ triangles.
- **`_chain_edges`** calls `np.linalg.norm` on single vectors in its inner
  loop. Precompute unit edge directions once.
- **`_orient_polyline`** builds Vec3/Quat objects point by point. Tangents,
  view vectors and cross products can be computed in NumPy, building
  quaternions only at the end.
- **The `EDGES` path with a subset of materials** builds `allowed_verts` with
  Python sets; an `np.isin` mask does the same job.

## 6. Grease Pencil fill triangulation can be O(n³)

`_triangulate_polygon_3d` tests every remaining vertex for each candidate ear,
with a guard of up to n² passes. A fill outline with a few hundred points can
stall the render. Test only reflex vertices, or use an earcut-style algorithm.

## Smaller items

- `_capture_curve_object` reads Bezier and NURBS points with list
  comprehensions; `foreach_get("co", …)` is much faster on dense curves.
- `UpdateUVsForQuad` is called about 32 times per quad: UVs are recomputed
  across the whole chunk on every flush, so cost grows with the square of
  chunk length. `MAX_CHUNK_PTS = 250` limits this; lowering it trades more
  draw calls for cheaper chunks.
