# Open Brush Render Engine for Blender

A Blender render engine that uses WGSL shaders to render Open Brush files as closely as possible to their appearance in the Open Prush app. Tested with Blender 5.3 (targets 4.2+).

## Installation

- Place this in Blender's `scripts/addons` directory and enable **Open Brush Render Engine** in *Preferences > Addons*.
- In the addon preferences, click **Install GPU Support (wgpu)**.
- Choose **Open Brush** as the Render Engine. 

## Features

- **Grease Pencil**: Fully editable brushstroke shaders. Supports Grease Pencil 2 (2.8–4.2) and Grease Pencil 3 (4.3+).
- **Curves and hair**: Render Poly, Bezier, and NURBS curves as Open Brush strokes.
- **Meshes**: Shade faces with any Open Brush shader, write depth-only occlusion, generate Open Brush
  strokes along contours or edges.
- **Bake Open Brush strokes**: Convert selected Curve and Grease Pencil objects to meshes with `Col` color attributes and UV maps.


