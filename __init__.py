# Open Brush render engine for Blender
# Copyright (c) 2026 Nick Fox-Gieg -- GNU GPL v3 or later (see LICENSE.txt)

bl_info = {
    "name": "Open Brush Render Engine (dev)",
    "author": "Nick Fox-Gieg",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "Render Properties > Render Engine > Open Brush",
    "description": "Renders Blender scenes with Open Brush stroke geometry and WGSL shaders via wgpu",
    "category": "Render",
}

if "engine" in locals():  # Reload Scripts
    import importlib

    for _m in (png_loader, scene_graph, strokes, renderer, properties, engine, ui):  # noqa: F821
        importlib.reload(_m)
else:
    from . import png_loader, scene_graph, strokes, renderer, properties, engine, ui  # noqa: F401


def register():
    properties.register()
    engine.register()
    ui.register()


def unregister():
    ui.unregister()
    engine.unregister()
    properties.unregister()
