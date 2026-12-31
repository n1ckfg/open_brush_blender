"""Minimal Canvas and Pointer models (phase 1a, no rendering).

Ported from the relevant behavior of Assets/Scripts/CanvasScript.cs and
Assets/Scripts/PointerScript.cs.  Unity scene objects and coordinate spaces are
collapsed into a ``pose`` TrTransform on Canvas; stroke geometry lives in that
canvas-local space.
"""

from __future__ import annotations

from typing import Any, Optional

from .catalog import BrushCatalog
from .math3d import Color, Color32, TrTransform


class Canvas:
    """Stand-in for CanvasScript.

    ``pose`` is the canvas-to-world transform (Coords.AsGlobal[transform]);
    for the standalone geometry pipeline it defaults to identity.
    """

    def __init__(self, pose: Optional[TrTransform] = None, name: str = "Canvas"):
        self._pose = pose if pose is not None else TrTransform.identity
        self.name = name

    @property
    def Pose(self) -> TrTransform:
        return self._pose

    @Pose.setter
    def Pose(self, value: TrTransform):
        self._pose = value

    @property
    def pose(self) -> TrTransform:
        return self._pose

    @pose.setter
    def pose(self, value: TrTransform):
        self._pose = value

    def __repr__(self) -> str:
        return f"Canvas(name={self.name!r}, pose={self._pose!r})"


CanvasScript = Canvas


class Pointer:
    """Subset of PointerScript needed for deterministic stroke playback."""

    def __init__(self, canvas: Optional[Canvas] = None):
        self.Canvas = canvas
        self.m_CurrentBrush = None
        self.m_CurrentBrushSize = 1.0
        self.m_CurrentColor = Color.black
        self.m_CurrentPressure = 1.0
        self.m_CurrentLine = None
        self.m_LastRecreatedBrush = None

    def GetTransformForLine(self, line: Any, xf_RS: TrTransform) -> TrTransform:
        """Return xf_RS relative to the passed line transform.

        ``line`` may be a TrTransform (room-from-line transform) or an object
        with a ``pose`` attribute.  Mirrors PointerScript.GetTransformForLine.
        """
        if isinstance(line, TrTransform):
            xfRoomFromLine = line
        elif hasattr(line, "pose"):
            xfRoomFromLine = line.pose
        elif hasattr(line, "Pose"):
            xfRoomFromLine = line.Pose
        else:
            xfRoomFromLine = TrTransform.identity
        xf = TrTransform(
            xf_RS.translation + xf_RS.forward,
            xf_RS.rotation,
            1.0,
        )
        return TrTransform.InvMul(xfRoomFromLine, xf)

    get_transform_for_line = GetTransformForLine

    def CreateNewLine(
        self,
        canvas: Optional[Canvas],
        xf_CS: TrTransform,
        overrideDesc: Any = None,
    ):
        desc = overrideDesc if overrideDesc is not None else self.m_CurrentBrush
        # Imported lazily to avoid a circular import with brushes.
        from .brushes import create_brush_for_descriptor

        self.m_CurrentLine = create_brush_for_descriptor(
            xf_CS,
            desc,
            self.m_CurrentColor,
            self.m_CurrentBrushSize,
            parent=canvas,
        )
        return self.m_CurrentLine

    create_new_line = CreateNewLine

    def BeginLineFromMemory(self, stroke: Any, canvas: Optional[Canvas]):
        rBrush = BrushCatalog.GetBrush(stroke.m_BrushGuid)
        if rBrush is None:
            return None

        cp0 = stroke.m_ControlPoints[0]
        xf_CS = TrTransform.TRS(cp0.m_Pos, cp0.m_Orient, stroke.m_BrushScale)
        if canvas is not None:
            # Matches PointerScript's pointer pose update; geometry lives in CS.
            xf_RS = canvas.Pose * xf_CS
            self._pointer_pose = xf_RS

        self.m_CurrentBrush = rBrush
        self.m_CurrentBrushSize = stroke.m_BrushSize
        self.m_CurrentColor = stroke.m_Color
        self.CreateNewLine(canvas, xf_CS)
        self.m_CurrentLine.SetIsLoading()
        self.m_CurrentLine.RandomSeed = stroke.m_Seed
        return self.m_CurrentLine

    begin_line_from_memory = BeginLineFromMemory

    def UpdateLineFromStroke(self, stroke: Any):
        line = self.m_CurrentLine
        scale = line.StrokeScale
        drop = getattr(stroke, "m_ControlPointsToDrop", None)
        drop_len = len(drop) if drop is not None else 0
        has_sketch_time = (
            hasattr(line, "m_CurrentSketchTimeSeconds")
            and not getattr(line, "_sketch_time_explicit", False)
        )
        update_pos = line.UpdatePosition_LS
        for i, cp in enumerate(stroke.m_ControlPoints):
            if drop_len and i < drop_len and drop[i]:
                continue
            # Deterministic replay clock: GeometryBrush timestamps come from
            # the control point timestamp unless the caller explicitly set a
            # sketch time with GeometryBrush.SetSketchTime().
            if has_sketch_time:
                line.m_CurrentSketchTimeSeconds = float(cp.m_TimestampMs) * 0.001
            update_pos(
                TrTransform(cp.m_Pos, cp.m_Orient, scale),
                cp.m_Pressure,
            )

    update_line_from_stroke = UpdateLineFromStroke

    def UpdateLineVisuals(self):
        if self.m_CurrentLine is not None:
            self.m_CurrentLine.ApplyChangesToVisuals()

    update_line_visuals = UpdateLineVisuals

    def RecreateLineFromMemory(self, stroke: Any):
        if stroke.m_Type != stroke.Type.NotCreated:
            raise InvalidOperationError("Stroke must be in NotCreated state")

        canvas = stroke.Canvas
        line = self.BeginLineFromMemory(stroke, canvas)
        if line is None:
            return None

        from .brushes.geometry_brush import GeometryBrush

        self.UpdateLineFromStroke(stroke)
        if (
            isinstance(self.m_CurrentLine, GeometryBrush)
            and type(self.m_CurrentLine).ApplyChangesToVisuals is GeometryBrush.ApplyChangesToVisuals
        ):
            self.m_CurrentLine._flush_pending_control_points()
        else:
            self.m_CurrentLine.ApplyChangesToVisuals()
        mesh = self.m_CurrentLine.FinalizeSolitaryBrush()

        brush = self.m_CurrentLine
        stroke.m_Type = stroke.Type.BrushStroke
        stroke._canvas = canvas
        stroke.m_IntendedCanvas = None
        stroke.m_Object = brush
        stroke.m_Brush = brush
        stroke.mesh_data = mesh
        stroke.m_Mesh = mesh
        brush.Stroke = stroke
        self.m_LastRecreatedBrush = brush
        self.m_CurrentLine = None
        return mesh

    recreate_line_from_memory = RecreateLineFromMemory

    def DetachLine(self, bDiscard: bool):
        if self.m_CurrentLine is None:
            return
        if bDiscard:
            self.m_CurrentLine.DestroyMesh()
        else:
            self.m_CurrentLine.FinalizeSolitaryBrush()
        self.m_CurrentLine = None


class InvalidOperationError(RuntimeError):
    """Raised for invalid Stroke/Pointer state transitions."""


__all__ = ["Canvas", "CanvasScript", "Pointer", "InvalidOperationError"]
