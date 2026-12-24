# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar tab (3D Viewport > N panel), Object Mode: one panel."""
import json
import re

from bpy.types import Panel

from . import feedback, upsell
from . import const, ops

ICONS = {"INFO": "INFO", "WARNING": "ERROR", "ERROR": "CANCEL"}


def wrap_lines(text, chars):
    """Break text into lines of at most `chars` characters at spaces. A word longer than a line (an object name,
    a file path) is broken after "_", ".", "-", "/" or "\\"; only a piece with none of these is cut by length."""
    lines, line = [], ""
    for word in text.split():
        parts = [word] if len(word) <= chars else [x for x in re.split(r"(?<=[_.\-/\\])", word) if x]
        parts = [x[i:i + chars] for x in parts for i in range(0, len(x), chars)]
        for n, part in enumerate(parts):
            gap = " " if line and n == 0 else ""
            if line and len(line) + len(gap) + len(part) > chars:
                lines.append(line)
                line = part
            else:
                line += gap + part
    return lines + [line] if line else lines


def wrapped(layout, context, text, icon="BLANK1", inset=70):
    """A label cuts long text with "..."; this breaks it into lines that fit the sidebar. Icon on the first line.
    `inset` = pixels (at scale 1) the layout loses to margins, icon and boxes."""
    scale = context.preferences.system.ui_scale
    chars = max(16, int((context.region.width - inset * scale) / (6.5 * scale)))
    for n, line in enumerate(wrap_lines(text, chars)):
        layout.label(text=line, icon=icon if n == 0 else "BLANK1")


def draw_result(layout, context, p):
    try:
        rep = json.loads(p.report) if p.report else None
    except ValueError:
        rep = None
    if not isinstance(rep, dict):
        return
    # the report is saved with the file and may come from another version of the add-on: read it with .get
    box = layout.box()
    if not rep.get("ok"):
        wrapped(box, context, rep.get("error", "The job failed."), "INFO" if rep.get("cancelled") else "CANCEL",
                inset=100)
        if rep.get("log"):
            wrapped(box, context, "Log file for support: " + rep["log"], inset=100)
            box.operator(const.OPERATOR + ".copy_log_path", icon="COPYDOWN")
        return
    wrapped(box, context, str(rep.get("name", "result")), "CHECKMARK" if rep.get("quads", True) else "ERROR",
            inset=100)
    col = box.column(align=True)
    for line in rep.get("lines", []):
        wrapped(col, context, str(line), inset=100)
    for message in rep.get("messages", []):
        wrapped(col, context, str(message[1]), ICONS.get(message[0], "INFO"), inset=100)
    if rep.get("source_hidden"):
        wrapped(col, context, "The source is hidden in the viewport, not changed.", inset=100)


class QRLITE_PT_panel(Panel):
    bl_label = "%s %s" % (const.ADDON_NAME, const.VERSION)       # both come from blender_manifest.toml
    bl_idname = const.CLASS_PREFIX + "_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = const.TAB

    @feedback.below
    def draw(self, context):
        p = ops.settings(context)
        layout = self.layout
        running = ops.is_running()
        object_mode = context.mode == "OBJECT"
        off = ops.unavailable()
        if off:
            wrapped(layout, context, off, "CANCEL")

        col = layout.column(align=True)
        col.enabled = not running and object_mode and not off
        col.label(text="Faces: {:,} (Lite)".format(const.LITE_FACES), icon="MESH_GRID")
        col.prop(p, "hide_source")

        upsell.draw_locked(layout, "Control", "MOD_REMESH", ("Choose Face Count", "Symmetry",))
        box = layout.box()
        wrapped(box, context, const.LITE_LINE, "INFO", inset=100)
        upsell.draw_full(box)

        # progress and Cancel are shown in every mode: the job keeps running when the user tabs into Edit Mode
        if running:
            job = ops.current_job()
            if job.state == "ready":         # the work is done, only the hand-over waits: nothing left to cancel
                wrapped(layout, context, ops.WAITING, "INFO")
                return
            layout.progress(factor=max(0.0, min(1.0, job.fraction)), type="BAR", text=job.text)
            row = layout.row()
            row.scale_y = 1.4
            row.operator(const.OPERATOR + ".cancel", icon="CANCEL")
            return
        if not object_mode:
            layout.label(text="Go to Object Mode to remesh", icon="INFO")
            return
        ob = ops.source(context)
        info = layout.column(align=True)
        ok = False
        if ob is None:
            info.label(text="Select a mesh object", icon="INFO")
        else:
            tris = ops.triangle_count(ob)
            linked = ob.library is not None or ob.data.library is not None or ob.override_library is not None
            ok = tris <= const.REFUSE_TRIS and (tris > 0 or ops.has_modifiers(ob)) and not linked
            wrapped(info, context, ob.name, "MESH_DATA")         # the name on its own rows, the count below
            wrapped(info, context, "%s triangles%s" % (
                "{:,}".format(tris), " before modifiers" if ops.has_modifiers(ob) else ""))
            if tris > const.REFUSE_TRIS:
                wrapped(info, context, "Too large: the limit is {:,} triangles. Decimate the object "
                                       "first.".format(const.REFUSE_TRIS), "CANCEL")
            elif tris > const.WARN_TRIS:
                wrapped(info, context, "Large object: about a minute and several GB of memory.", "ERROR")
            elif linked:
                wrapped(info, context, "Linked from another file: make it local first.", "CANCEL")
            elif tris == 0 and not ops.has_modifiers(ob):
                info.label(text="The object has no faces", icon="CANCEL")
        row = layout.row()
        row.scale_y = 1.6
        row.enabled = ok and not off
        row.operator(const.OPERATOR + ".remesh", icon="MOD_REMESH")
        if ob is not None and ops.source_of(ob) is not None:
            layout.operator(const.OPERATOR + ".show_source", icon="RESTRICT_SELECT_OFF")
        draw_result(layout, context, p)


classes = (QRLITE_PT_panel,)
