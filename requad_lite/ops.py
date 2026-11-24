# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings, operators and the job watcher.

The active object is written to a temporary file, a background Blender (worker.py) builds the quad mesh from it and
the result is appended next to the source as a new object. The user's session never runs the remesher, so it never
freezes; Cancel kills the worker. The source object is not changed: when the result arrives it is hidden in the
viewport (the eye icon) and nothing else about it is touched, so there is no state of it to restore later.
"""
import json
import re
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, PointerProperty, StringProperty
from bpy.types import Operator, PropertyGroup

from . import const, vendor
from .job import Job, log_path

SOURCE_PROPERTY = const.RESULT_PROPERTY + "_source"    # on every result: JSON, the object it was made from
WAITING = "Done - return to Object Mode to get the result"


# ---------------------------------------------------------------------------------------------- settings

class ReQuadLiteSettings(PropertyGroup):
    hide_source: BoolProperty(
        name="Hide the source", default=True,
        description="Hide the source object in the viewport when the result arrives (the eye icon in the Outliner). "
                    "It is never changed or deleted, and it still shows in renders until you hide or delete it")
    report: StringProperty()


def settings(context):
    return getattr(context.scene, const.SETTINGS)


# ---------------------------------------------------------------------------------------------- the source

def source(context):
    """The active object when it is a mesh in this view layer, else None."""
    ob = context.view_layer.objects.active
    return ob if ob is not None and ob.type == "MESH" else None


def triangle_count(ob):
    return len(ob.data.loops) - 2 * len(ob.data.polygons)


def has_modifiers(ob):
    return any(m.show_viewport and m.type != "ARMATURE" for m in ob.modifiers)


def result_names(ob):
    """Names of the result: {"quads": "<source>_quads", "tris": "<source>_tris"}. A result as the source keeps its
    stem ("Ring_quads.001" gives "Ring_quads" and "Ring_tris", not "Ring_quads.001_quads")."""
    name = ob.name
    base = re.sub(r"\.\d{3}$", "", name)
    for suffix in const.RESULT_SUFFIXES.values():
        if base.endswith(suffix):
            name = base[:-len(suffix)]
            break
    return {kind: name + suffix for kind, suffix in const.RESULT_SUFFIXES.items()}


_unavailable = dict(text=None)


def unavailable(refresh=False):
    """"" when the remesher can run on this system, else the sentence for the panel (looked up once and kept)."""
    if refresh or _unavailable["text"] is None:
        folder, how = vendor.find_module_path()
        if folder is not None:
            text = ""
        elif how == "python":
            text = "%s needs Python 3.11 or newer inside Blender (Blender 4.2 or newer)." % const.ADDON_NAME
        else:
            system = vendor.platform_tag()
            text = "%s is not available on %s yet: the quad remesher has no build for this system." % (
                const.ADDON_NAME, vendor.SYSTEM_NAMES.get(system, system))
        _unavailable["text"] = text
    return _unavailable["text"]


def _by_uid(collection, uid, name):
    """A datablock by its session id (survives a rename), else by the name it had ("" = no fallback: a name can
    belong to another datablock by now)."""
    for item in collection:
        if item.session_uid == uid:
            return item
    return collection.get(name) if name else None


# ---------------------------------------------------------------------------------------------- the running job

_session = uuid.uuid4().hex            # session ids of datablocks mean something only until another file is loaded
_job = None
_stats = None                # full statistics of the last finished job (not saved with the file; tests read it)
_drawn = None                # progress the panel showed last


def current_job():
    return _job


def last_stats():
    return _stats


def is_running():
    """A job is under way: the worker runs, or its result waits for Object Mode."""
    return _job is not None and _job.state in ("running", "ready")


def _redraw():
    """Redraw the sidebars (not the viewports), and only when the progress changed."""
    global _drawn
    job = _job
    shown = (round(job.fraction, 3), job.text, job.state) if job is not None else None
    if shown == _drawn:
        return
    _drawn = shown
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "UI":
                        region.tag_redraw()


def _store_report(job, report):
    scene = _by_uid(bpy.data.scenes, job.context.get("scene_uid"), job.context.get("scene", ""))
    if scene is not None:
        getattr(scene, const.SETTINGS).report = json.dumps(report)


def _object_mode(scene):
    """The scene can take a new object now: nothing is in Edit / Sculpt / Paint mode and no render is running."""
    if bpy.app.is_job_running("RENDER") or bpy.app.is_job_running("OBJECT_BAKE"):
        return False
    return all(ob.mode == "OBJECT" for ob in scene.objects)


def _earlier_results(scene, src, new):
    """Results in the scene that this session made from `src` and that still sit where they were made."""
    out = []
    for ob in scene.objects:
        if ob is new or ob.type != "MESH" or SOURCE_PROPERTY not in ob:
            continue
        try:
            data = json.loads(ob.get(SOURCE_PROPERTY) or "")
            if data.get("session") != _session or data.get("result") != ob.session_uid:
                continue                           # another file's result, or a copy the user duplicated
            if data.get("uid") != src.session_uid:
                continue
            matrix = data["matrix"]
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        now = [v for row in ob.matrix_world for v in row]
        if len(matrix) == 16 and max(abs(a - b) for a, b in zip(now, matrix)) <= 1e-4:
            out.append(ob)
    return out


def _append_result(job, scene):
    """Bring the result into the scene next to the source. Returns (result name, source hidden, names of earlier
    results that were hidden). When anything goes wrong the appended object is removed again, so a failure leaves
    the file as it was."""
    ctx = job.context
    layer = scene.view_layers.get(ctx["view_layer"]) or scene.view_layers[0]
    with bpy.data.libraries.load(job.result_blend, link=False) as (data_from, data_to):
        data_to.objects = [n for n in job.report["objects"] if n in data_from.objects]
    results = [ob for ob in data_to.objects if ob is not None]
    if not results:
        raise RuntimeError("the result file holds no object")
    result = results[0]
    try:
        return _place_result(result, ctx, scene, layer)
    except Exception:
        me = result.data
        bpy.data.objects.remove(result)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
        raise


def _place_result(result, ctx, scene, layer):
    src = _by_uid(bpy.data.objects, ctx["source_uid"], "")           # None: deleted while the job ran
    in_scene = [scene.collection] + list(scene.collection.children_recursive)
    target = scene.collection
    for uid, name in ctx["collections"]:
        collection = _by_uid(bpy.data.collections, uid, "")
        if collection is not None and collection in in_scene:
            target = collection
            break
    target.objects.link(result)
    layer.update()
    if result.name not in layer.objects:
        # that collection is switched off in this view layer: the result would arrive unseen
        target.objects.unlink(result)
        scene.collection.objects.link(result)
        layer.update()
    hidden_source, hidden = False, []
    if src is not None and src is not result:
        result[SOURCE_PROPERTY] = json.dumps(dict(
            session=_session, uid=src.session_uid, name=src.name, result=result.session_uid,
            matrix=[round(v, 6) for row in result.matrix_world for v in row]))
        if ctx["hide_source"]:
            try:
                src.hide_set(True, view_layer=layer)       # the eye icon only: nothing to restore, undo takes it back
                hidden_source = True
            except RuntimeError:
                pass                               # not in this view layer any more
        # results made from the same source before sit exactly where the new one is: the new one would not be seen
        for ob in _earlier_results(scene, src, result):
            try:
                if ob.visible_get(view_layer=layer):
                    ob.hide_set(True, view_layer=layer)
                    hidden.append(ob.name)
            except RuntimeError:
                pass
    for ob in layer.objects:
        ob.select_set(False, view_layer=layer)
    result.select_set(True, view_layer=layer)
    layer.objects.active = result
    return result.name, hidden_source, hidden


def _undo_push():
    """The scene was changed from a timer, outside any operator: record it as one undo step."""
    wm = bpy.context.window_manager
    if bpy.app.background or not wm.windows:
        return
    try:
        with bpy.context.temp_override(window=wm.windows[0]):
            bpy.ops.ed.undo_push(message=const.ACTION)
    except RuntimeError:
        pass


def _fail(job, text, user_error=False):
    """Failure: message in the panel, and the worker's log kept where the user can find and send it."""
    report = dict(ok=False, error=text if user_error else "The job failed: {}. Nothing was changed.".format(text))
    if not user_error:
        report["log"] = job.keep_log(text)
    _store_report(job, report)
    job.state = "failed"
    job.cleanup()


def _finish(job):
    """Called on every tick once the worker has ended. Returns True while the result still waits."""
    global _stats
    if job.state == "failed":
        _fail(job, job.error, job.user_error)
        return False
    scene = _by_uid(bpy.data.scenes, job.context["scene_uid"], job.context["scene"])
    if scene is None:
        _fail(job, "the scene the job was started in was deleted")
        return False
    if not _object_mode(scene):
        # appending while an object is in Edit, Sculpt or Paint mode leaves that object stuck in its mode and
        # puts the undo step into the wrong undo stack: wait
        job.state, job.text, job.fraction = "ready", WAITING, 1.0
        return True
    try:
        name, hidden_source, hidden = _append_result(job, scene)
    except Exception as ex:                        # noqa: whatever went wrong, the user gets a message, not a trace
        _fail(job, "could not bring the result into the scene ({})".format(ex))
        return False
    report = job.report
    _stats = report
    messages = list(report.get("messages", []))
    if hidden:
        messages.append(["INFO", "Earlier results of this object were hidden in the viewport: %s." % ", ".join(hidden[:4])])
    _store_report(job, dict(ok=True, name=name, quads=bool(report.get("quad", {}).get("used", True)),
                            lines=report.get("lines", []), messages=messages,
                            source=job.context["source"], source_hidden=hidden_source, seconds=round(job.seconds, 1)))
    job.state = "done"
    job.cleanup()
    _undo_push()
    return False


def tick():
    """One step of the watcher. Returns True while a job is under way (running or waiting for Object Mode)."""
    job = _job
    if job is None or job.state not in ("running", "ready"):
        return False
    if job.state == "running" and job.poll():
        return True
    return _finish(job)


def _timer():
    busy = tick()
    _redraw()
    if not busy:
        return None
    return 0.5 if _job.state == "ready" else 0.1


@persistent
def _on_load_pre(*_):
    global _session
    _session = uuid.uuid4().hex
    if is_running():
        _job.cancel()


# ---------------------------------------------------------------------------------------------- operators

def refusal(ob, faces):
    """Why a job cannot start for this object, as a sentence; "" when it can."""
    if ob is None:
        return "Select a mesh object first (it must be the active object)."
    tris = triangle_count(ob)
    if ob.library is not None or ob.data.library is not None or ob.override_library is not None:
        return "The object is linked from another file. Make it local first (Object > Relations > Make Local > All)."
    if tris == 0 and not has_modifiers(ob):
        return "The object has no faces."
    if tris > const.REFUSE_TRIS:
        return ("The object has {:,} triangles. The limit is {:,}: decimate it first (Modifiers > Generate > "
                "Decimate), apply the modifier and run again.").format(tris, const.REFUSE_TRIS)
    if not const.MIN_FACES <= faces <= const.MAX_FACES:
        return "The face count must be between {:,} and {:,}.".format(const.MIN_FACES, const.MAX_FACES)
    return unavailable(refresh=True)


class QRLITE_OT_remesh(Operator):
    bl_idname = const.OPERATOR + ".remesh"
    bl_label = const.ACTION
    bl_description = ("Build a quad mesh of the active object as a new object. The work runs in the background, "
                      "Blender stays usable; the source object is not changed")
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and not is_running()

    def execute(self, context):
        global _job, _drawn
        p = settings(context)
        ob = source(context)
        text = refusal(ob, const.LITE_FACES)
        if text:
            p.report = json.dumps(dict(ok=False, error=text))
            self.report({"ERROR"}, text)
            return {"CANCELLED"}
        job = Job()
        job.context = dict(scene=context.scene.name, scene_uid=context.scene.session_uid,
                           view_layer=context.view_layer.name, source=ob.name, source_uid=ob.session_uid,
                           hide_source=bool(p.hide_source),
                           collections=[(c.session_uid, c.name) for c in ob.users_collection])
        try:
            job.make_dir()
            bpy.data.libraries.write(job.source_blend, {ob}, path_remap="ABSOLUTE")
            job.start(dict(
                objects=[dict(name=ob.name, matrix=[x for row in ob.matrix_world for x in row])],
                names=result_names(ob),
                origin=list(ob.matrix_world.translation),
                options=dict(binding=vendor.find_module_path()[0], budget=const.LITE_FACES,
                             remove_hidden=True, tri_fallback=True,
                             result_property=const.RESULT_PROPERTY)))
        except Exception as ex:                    # noqa: disk full, no permission, the process cannot be started
            job.cleanup()
            text = "Could not start the background job: {}".format(ex)
            p.report = json.dumps(dict(ok=False, error=text))
            self.report({"ERROR"}, text)
            return {"CANCELLED"}
        _job = job
        _drawn = None
        p.report = ""
        if not bpy.app.background and not bpy.app.timers.is_registered(_timer):
            bpy.app.timers.register(_timer, first_interval=0.1)
        return {"FINISHED"}


class QRLITE_OT_cancel(Operator):
    bl_idname = const.OPERATOR + ".cancel"
    bl_label = "Cancel"
    bl_description = "Stop the background job. Nothing in the scene changes"

    @classmethod
    def poll(cls, context):
        return is_running()

    def execute(self, context):
        job = _job
        job.cancel()
        _store_report(job, dict(ok=False, cancelled=True, error="Cancelled. Nothing was changed."))
        return {"FINISHED"}


class QRLITE_OT_copy_log_path(Operator):
    bl_idname = const.OPERATOR + ".copy_log_path"
    bl_label = "Copy log path"
    bl_description = "Copy the location of the log file of the failed job, to attach the file to a support request"

    def execute(self, context):
        context.window_manager.clipboard = log_path()
        self.report({"INFO"}, "Copied: " + log_path())
        return {"FINISHED"}


def source_of(ob):
    """The source object of a result, or None. In the session that made the result it is found by its session id;
    after the file was saved and opened again, by the name it had (a mesh, not the result itself)."""
    try:
        data = json.loads(ob.get(SOURCE_PROPERTY) or "")
        if data.get("session") == _session:
            src = _by_uid(bpy.data.objects, data.get("uid"), "")
        else:
            src = bpy.data.objects.get(str(data.get("name", "")))
    except (ValueError, TypeError, AttributeError):
        return None
    return src if src is not None and src is not ob and src.type == "MESH" else None


class QRLITE_OT_show_source(Operator):
    bl_idname = const.OPERATOR + ".show_source"
    bl_label = "Show the Source"
    bl_description = ("Show the object this result was made from again and make it active; this result is hidden in "
                      "the viewport")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = context.view_layer.objects.active
        return context.mode == "OBJECT" and ob is not None and source_of(ob) is not None

    def execute(self, context):
        result = context.view_layer.objects.active
        src = source_of(result)
        if src is None or src.name not in context.view_layer.objects:
            self.report({"ERROR"}, "The source object is not in this view layer any more")
            return {"CANCELLED"}
        src.hide_viewport = False
        src.hide_set(False)
        result.hide_set(True)
        for ob in context.selected_objects:
            ob.select_set(False)
        src.select_set(True)
        context.view_layer.objects.active = src
        return {"FINISHED"}


classes = (ReQuadLiteSettings, QRLITE_OT_remesh, QRLITE_OT_cancel, QRLITE_OT_copy_log_path, QRLITE_OT_show_source)


def register_props():
    _unavailable["text"] = None
    setattr(bpy.types.Scene, const.SETTINGS, PointerProperty(type=ReQuadLiteSettings))
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister_props():
    if is_running():
        _job.cancel()               # never leave a worker behind when the add-on is switched off
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    if bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)
    delattr(bpy.types.Scene, const.SETTINGS)
