"""Headless test of ReQuad Lite, through its real operators and its real background worker.

  blender -b --python tests/test_lite.py -- <out_dir>          (tests/run_all_versions.sh runs it on 4.2, 4.5, 5.2)

The installed extension is tested when there is one (else the source folder). When the paid ReQuad is installed and
enabled in the same user folder, the coexistence checks run too (both add-ons on at once).
Background mode has no event loop, so the test calls ops.tick() itself: the same function the GUI timer calls.
Prints one CHECK line per check and a final line `CASE lite <blender> PASS|FAIL n/m`.
"""
import addon_utils
import bmesh
import bpy
import hashlib
import importlib
import json
import os
import re
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
LITE_ID = "requad_lite"
FULL_URL = "https://mendbox.gumroad.com/l/requad"
BOAR = os.path.join(ROOT, "..", "research", "ai-remesh-2026-11", "models_real", "meshy_boar.glb")
VERSION = "%d.%d.%d" % bpy.app.version
results = []


def check(name, ok, note=""):
    results.append(bool(ok))
    print("CHECK %02d %-66s %s %s" % (len(results), name, "OK" if ok else "FAIL", note), flush=True)


def finish():
    print("CASE lite %s %s %d/%d" % (VERSION, "PASS" if all(results) else "FAIL", sum(results), len(results)), flush=True)
    sys.stdout.flush()
    os._exit(0 if all(results) else 1)


def load_addon():
    installed = "bl_ext.user_default." + LITE_ID
    if addon_utils.check(installed)[1]:
        return importlib.import_module(installed), "installed extension"
    sys.path.insert(0, ROOT)
    module = importlib.import_module(LITE_ID)
    module.register()
    return module, "source folder"


addon, how = load_addon()
print("ADDON from", how, flush=True)
ops = importlib.import_module(addon.__name__ + ".ops")
ui = importlib.import_module(addon.__name__ + ".ui")
const = importlib.import_module(addon.__name__ + ".const")
jobmod = importlib.import_module(addon.__name__ + ".job")
runmod = importlib.import_module(addon.__name__ + ".pipeline.run")
OP = getattr(bpy.ops, const.OPERATOR)
TMP = os.path.join(OUT, "tmp", "Папка с пробелом")
os.environ[const.TMP_ENV] = TMP
PAID = "bl_ext.user_default.requad"
paid_on = addon_utils.check(PAID)[1]
# both enabled from the user folder, before any factory reset (which switches user add-ons off)
both_at_start = paid_on and hasattr(bpy.types.Scene, "requad") and hasattr(bpy.types.Scene, "requad_lite")


def settings():
    return getattr(bpy.context.scene, const.SETTINGS)


def report():
    try:
        return json.loads(settings().report or "{}")
    except ValueError:
        return {}


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as ex:
        return str(ex)


def wait_job(tick=None, until=None, timeout=900):
    tick = tick or ops.tick
    t0 = time.perf_counter()
    while tick():
        if until is not None and until():
            return True
        if time.perf_counter() - t0 > timeout:
            return False
        time.sleep(0.05)
    return True


def alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k.WaitForSingleObject.restype, k.WaitForSingleObject.argtypes = wintypes.DWORD, (wintypes.HANDLE, wintypes.DWORD)
        k.CloseHandle.argtypes = (wintypes.HANDLE,)
        h = k.OpenProcess(0x00100000, False, pid)
        if not h:
            return False
        running = k.WaitForSingleObject(h, 0) == 0x00000102
        k.CloseHandle(h)
        return running
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def empty_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, const.SETTINGS):
        addon.register()


def only(ob):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    ob.hide_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    return ob


def blob(name="Blob", subdivisions=7):
    """A closed organic shape: an icosphere (82k triangles) pushed in and out by smooth waves."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdivisions, radius=1.0)
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    co = np.empty(len(ob.data.vertices) * 3, np.float64)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    x, y, z = co.T
    r = 1.0 + 0.22 * np.sin(3.0 * x) * np.cos(2.0 * y) + 0.15 * np.sin(4.0 * z + 1.0) + 0.1 * np.cos(5.0 * x * y)
    co = co * r[:, None] * np.array([1.0, 0.8, 1.2])
    ob.data.vertices.foreach_set("co", co.ravel())
    ob.data.update()
    return only(ob)


def plate(name="Plate", size=(2.0, 1.4, 0.004), cuts=6):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for _ in range(cuts):
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=1, use_grid_fill=True)
    for v in bm.verts:
        v.co.x, v.co.y, v.co.z = v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    return only(ob)


def digest(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    return hashlib.sha1(co.tobytes() + lv.tobytes() + np.array(ob.matrix_world, np.float32).tobytes()).hexdigest()


def topology(me):
    bm = bmesh.new()
    bm.from_mesh(me)
    sizes = [len(f.verts) for f in bm.faces]
    out = dict(faces=len(sizes), quads=sizes.count(4), tris=sizes.count(3),
               other=len(sizes) - sizes.count(4) - sizes.count(3),
               open_edges=sum(len(e.link_faces) == 1 for e in bm.edges),
               many=sum(len(e.link_faces) > 2 for e in bm.edges))
    bm.free()
    return out


def within(n, target, tol=0.05):
    return abs(n - target) <= tol * target


def remesh(src, label, expect="quads"):
    """One Lite job on src. Returns (result object or None, report)."""
    only(src)
    before = digest(src)
    objects_before = set(bpy.data.objects)
    t0 = time.perf_counter()
    res = run(OP.remesh)
    job = ops.current_job()
    ok_time = wait_job()
    rep = report()
    check("%s: job started and ended" % label, res == {"FINISHED"} and ok_time and job.state == "done" and rep.get("ok"),
          "%s, %.0f s, %s" % (res, time.perf_counter() - t0, (job.error or rep.get("error", ""))[:200]))
    check("%s: source not changed, no job folder left" % label, digest(src) == before and
          (not os.path.isdir(TMP) or os.listdir(TMP) == []))
    new = [o for o in bpy.data.objects if o not in objects_before]
    result = bpy.data.objects.get(rep.get("name", ""))
    if result is None or len(new) != 1:
        check("%s: exactly one new object" % label, False, str([o.name for o in new]))
        return None, rep
    topo = topology(result.data)
    stats = ops.last_stats()
    used = bool(stats["quad"].get("used", True))
    if expect == "quads":
        check("%s: a quad mesh" % label, used and rep.get("quads") is True and topo["quads"] > 0, str(rep.get("messages", [])[:1])[:200])
    else:
        check("%s: quads not possible, triangles given with the reason" % label, not used and topo["quads"] == 0
              and "Quads were not possible here" in rep["messages"][0][1], str(rep.get("messages", [])[:1])[:300])
    check("%s: only quads and triangles, no edge with 3+ faces" % label, topo["other"] == 0 and topo["many"] == 0, str(topo))
    mark = json.loads(result.get(const.RESULT_PROPERTY, "{}"))
    check("%s: result marked with the Lite marker, target %d" % (label, const.LITE_FACES),
          mark.get("faces") == topo["faces"] and mark.get("target") == const.LITE_FACES and "requad" not in result.keys(), str(mark)[:120])
    check("%s: source hidden, result active" % label, src.hide_get() and bpy.context.view_layer.objects.active is result)
    return result, dict(rep, topo=topo, stats=stats)


# ---------------------------------------------------------------------------------------------- identity, settings
empty_scene()
check("extension id, version, name", const.ADDON_ID == LITE_ID and const.VERSION == "1.0.2" and
      const.STORE_NAME == "ReQuad Lite - Quad Remesher for AI Meshes (Free)" and const.ADDON_NAME == "ReQuad Lite",
      "%s %s %s" % (const.ADDON_ID, const.VERSION, const.STORE_NAME))
man = open(os.path.join(os.path.dirname(const.__file__), "blender_manifest.toml"), encoding="utf-8").read()
check("manifest: GPL-3.0-or-later, 4 platforms, website", 'license = ["SPDX:GPL-3.0-or-later"]' in man and
      'platforms = ["macos-arm64", "macos-x64", "linux-x64", "windows-x64"]' in man and "github.com/mendbox/requad-lite" in man)
check("own names: settings, operators, result marker, temp variable", const.SETTINGS == "requad_lite" and
      const.OPERATOR == "requad_lite" and const.RESULT_PROPERTY == "requad_lite" and const.TMP_ENV == "REQUAD_LITE_TMP"
      and const.TAB == "ReQuad Lite")
check("face count fixed at 5,000 (min = max = default)", const.LITE_FACES == const.MIN_FACES == const.MAX_FACES ==
      const.DEFAULT_FACES == 5000 and runmod.LITE_FACES == 5000)
p = settings()
check("no face count, fallback or inner-layer setting; source hidden by default",
      not hasattr(p, "faces") and not hasattr(p, "tri_fallback") and not hasattr(p, "remove_hidden") and p.hide_source)
check("full version link", const.FULL_URL == FULL_URL)
check("the remesher has a build for this system", ops.unavailable(refresh=True) == "", ops.unavailable())
check("panel registered in its own tab", hasattr(bpy.types, "REQUAD_LITE_PT_panel") and
      bpy.types.REQUAD_LITE_PT_panel.bl_category == "ReQuad Lite")
clamped = runmod.lite_clamp(dict(budget=50000, tri_fallback=False, remove_hidden=False, binding="x"))
check("worker clamp: 5,000 faces, fallback on, inner layers skipped", clamped == dict(
    budget=5000, tri_fallback=True, remove_hidden=True, binding="x"), str(clamped))
adv = runmod.advice("53% of the surface is thinner than one quad at this budget", {"thin_share": 0.53}, 5000)
check("advice points to the full version", adv.startswith("The full version builds higher face counts"), adv)


class Layout:
    """Records what a panel draws (background mode cannot draw panels)."""

    def __init__(self, log):
        self.log, self.enabled, self.scale_y = log, True, 1.0

    def _sub(self, *a, **k):
        return Layout(self.log)

    box = column = row = _sub

    def label(self, text="", icon="NONE"):
        self.log.append(("label", text))

    def prop(self, data, name, **k):
        self.log.append(("prop", name))

    def operator(self, idname, **k):
        self.log.append(("operator", idname))
        ref = types.SimpleNamespace()
        self.log.append(("ref", ref))
        return ref

    def separator(self, **k):
        pass

    def progress(self, **k):
        self.log.append(("progress", k.get("text")))


def draw_panel():
    log = []
    panel = types.SimpleNamespace(layout=Layout(log))
    ctx = types.SimpleNamespace(mode=bpy.context.mode, scene=bpy.context.scene, view_layer=bpy.context.view_layer,
                                region=types.SimpleNamespace(width=320),
                                preferences=types.SimpleNamespace(system=types.SimpleNamespace(ui_scale=1.0)))
    ui.QRLITE_PT_panel.draw(panel, ctx)
    return log


src = blob()
log = draw_panel()
labels = " ".join(t for k, t in log if k == "label")
props = [t for k, t in log if k == "prop"]
opers = [t for k, t in log if k == "operator"]
url = [r for (k, r) in log if k == "ref" and getattr(r, "url", None)]
check("panel: 'Faces: 5,000 (Lite)' and the line about the cap", "Faces: 5,000 (Lite)" in labels and
      "Lite makes 5,000-face results" in labels and "5,000 to 50,000" in labels, labels[:200])
check("panel: full-version button opens the offer popup, not a direct link",
      "requad_lite.full_only" in opers and not any(r.url == FULL_URL for r in url))
check("panel: Remesh to Quads button, only the hide-source switch", "requad_lite.remesh" in opers and props == ["hide_source"],
      str(props))

# ---------------------------------------------------------------------------------------------- jobs
# cancel: the worker is slowed down by the test hook, Cancel kills it, nothing changes
os.environ["AI_ASSET_DEBUG_SLEEP"] = "60"
before = digest(src)
objects_before = set(bpy.data.objects)
res = run(OP.remesh)
job = ops.current_job()
wait_job(until=lambda: "progress" in job.events, timeout=120)
pid = job.proc.pid
running = alive(pid)
run(OP.cancel)
t0 = time.perf_counter()
while alive(pid) and time.perf_counter() - t0 < 5:
    time.sleep(0.02)
del os.environ["AI_ASSET_DEBUG_SLEEP"]
check("cancel: worker ran, dead within 5 s, nothing changed", res == {"FINISHED"} and running and not alive(pid)
      and job.state == "cancelled" and set(bpy.data.objects) == objects_before and digest(src) == before
      and not ops.tick() and not src.hide_get(), "%.2f s" % (time.perf_counter() - t0))

# blob: 82k triangles to 5,000 faces
result, rep = remesh(src, "blob")
if result is not None:
    t = rep["topo"]
    check("blob: within 5 % of 5,000 faces, >= 95 % quads, closed", within(t["faces"], 5000) and
          t["quads"] >= 0.95 * t["faces"] and t["open_edges"] == 0, str(t))
    lines = " | ".join(rep.get("lines", []))
    check("blob: report gives faces, quads, shape, time", all(w in lines for w in ("Faces: ", "Quads: ", "Shape: ", "Time: "))
          and "(target 5,000)" in lines, lines[:200])

# the limits hold in the worker even when the job file asks for more (a patched or older add-on)
Job = jobmod.Job
real_start = Job.start


def greedy_start(self, job, *a, **k):
    job = dict(job)
    job["options"] = dict(job["options"], budget=20000, tri_fallback=False, remove_hidden=False)
    return real_start(self, job, *a, **k)


empty_scene()
pl = plate()
Job.start = greedy_start
try:
    result, rep = remesh(pl, "thin plate, job file asks 20,000 faces and no fallback", expect="tris")
finally:
    Job.start = real_start
if result is not None:
    t = rep["topo"]
    check("worker enforced: about 5,000 faces, triangle fallback given", within(t["faces"], 5000) and
          rep["stats"]["budget"] == 5000, "%d faces, budget %s" % (t["faces"], rep["stats"].get("budget")))
    check("thin: the reason names the full version", "thinner than one quad" in rep["messages"][0][1] and
          "full version" in rep["messages"][0][1], rep["messages"][0][1][-200:])

# an AI-generated model (Meshy boar)
if os.path.isfile(BOAR):
    empty_scene()
    bpy.ops.import_scene.gltf(filepath=BOAR)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in bpy.context.scene.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    boar = only(bpy.context.view_layer.objects.active)
    result, rep = remesh(boar, "boar (Meshy)")
    if result is not None:
        t, dev = rep["topo"], rep["stats"]["deviation"]
        check("boar: within 5 % of 5,000 faces, >= 80 % quads, shape p99 <= 0.5 %", within(t["faces"], 5000) and
              t["quads"] >= 0.8 * t["faces"] and dev["p99"] <= 0.5, "%d faces, %.3f quads, p99 %.3f" % (
                  t["faces"], t["quads"] / max(1, t["faces"]), dev["p99"]))
else:
    check("boar test model present", False, BOAR)

# ---------------------------------------------------------------------------------------------- coexistence
if paid_on:
    paid = importlib.import_module(PAID)
    pops = importlib.import_module(PAID + ".ops")
    pconst = importlib.import_module(PAID + ".const")
    check("both enabled from the user folder at startup", both_at_start)
    empty_scene()
    if not hasattr(bpy.types.Scene, "requad"):
        paid.register()             # the factory reset of empty_scene() switched the user add-ons off
    check("both on: both settings, both operator sets, both panels", hasattr(bpy.context.scene, "requad") and
          hasattr(bpy.context.scene, "requad_lite") and hasattr(bpy.ops.requad, "remesh") and
          hasattr(bpy.ops.requad_lite, "remesh") and hasattr(bpy.types, "REQUAD_PT_panel") and
          hasattr(bpy.types, "REQUAD_LITE_PT_panel") and bpy.types.REQUAD_PT_panel.bl_category != bpy.types.REQUAD_LITE_PT_panel.bl_category)
    check("both on: the paid face count setting is still there", hasattr(bpy.context.scene.requad, "faces") and
          bpy.context.scene.requad.faces == 10000)
    s = blob("Both")
    result, rep = remesh(s, "both on: Lite job")
    # the paid add-on's own job on the same source, at 10,000 faces
    only(s)
    bpy.context.scene.requad.faces = 10000
    objs = set(bpy.data.objects)
    res = run(bpy.ops.requad.remesh)
    ok = wait_job(tick=pops.tick)
    prep = json.loads(bpy.context.scene.requad.report or "{}")
    pres = bpy.data.objects.get(prep.get("name", ""))
    check("both on: the paid job still works (about 10,000 faces, its own marker)", res == {"FINISHED"} and ok and
          prep.get("ok") and pres is not None and within(len(pres.data.polygons), 10000) and "requad" in pres.keys()
          and "requad_lite" not in pres.keys(), str(prep.get("lines", prep.get("error")))[:200])
    check("both on: the Lite report was not touched by the paid job", report().get("name") == (result.name if result else None))
    addon.unregister()
    check("Lite switched off: the paid add-on is untouched", not hasattr(bpy.types.Scene, "requad_lite") and
          hasattr(bpy.types.Scene, "requad") and hasattr(bpy.types, "REQUAD_PT_panel"))
    addon.register()
    check("Lite switched on again", hasattr(bpy.types.Scene, "requad_lite") and hasattr(bpy.types, "REQUAD_LITE_PT_panel"))
    paid.unregister()
    check("paid switched off: Lite is untouched", not hasattr(bpy.types.Scene, "requad") and
          not hasattr(bpy.types, "REQUAD_PT_panel") and hasattr(bpy.types.Scene, "requad_lite") and
          hasattr(bpy.types, "REQUAD_LITE_PT_panel") and hasattr(bpy.types, "REQUAD_LITE_OT_remesh") and
          ops._on_load_pre in bpy.app.handlers.load_pre and report().get("name") == (result.name if result else None))
    paid.register()
    check("paid switched on again, both sets of names there", hasattr(bpy.types.Scene, "requad") and
          hasattr(bpy.types, "REQUAD_PT_panel") and hasattr(bpy.types, "REQUAD_LITE_PT_panel") and
          pops._on_load_pre in bpy.app.handlers.load_pre and ops._on_load_pre in bpy.app.handlers.load_pre)
else:
    print("NOTE paid ReQuad not enabled: coexistence checks skipped", flush=True)

finish()
