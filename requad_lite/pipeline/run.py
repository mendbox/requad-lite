# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole job of this product, in the background worker: read the object, clean it, build the quad mesh, measure
it, write the result file. `run(job, emit)` is called by worker.py; `emit(event, **fields)` talks to the add-on.

Everything that makes the mesh is the code shared with AssetBake (gather, preclean, quads, hybrid, imclean, tris,
measure: see ../SHARED.json). This file is this product's own: it only strings those steps together and words the
report. A quad mesh that does not pass the shared result check is NOT handed out. The user then gets a triangle
mesh of the same face count (AssetBake's Game builder: Decimate with its repair passes) and the reason in plain
words, or, with that option off, no object and the reason.
"""
import json
import time
import traceback

import bmesh
import bpy
import numpy as np

from . import QUAD_MAX_SOURCE_TRIS, gather, lowmesh, measure, preclean, quads, tris, util

MIN_FACES = quads.MIN_BUDGET
MAX_FACES = 50000                # the full version's range; Lite always gets LITE_FACES
LITE_FACES = 5000
DENSIFY_MARGIN = 3.0             # a source is subdivided until it has more than this many triangles per target face
THIN_NOTE = 0.02                 # thin share above which the report explains the triangles
# A refused quad layout often comes out clean a few % away: the remesher's layout changes with the face count, and
# on Linux its floating point differs a little from macOS/Windows (2026-11-20: the "nonmanifold" test failed on
# Linux at 9,000, 10,000 and 13,000 faces and passed at 8,000, 9,500, 10,500 and 11,000; 10,300 gave quads with an 8-edge hole). So before handing out
# triangles, the quad attempt is repeated at these budgets; the result stays near the face count asked for.
RETRY_FACTORS = (0.95, 1.05)
# reasons a nearby face count cannot change (size limits, thin walls, a missing build)
NO_RETRY = ("nothing to remesh", "the limit of this mode", "thinner than one quad", "no build for this system",
            "could not be loaded", "stopped with an error")   # an error does not go away a few % away
# progress bar positions of the steps the shared code names
STEPS = {"Reading the wall thickness": 0.18, "Looking for hidden surface": 0.26, "Building quads": 0.34,
         "Checking the quad mesh": 0.66, "Building quads, second attempt": 0.72,
         "Reducing the source": 0.82, "Decimating to the budget": 0.86}


class UserError(Exception):
    """A problem the user can act on; the text is shown in the panel as it is."""


def number(n):
    return "{:,}".format(int(n))


def densify(src, need):
    """Split every triangle in four (the shape does not change) until the mesh has more than `need` triangles.
    Returns the number of rounds."""
    rounds = 0
    while 0 < util.tri_count(src.data) <= need:                # ends: every round gives four times the triangles
        bm = bmesh.new()
        bm.from_mesh(src.data)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.to_mesh(src.data)
        bm.free()
        src.data.update()
        rounds += 1
    return rounds


def advice(reason, numbers, budget):
    """Lite: the full version's advice, said as what the full version allows."""
    text = _full_advice(reason, numbers, budget)
    return text.replace("Try a higher face count", "The full version builds higher face counts", 1).replace(
        "Try another face count", "The full version can try another face count", 1)


def _full_advice(reason, numbers, budget):
    """What to try after a refused mesh."""
    if numbers.get("thin_share", 0.0) > quads.MAX_THIN or "thinner than one quad" in reason:
        if budget < MAX_FACES:
            return ("Try a higher face count (%s or more): the quads get smaller and fit thinner walls. Models "
                    "made mostly of thin sheets (cloth, leaves, plates) do not suit this method." % number(
                        min(MAX_FACES, max(budget * 2, budget + 5000))))
        return "This model is mostly thin sheets (cloth, leaves, plates); this method does not suit it."
    other = [b for b in (int(round(budget * 1.3, -3)), int(round(budget * 0.8, -3))) if MIN_FACES <= b <= MAX_FACES]
    return "Try another face count (%s): the quad layout changes with it." % " or ".join(number(b) for b in other)


def report_lines(numbers, dev, verts, budget, seconds):
    faces, n_quads, n_tris = numbers["faces"], numbers["quads"], numbers["face_tris"]
    return [
        "Faces: %s (target %s)" % (number(faces), number(budget)),
        "Quads: %s (%d %%), triangles: %s" % (number(n_quads), round(100.0 * n_quads / max(1, faces)), number(n_tris)),
        "Vertices: %s" % number(verts),
        "Shape: 99 %% of the measured points within %.2f %% of the model size, largest measured gap %.2f %%" % (
            dev["p99"], dev["max"]),
        "Time: %d s" % round(seconds),
    ]


def report_messages(numbers, notes, budget, densified, tris_in):
    out = []
    faces = numbers["faces"]
    if not numbers.get("used", True):
        what = ("The source already has fewer triangles than the face count you asked for, so this result is the "
                "cleaned source as triangles, not reduced." if numbers.get("kept_as_is") else
                "This result is a triangle mesh with the face count you asked for, made by decimating the source.")
        out.append(["WARNING", "Quads were not possible here: %s. %s %s" % (
            numbers["reason"], what, advice(numbers["reason"], numbers, budget))])
    retried = numbers.get("retried")
    if retried and numbers.get("used", True):
        out.append(["INFO", "The quad layout at %s faces was not clean (%s), so it was built at %s faces instead." % (
            number(retried["first"]), retried["reason"], number(retried["used"]))])
    # after a retry the mesh was aimed at the retry budget; the INFO line above already says so
    ref = retried["used"] if retried and numbers.get("used", True) else budget
    if abs(faces - ref) > quads.TOLERANCE * ref and not numbers.get("kept_as_is"):
        out.append(["WARNING", "The face count is %d %% %s the target." % (
            round(100.0 * abs(faces - ref) / ref), "over" if faces > ref else "under")])
    thin = numbers.get("thin_share") or 0.0
    if thin > THIN_NOTE and numbers.get("used", True):
        out.append(["INFO", "%d %% of the surface is thinner than one quad at this face count. It was built from "
                            "triangles and welded to the quads. The full version's higher face counts give more quads there." % round(
                                100 * thin)])
    hidden = numbers.get("hidden_removed_share") or 0.0
    if hidden:
        out.append(["INFO", "Inner layers that cannot be seen from outside (%d %% of the source surface) were left "
                            "out." % round(100 * hidden)])
    if densified and numbers.get("used", True):
        out.append(["INFO", "The source has %s triangles, fewer than the result needs to be built from. It was "
                            "subdivided first; its shape did not change." % number(tris_in)])
    if notes.get("modifiers_applied"):
        out.append(["INFO", "The source's modifiers were applied for the result, as seen in the viewport."])
    if notes.get("rigged") or notes.get("shape_keys"):
        out.append(["INFO", "The source is rigged or has shape keys. Armatures are ignored (rest pose); weights "
                            "and shape keys are not carried over."])
    out.append(["INFO", "The result has no UV map and no materials."])
    return out


def lite_clamp(options):
    """Lite limits, applied in the worker whatever the job file says: one face count, both switches on."""
    out = dict(options)
    out["budget"] = LITE_FACES
    out["tri_fallback"] = True
    out["remove_hidden"] = True
    return out


def run(job, emit):
    t0 = time.perf_counter()
    options = lite_clamp(job["options"])
    budget = int(options["budget"])
    state = dict(fraction=0.0)

    def progress(text, fraction=None):
        state["fraction"] = max(state["fraction"], STEPS.get(text, 0.0) if fraction is None else fraction)
        emit("progress", fraction=round(state["fraction"], 4), text=text)

    if not MIN_FACES <= budget <= MAX_FACES:
        raise UserError("The face count must be between %s and %s." % (number(MIN_FACES), number(MAX_FACES)))
    progress("Reading the object", 0.01)
    objects, notes = gather.load_sources(job)
    if not objects:
        raise UserError("Nothing to work on: the object is not a mesh.")
    names = job["names"]                                     # result names: {"quads": ..., "tris": ...}
    src = gather.join(objects, names["quads"] + "_source")
    tris_in = util.tri_count(src.data)
    if tris_in == 0:
        raise UserError("The object has no faces.")
    if tris_in > QUAD_MAX_SOURCE_TRIS:
        raise UserError("The object has %s triangles%s. The limit is %s: decimate it first (Modifiers > Generate > "
                        "Decimate), apply the modifier and run again." % (
                            number(tris_in), " with its modifiers" if notes.get("modifiers_applied") else "",
                            number(QUAD_MAX_SOURCE_TRIS)))
    try:
        scale, centre = gather.normalise(src)
    except RuntimeError:
        raise UserError("The object has no size: all its vertices are in one place.")
    progress("Cleaning the source (%s triangles)" % number(tris_in), 0.05)
    pre, _ = preclean.preclean(src)
    if util.tri_count(src.data) == 0:
        raise UserError("The object has no faces with an area.")
    # the quad builder works from a source that is denser than the result (it refuses anything else)
    # (at most 12 triangles per target face come out of it: 600,000 at the largest target)
    # The triangle mesh given when quads fail is made from the source as it was, not from the subdivided one
    # (decimating a subdivided copy of a 5,000-triangle model to 10,000 triangles would only make it heavier).
    coarse, densified = None, 0
    if util.tri_count(src.data) <= 2 * budget:
        coarse = util.copy_object(src, names["quads"] + "_coarse")
        densified = densify(src, int(DENSIFY_MARGIN * budget))

    known_objects, known_meshes = set(bpy.data.objects), set(bpy.data.meshes)
    reason, first = None, None
    n_work = util.tri_count(src.data)
    # a retry budget the source cannot be remeshed to ("nothing to remesh") is left out
    tries = [budget] + [b for b in (int(round(budget * k)) for k in RETRY_FACTORS)
                        if MIN_FACES <= b <= MAX_FACES and n_work > 2 * b]
    for n_try, b_try in enumerate(tries):
        if n_try:
            # the refused attempt's leftovers go before the next one starts
            quads._remove_leftovers(known_objects, known_meshes)
            progress("Quad layout not clean: trying %s faces" % number(b_try), 0.72 + 0.03 * n_try)
        reason = None
        try:
            quads.load_binding(options.get("binding"))
            ob, numbers = quads.quad_mesh(src, b_try, names["quads"], progress,
                                          drop_hidden=bool(options.get("remove_hidden", True)))
            numbers["used"] = True
            if n_try:
                numbers["retried"] = dict(first=budget, used=b_try, reason=first[0])
        except quads.Fallback as ex:
            reason, numbers = str(ex), dict(ex.numbers)
            if "no build for this system" in reason or "could not be loaded" in reason:
                raise UserError("Cannot run here: %s." % reason)
        except Exception as ex:                              # noqa: whatever the remesher or the repair steps raise
            traceback.print_exc()
            reason, numbers = "the quad remesher stopped with an error (%s: %s)" % (type(ex).__name__, ex), {}
        if reason is None:
            break
        if first is None:
            first = (reason, numbers)                        # the report words the attempt at the face count asked for
        if any(k in reason for k in NO_RETRY):
            break
    if reason is not None:
        reason, numbers = first
    if reason is not None:
        if not options.get("tri_fallback", True):
            raise UserError("No clean quad mesh at %s faces: %s. Nothing was changed. %s" % (
                number(budget), reason, advice(reason, numbers, budget)))
        # whatever the refused attempt left behind must not stay in the result file
        quads._remove_leftovers(known_objects, known_meshes)
        progress("Quads not possible here: building triangles", 0.8)
        if coarse is not None and coarse.name not in bpy.data.objects:
            coarse = None
        ob, _, low_stats = lowmesh.build_game(coarse or src, budget, names["tris"], src_bvh=None, drop_hidden=False,
                                              progress=progress)
        # the same kind of object as a quad result: bare geometry (the decimated copy still carries the source's
        # UV maps, colours, materials and custom normals, stretched by the decimation)
        me = ob.data
        util.clear_custom_normals(ob)
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
        while me.color_attributes:
            me.color_attributes.remove(me.color_attributes[0])
        me.materials.clear()
        n = util.tri_count(ob.data)
        numbers.pop("hidden_removed_share", None)            # the triangle mesh is made with every layer kept
        numbers = dict(numbers, used=False, reason=reason, faces=n, quads=0, face_tris=n, quad_share=0.0, tri_share=1.0,
                       kept_as_is=bool(low_stats.get("under_budget")),
                       decimate=dict((k, v) for k, v in low_stats.items() if k != "ghost"))
    ghost = numbers.pop("ghost", None)

    progress("Measuring the shape", 0.9)
    bpy.context.view_layer.update()
    src_bvh = measure.bvh_of(src, bpy.context.evaluated_depsgraph_get())
    low = tris.triangulated_copy(ob, ob.name + "_measure")
    dev = measure.deviation(src, src_bvh, low, ghost=ghost)
    del src_bvh
    util.remove_object(low)

    util.shade_smooth(ob.data)
    origin = np.array(job["origin"], np.float64)
    util.set_vert_coords(ob.data, util.vert_coords(ob.data) / scale + centre - origin)
    ob.location = origin
    ob.name = ob.data.name = names["quads" if numbers["used"] else "tris"]
    seconds = time.perf_counter() - t0
    mark = dict(kind="quads" if numbers["used"] else "triangles", faces=numbers["faces"], quads=numbers["quads"],
                triangles=numbers["face_tris"], target=budget,
                topology=tris.topology_hash(ob.data))
    ob[options["result_property"]] = json.dumps(mark)

    progress("Saving the result", 0.97)
    bpy.data.libraries.write(job["result_blend"], {ob}, fake_user=False)
    plain = {k: v for k, v in numbers.items() if not isinstance(v, np.ndarray)}
    return dict(objects=[ob.name], lines=report_lines(numbers, dev, len(ob.data.vertices), budget, seconds),
                messages=report_messages(numbers, notes, budget, densified, tris_in),
                quad=plain, deviation=dev, verts=len(ob.data.vertices), budget=budget, densified=densified,
                source=dict(triangles=tris_in, triangles_used=util.tri_count(src.data), preclean=pre, notes=notes),
                seconds=round(seconds, 1))
