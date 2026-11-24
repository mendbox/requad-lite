# SPDX-License-Identifier: GPL-3.0-or-later
# SHARED WITH ASSETBAKE: copied by tools/sync_shared.py from aiasset/ai_asset_maker/pipeline/quads.py - do not edit here.
"""Step 3, Quad-dominant mode: quads where the model is thick enough, triangles on thin parts, one welded mesh.

The method and its limits come from the research (Findings 10 and 11): hybrid.py builds the mesh, a result check
decides whether it may be handed out. When the check fails, when a repair loop runs into its round limit, when
most of the surface is thin, or when anything goes wrong, a Game asset is built instead and the reason is given
in plain words. The user never gets a half-repaired quad mesh.

The budget counts FACES here (quads and triangles together). A game engine splits every quad in two, so the
asset has up to twice as many triangles as faces; the report gives both numbers.

Hidden surface is not removed in this mode: the quad remesher works on the whole source. One exception: a source
that reads as mostly thin and has a fifth or more of its surface in inner layers that nothing outside can see (a
TRELLIS.2 crust: a second skin under the visible one) is read again without those layers, with the openings closed
(hybrid.hidden_layers, hybrid.close_cuts), when "Remove hidden surface" is ticked.
"""
import importlib
import math
import sys
import time
import traceback

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from . import QUAD_MAX_SOURCE_TRIS, lowmesh, tris, util

MIN_BUDGET = 5000                # below this the quad edge is so long that nearly every model falls back (Finding 11)
ADVISED_BUDGET = 10000           # the budget the method was tuned and gated on
MAX_SOURCE_TRIS = QUAD_MAX_SOURCE_TRIS   # one number for the panel and the worker (pipeline/__init__.py)
MAX_THIN = 0.5                   # more thin surface than this: the result would be mostly triangles
MIN_HIDDEN = 0.2                 # a mostly-thin source with at least this much surface in inner layers is read again without them
TOLERANCE = 0.05                 # the face count is within 5 % of the budget, or the report says so
MODULE = "im_remesh"
# Crease angle handed to Instant Meshes, first and second attempt. 0 (every vertex a crease vertex) is what every
# research result was made with; -1 (creases off) was measured against it on 17 models at three budgets: 27 of 33
# runs kept their quads against 26 of 33, with the same quad shares, so neither is better. Each fails on OTHER
# models, which is what the second attempt uses (README, "Crease angle and the second attempt").
CREASE_ATTEMPTS = (0.0, -1.0)

_binding = None


class Fallback(Exception):
    """Quad-dominant is not possible for this asset; str() is the reason in plain words."""

    def __init__(self, reason, numbers=None):
        Exception.__init__(self, reason)
        self.numbers = numbers or {}


def load_binding(folder):
    """Import the compiled remesher from the extension's vendor folder (worker only). Raises Fallback."""
    global _binding
    if _binding is not None:
        return _binding
    if not folder:
        raise Fallback("the quad remesher has no build for this system")
    try:
        if folder not in sys.path:
            sys.path.insert(0, folder)
        _binding = importlib.import_module(MODULE)
    except Exception as ex:                                  # noqa: ImportError, OSError from the loader, ...
        traceback.print_exc()
        raise Fallback("the quad remesher could not be loaded on this system (%s: %s)" % (type(ex).__name__, ex))
    from . import imclean
    imclean.bind(_binding)
    return _binding


def source_arrays(src):
    """Triangles of the working mesh as float32 coordinates and uint32 corner indices (what the remesher takes)."""
    bm = bmesh.new()
    me = None
    try:
        bm.from_mesh(src.data)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        me = bpy.data.meshes.new("quad_source")
        bm.to_mesh(me)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        corner = np.empty(len(me.polygons) * 3, np.int32)
        me.polygons.foreach_get("vertices", corner)
    finally:
        bm.free()
        if me is not None:
            bpy.data.meshes.remove(me)
    return np.ascontiguousarray(co.reshape(-1, 3)), np.ascontiguousarray(corner.reshape(-1, 3).astype(np.uint32))


def plain_reasons(R, chk, limits):
    """Why the quad mesh is not handed out, in words for the result box (most telling reason first)."""
    out = []
    thin = R.get("thin_area_share", 0.0)
    if thin > MAX_THIN:
        out.append("%d %% of the surface is thinner than one quad at this budget, so the result would be mostly "
                   "triangles" % round(100 * thin))
    if chk["parts_result"] > chk["parts_source"]:
        out.append("the quad mesh fell into more pieces than the source (%d instead of %d)" % (
            chk["parts_result"], chk["parts_source"]))
    if chk["open_edges_new"]:
        out.append("the quad mesh has %d open edges where the source is closed" % chk["open_edges_new"])
    if chk["nonmanifold_edges_new"]:
        out.append("the quad mesh has %d edges shared by more than two faces" % chk["nonmanifold_edges_new"])
    if chk["dev_all"].get("uncovered_share", 0.0) > 0.005:
        out.append("%.2f %% of the source surface is not covered by the quad mesh (the limit is 0.5 %%)" % (
            100 * chk["dev_all"]["uncovered_share"]))
    if chk["stray_area_share"] > 0.005:
        out.append("%.2f %% of the quad mesh lies away from the source surface (the limit is 0.5 %%)" % (
            100 * chk["stray_area_share"]))
    if chk["collapsed_area_share"] > 0.005:
        out.append("%.2f %% of the quad mesh is a collapsed double layer (the limit is 0.5 %%)" % (
            100 * chk["collapsed_area_share"]))
    edge = R["plan"]["quad_edge"]
    if chk["dev_max"] > 3.0 * edge:
        out.append("one spot of the quad mesh is %.1f quad edges away from the source (the limit is 3)" % (
            chk["dev_max"] / edge))
    out.extend("the " + text for text in limits)
    return out


def seam_problem(R):
    """The seam between the quads and the thin triangles is locked while the thin part is decimated (the vertices of
    the quads must not move or disappear). A reason in words when a run shows otherwise, else ""."""
    att = R.get("attach") or {}
    seam = {}
    for key in ("seam_verts_before", "seam_verts_after", "seam_verts_moved"):
        seam[key] = att.get(key, R.get(key))
    if seam["seam_verts_before"] is None:
        return ""                                            # no thin part, no seam
    if seam["seam_verts_after"] != seam["seam_verts_before"] or seam["seam_verts_moved"]:
        return "the seam between the quads and the thin parts did not stay locked (%s of %s seam vertices moved or " \
               "lost)" % (seam["seam_verts_moved"] or abs(seam["seam_verts_before"] - seam["seam_verts_after"]),
                          seam["seam_verts_before"])
    return ""


def _numbers(R, chk=None):
    """What the report keeps about a quad attempt (plain numbers only)."""
    out = dict(faces=R["faces"], quads=R["quads"], face_tris=R["tris"], quad_share=R["quad_share"],
               tri_share=R["tri_share"], thin_share=R["thin_area_share"],
               thin_share_planned=R["thin_area_share_planned"], quad_edge=R["plan"]["quad_edge"],
               target_runs=len(R.get("target_runs", [])), target_hit=bool(R.get("target_hit", True)),
               seam_tris=R.get("stitch", {}).get("strip_tris", 0),
               seam_verts=(R.get("attach") or {}).get("seam_verts_before"),
               seam_verts_moved=(R.get("attach") or {}).get("seam_verts_moved"),
               prune_rounds=(R.get("prune") or {}).get("rounds"), seal_rounds=(R.get("seal") or {}).get("rounds"))
    if chk is not None:
        out.update(parts_source=chk["parts_source"], parts_result=chk["parts_result"],
                   open_edges_new=chk["open_edges_new"], nonmanifold_edges_new=chk["nonmanifold_edges_new"],
                   uncovered_share=chk["dev_all"].get("uncovered_share", 0.0), stray_share=chk["stray_area_share"],
                   collapsed_share=chk["collapsed_area_share"], check_max=chk["dev_max"],
                   check_reasons=list(chk["reasons"]))
    return out


def _edge_counts(faces):
    """(edges used by three or more faces, edges used by exactly one face)."""
    use = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            k = (a, b) if a < b else (b, a)
            use[k] = use.get(k, 0) + 1
    return sum(c > 2 for c in use.values()), sum(c == 1 for c in use.values())


def _opposite(f, g):
    """True when g is f with the corners in the reverse cyclic order (the same polygon facing the other way)."""
    if len(f) != len(g):
        return False
    r = list(reversed(g))
    i = r.index(f[0])
    return r[i:] + r[:i] == list(f)


def drop_duplicate_faces(S, co, faces):
    """Faces that share the same set of vertices (two triangles on the same three points) are one face: Blender's own
    validate() in the glTF exporter drops all but one of them, so the asset and the GLB would differ. Keep ONE per
    set, deterministically: the one whose normal looks the way the source surface looks at that spot, the earlier
    one when both do (or neither). Returns (faces, number removed)."""
    groups = {}
    for i, f in enumerate(faces):
        groups.setdefault(tuple(sorted(f)), []).append(i)
    drop = set()
    for ids in groups.values():
        if len(ids) < 2:
            continue
        if len(ids) == 2 and _opposite(faces[ids[0]], faces[ids[1]]):
            drop.update(ids)                         # a face and its back side: a zero-thickness skin, both go
            continue
        best, best_score = ids[0], None
        for i in ids:
            f = faces[i]
            p = co[f]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if len(f) == 4:
                n = n + np.cross(p[2] - p[0], p[3] - p[0])
            _, nrm, _, _ = S.bvh.find_nearest(Vector(p.mean(axis=0).tolist()))
            score = 1 if nrm is not None and float(np.dot(n, np.array(nrm[:]))) > 0 else 0
            if best_score is None or score > best_score:
                best, best_score = i, score
        drop.update(i for i in ids if i != best)
    if not drop:
        return faces, 0
    return [f for i, f in enumerate(faces) if i not in drop], len(drop)


def quad_mesh(src, budget, name, progress, drop_hidden=True):
    """The quad-dominant mesh of `src` as (object, numbers), or raise Fallback. numbers["ghost"]: the triangles of
    inner layers that were left out (for the deviation measure), or None."""
    from . import hybrid as H
    C = H.C
    n_src = util.tri_count(src.data)
    # the budget counts faces: a quad is two triangles, so compare like with like (the source's triangles against the
    # triangles the budget stands for). A source at or under that has nothing to remesh: the result would not be lighter.
    if n_src <= 2 * budget:
        raise Fallback("the source has %s triangles, which is no more than the %s-face budget stands for (about %s "
                       "triangles), so there is nothing to remesh" % ("{:,}".format(n_src), "{:,}".format(budget),
                                                                      "{:,}".format(2 * budget)))
    if n_src > MAX_SOURCE_TRIS:
        raise Fallback("the source has more than %s triangles, the limit of this mode. To get quads, decimate the "
                       "source in Blender first (Modifiers > Decimate, down to under %s triangles), apply the "
                       "modifier and run Quad-dominant again" % ("{:,}".format(MAX_SOURCE_TRIS),
                                                                  "{:,}".format(MAX_SOURCE_TRIS)))
    progress("Reading the wall thickness")
    v, f = source_arrays(src)
    S, T = C.Src(v, f), H.Topo(v, f)
    # the plan alone says whether most of the surface is thin: then the long part of the work is skipped
    th, edge, body, thinp, info = H.plan(S, T, budget, dict(H.DEF))
    planned = 1.0 - info["body_share"]
    skin = dict(hidden_removed_share=0.0, ghost=None)
    if planned > MAX_THIN and drop_hidden:
        # A crust (TRELLIS.2): the seen skin has a second skin right under it, so every wall reads as thin. Inner layers
        # that nothing outside can see are left out, the holes that leaves are closed and the thickness is read again
        # on what is seen. Only on a source that would fall back anyway, so every source that kept its quads before is
        # read exactly as before.
        progress("Looking for hidden surface")
        t0 = time.perf_counter()
        hidden, layers = H.hidden_layers(S, T, budget)
        skin["layers"] = layers
        skin["thin_share_with_hidden"] = round(planned, 4)
        if layers["hidden_share"] >= MIN_HIDDEN:
            ghost = v[f[hidden].astype(np.int64)].astype(np.float64)
            keep = f[~hidden].astype(np.int64)
            used = np.zeros(len(v), bool)
            used[keep.ravel()] = True
            v2 = np.ascontiguousarray(v[used])
            f2 = (np.cumsum(used) - 1)[keep]
            T2 = H.Topo(v2, f2)
            v2, f2, made, layers["closing"] = H.close_cuts(T2, H.cut_edges(T2, np.flatnonzero(used), T))
            v2 = np.ascontiguousarray(v2.astype(np.float32))
            f2 = np.ascontiguousarray(f2.astype(np.uint32))
            S2, T2 = C.Src(v2, f2), H.Topo(v2, f2)
            T2.made = made                                   # the lids: surface that is not in the file
            plan2 = H.plan(S2, T2, budget, dict(H.DEF))
            layers["thin_share_seen"] = round(1.0 - plan2[4]["body_share"], 4)
            if 1.0 - plan2[4]["body_share"] <= MAX_THIN:
                v, f, S, T = v2, f2, S2, T2
                th, edge, body, thinp, info = plan2
                planned = 1.0 - info["body_share"]
                skin.update(hidden_removed_share=layers["hidden_share"], ghost=ghost)
            del plan2
        layers["seconds"] = round(time.perf_counter() - t0, 1)
    if planned > MAX_THIN:
        raise Fallback("%d %% of the surface is thinner than one quad at this budget, so the result would be mostly "
                       "triangles" % round(100 * planned),
                       dict(thin_share=round(planned, 4), thin_share_planned=round(planned, 4),
                            quad_edge=info["quad_edge"], stopped="plan", hidden_layers=skin.get("layers")))
    del body, thinp
    # Instant Meshes is chaotic in the last bit: about one model in five that should pass draws a mesh that the
    # check rejects for a small local defect (one extra piece, a collapsed patch). The check stays as strict as
    # it is; a rejected mesh gets ONE more draw with the other crease setting (same order every time, so the same
    # input still gives the same result). The first rejection is what the report quotes when both fail.
    first = None
    for attempt, crease in enumerate(CREASE_ATTEMPTS):
        C.CREASE_ANGLE = crease
        progress("Building quads" if attempt == 0 else "Building quads, second attempt")
        bm, R = H.hybrid_to_target(S, T, budget, tol=TOLERANCE, th=th)
        body = R.pop("_masks")[0]
        seam = seam_problem(R)
        if seam:
            bm.free()
            raise Fallback(seam, dict(_numbers(R), attempts=attempt + 1, crease=crease, stopped="seam"))
        R["flips"] = H.orient_by_source(bm, S)
        progress("Checking the quad mesh")
        chk = H.result_check(S, T, bm, edge=R["plan"]["quad_edge"], body=body, made=getattr(T, "made", None))
        limits = H.limits_hit(R)
        numbers = _numbers(R, chk)
        numbers.update(limits=limits, attempts=attempt + 1, crease=crease, hidden_removed_share=skin["hidden_removed_share"],
                       hidden_layers=skin.get("layers"), thin_share_with_hidden=skin.get("thin_share_with_hidden"))
        why = plain_reasons(R, chk, limits)
        if not why and (chk["reasons"] or limits):           # a reason of the check that has no sentence here yet
            why = list(chk["reasons"]) + limits
        if not why:
            break
        bm.free()
        if first is None:
            first = ("; ".join(why), numbers)
        if R.get("thin_area_share", 0.0) > MAX_THIN:
            break                                            # mostly thin: another draw does not change that
    if why:
        raise Fallback(first[0], dict(first[1], attempts=numbers["attempts"]))
    # faces with more than four corners cannot take the fixed split
    big = [face for face in bm.faces if len(face.verts) > 4]
    if big:
        bmesh.ops.triangulate(bm, faces=big)
    bm.verts.index_update()
    co = np.array([vert.co[:] for vert in bm.verts], np.float64).reshape(-1, 3)
    faces = [[vert.index for vert in face.verts] for face in bm.faces]
    bm.free()
    open_before = _edge_counts(faces)[1]
    faces, n_dup = drop_duplicate_faces(S, co, faces)
    if n_dup:
        many, open_after = _edge_counts(faces)
        if many:
            raise Fallback("after dropping %d duplicate faces %d edges are used by three or more faces" % (n_dup, many),
                           numbers)
        if open_after > open_before:
            raise Fallback("dropping %d duplicate faces would open %d new holes" % (n_dup, open_after - open_before),
                           numbers)
    faces = tris.order_quads(co, faces)
    if not faces:
        raise Fallback("the quad remesher returned an empty mesh", numbers)
    numbers["duplicate_faces"] = n_dup
    numbers["double_triangles"] = tris.double_triangles(faces)
    if numbers["double_triangles"]:
        raise Fallback("%d faces of the quad mesh lie on top of each other" % numbers["double_triangles"], numbers)
    me = tris.mesh_from_faces(name, co, faces)
    if len(me.polygons) != len(faces):
        bpy.data.meshes.remove(me)
        raise Fallback("the quad mesh has faces that Blender does not accept", numbers)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    n_quads = sum(len(face) == 4 for face in faces)
    numbers.update(faces=len(faces), quads=n_quads, face_tris=len(faces) - n_quads,
                   quad_share=round(n_quads / len(faces), 4), tri_share=round(1.0 - n_quads / len(faces), 4),
                   ghost=skin["ghost"])
    return ob, numbers


def _remove_leftovers(known_objects, known_meshes):
    """Delete every object and mesh that appeared since the attempt began (the thin part of a half-finished pass,
    the source copy, a quad mesh that was refused). A render-visible leftover would be baked into the maps of the
    Game asset that follows."""
    for ob in [ob for ob in bpy.data.objects if ob not in known_objects]:
        bpy.data.objects.remove(ob)
    for me in [me for me in bpy.data.meshes if me not in known_meshes]:
        bpy.data.meshes.remove(me)


def build_quads(src, budget, name, src_bvh=None, drop_hidden=True, progress=lambda text: None, binding=None):
    """Quad-dominant mode. Returns (asset object, bake object, stats) like lowmesh.build_game.

    Success: the asset is the quad-dominant mesh, the bake object is None (the caller unwraps the asset and bakes
    on tris.triangulated_copy of it), stats["quad"]["used"] is True.
    Otherwise the Game builder's result comes back with stats["quad"] = dict(used=False, reason=..., numbers)."""
    t0 = time.perf_counter()
    known_objects, known_meshes = set(bpy.data.objects), set(bpy.data.meshes)
    try:
        load_binding(binding)
        asset, numbers = quad_mesh(src, int(budget), name, progress, drop_hidden=drop_hidden)
    except Fallback as ex:
        reason, numbers = str(ex), ex.numbers
    except Exception as ex:                                  # noqa: whatever the remesher or the repair steps raise
        traceback.print_exc()
        reason, numbers = "the quad remesher stopped with an error (%s: %s)" % (type(ex).__name__, ex), {}
    else:
        faces = numbers["faces"]
        stats = dict(tris_in=util.tri_count(src.data), budget=int(budget), under_budget=False,
                     hidden_removed_share=numbers.get("hidden_removed_share", 0.0), passes=numbers["target_runs"],
                     ghost=numbers.pop("ghost", None), floor=0, unlock_rounds=0,
                     merged_all=False, mid_boost=1.0, short="", bad_triangles_removed=0,
                     tris=util.tri_count(asset.data), verts=len(asset.data.vertices), faces=faces)
        if faces > budget * (1 + TOLERANCE):
            stats["short"] = "over"
        elif faces < budget * (1 - TOLERANCE):
            stats["short"] = "under"
        stats["quad"] = dict(numbers, used=True, reason="", seconds=round(time.perf_counter() - t0, 1))
        return asset, None, stats
    _remove_leftovers(known_objects, known_meshes)
    progress("Quad-dominant not possible: building a Game asset")
    n_src = util.tri_count(src.data)
    # a source between the budget and twice the budget is "kept as it is" (see quad_outlook): the Game builder must not
    # decimate it, so it is given the source's own size as the budget; it is still unwrapped and baked
    game_budget = max(int(budget), n_src) if n_src <= 2 * int(budget) else budget
    asset, low, stats = lowmesh.build_game(src, game_budget, name, src_bvh=src_bvh, drop_hidden=drop_hidden,
                                           progress=progress)
    stats["budget"] = int(budget)
    stats["quad"] = dict(numbers, used=False, reason=reason, seconds=round(time.perf_counter() - t0, 1))
    return asset, low, stats


lowmesh.LOW_MESH_BUILDERS["QUADS"] = build_quads
