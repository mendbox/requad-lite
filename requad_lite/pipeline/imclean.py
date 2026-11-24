# SPDX-License-Identifier: GPL-3.0-or-later
# SHARED WITH ASSETBAKE: copied by tools/sync_shared.py from aiasset/ai_asset_maker/pipeline/imclean.py - do not edit here.
"""Instant Meshes helpers for the Quad-dominant mode: run, diagnose, post-clean, target loop.

Taken over from the research code (research/ai-remesh-2026-11/imclean.py, Findings 8 to 13) with the binding
replaced by our own module im_remesh. Kept close to the measured code on purpose: the thresholds and the order of
the steps are what the corpus tests were run with. Runs in the worker only.

    bind(im_remesh module)                       # once, before the first remesh (quads.py does it)
    bm, info = remesh_to_target(v, f, 10000, src=Src(v, f))

im_remesh runs on one thread and gives the same bits on every platform, so the same input gives the same mesh.
All tolerances assume the mesh was scaled to a bounding-box diagonal of 100 (units == percent of the diagonal).
"""
import bpy, bmesh, time, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# Crease angle handed to Instant Meshes. Upstream reads any value >= 0 as a threshold, so 0 marks EVERY vertex as a
# crease vertex; -1 switches creases off. Every corpus result of the research was made with 0. quads.py sets the
# value for each attempt (quads.CREASE_ATTEMPTS).
CREASE_ANGLE = 0.0
_im = None


def bind(module):
    """The compiled remesher (im_remesh), imported by the worker from the extension's vendor folder."""
    global _im
    _im = module


def binding_text():
    return "im_remesh %s (%s)" % (_im.__version__, _im.THREADING) if _im is not None else "none"


# ----------------------------------------------------------------------------- source
def preclean_bm(bm):
    """Order matters (Finding 6): merge first, recalc normals after."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=3e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=3e-4, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return outward_by_volume(bm)


def outward_by_volume(bm):
    """recalc_face_normals can leave a whole island inside out. Flip every island whose signed volume is negative.
    Returns the number of islands flipped."""
    n = 0
    for comp in face_islands(bm):
        if any(len(e.link_faces) != 2 for f in comp for e in f.edges): continue      # the volume sign means nothing on an open island
        vol = 0.0
        for f in comp:
            vs = f.verts; a = vs[0].co
            for i in range(1, len(vs) - 1): vol += a.dot(vs[i].co.cross(vs[i + 1].co))
        if vol < 0: bmesh.ops.reverse_faces(bm, faces=comp); n += 1
    bm.normal_update()
    return n


def bm_tri_arrays(bm):
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    v = np.array([x.co[:] for x in bm.verts], dtype=np.float32)
    f = np.array([[x.index for x in fc.verts] for fc in bm.faces], dtype=np.uint32)
    return v, f


class Src:
    """Precleaned source triangles with a BVH and face normals."""
    def __init__(self, v, f):
        self.v, self.f = v, f
        self.vl = v.astype(float).tolist()
        self.bvh = BVHTree.FromPolygons(self.vl, f.tolist())
        a = v[f[:, 0]].astype(np.float64); n = np.cross(v[f[:, 1]] - a, v[f[:, 2]] - a)
        self.area = 0.5 * np.linalg.norm(n, axis=1)
        self.total_area = float(self.area.sum())


def drop_tiny_components(v, f, target, min_quads=4.0):
    """Remove source components too small to get `min_quads` quads at the target density (floating debris of a few triangles).
    Returns (v, f, report). Vertices are kept (unused ones are harmless for Instant Meshes? no: reindexed)."""
    par = np.arange(len(v))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in np.concatenate([f[:, :2], f[:, 1:]]).tolist():
        ra, rb = find(a), find(b)
        if ra != rb: par[rb] = ra
    root = np.array([find(i) for i in range(len(v))]); fr = root[f[:, 0]]
    a0 = v[f[:, 0]].astype(np.float64); area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - a0, v[f[:, 2]] - a0), axis=1)
    roots, inv = np.unique(fr, return_inverse=True); ca = np.bincount(inv, weights=area)
    quad_area = area.sum() / target
    keep_c = ca >= min_quads * quad_area
    keep_f = keep_c[inv]
    rep = dict(components=int(len(roots)), dropped=int((~keep_c).sum()), dropped_tris=int((~keep_f).sum()), dropped_area_share=round(float(ca[~keep_c].sum() / area.sum()), 5))
    if keep_f.all(): return v, f, rep
    f2 = f[keep_f]; used = np.zeros(len(v), bool); used[f2.ravel()] = True
    remap = np.cumsum(used) - 1
    return np.ascontiguousarray(v[used]), remap[f2].astype(np.uint32), rep


def thickness_profile(src, target, sample=6000, seed=5):
    """Wall thickness under random source faces (ray from the face centre against its normal) compared with the quad edge
    Instant Meshes will use for `target` quads. Returns the area share of the surface that is thinner than 1x / 0.5x that edge."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(src.f), size=min(sample, len(src.f)), replace=False, p=src.area / src.area.sum())
    v, f = src.v.astype(np.float64), src.f
    a = v[f[idx, 0]]; n = np.cross(v[f[idx, 1]] - a, v[f[idx, 2]] - a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    c = v[f[idx]].mean(1)
    edge = math.sqrt(src.total_area / target)
    th = []
    for p, d in zip(c, n):
        hit = src.bvh.ray_cast(Vector(p - 1e-3 * d), Vector(-d))
        th.append(hit[3] if hit[0] is not None else 1e9)
    th = np.array(th)
    return dict(quad_edge=round(edge, 3), thickness_median=round(float(np.median(th)), 3), thin_share_1x=round(float((th < edge).mean()), 3),
                thin_share_half=round(float((th < 0.5 * edge).mean()), 3))


# ----------------------------------------------------------------------------- Instant Meshes
def im_run(v, f, face_count=None, scale=None, smooth_iter=2, crease=None, align=False, extrinsic=True):
    """face_count is the binding's own unit: the result has about 4 x face_count quads."""
    kw = dict(rosy=4, posy=4, smooth_iter=smooth_iter, deterministic=True, threads=1,
              crease_angle=CREASE_ANGLE if crease is None else crease, align_to_boundaries=align, extrinsic=extrinsic)
    if scale is not None: kw["scale"] = float(scale)
    else: kw["target_face_count"] = int(max(25, face_count))
    rv, rf = _im.remesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32), **kw)
    return np.array(rv), np.array(rf)


def build_bm(rv, rf, bm=None):
    """Result arrays -> bmesh. Counts the faces that cannot exist in a mesh (repeated corner, duplicate)."""
    bm = bm or bmesh.new()
    vs = [bm.verts.new(p) for p in rv.astype(float).tolist()]
    st = dict(raw_faces=int(len(rf)), raw_collapsed=0, raw_duplicate=0, raw_tri_as_quad=0, raw_nonfinite_verts=int((~np.isfinite(rv)).any(1).sum()))
    # the remesher now and then returns a few vertices without coordinates (seen with creases off): their faces are left
    # out, post_clean closes the holes or the result check refuses the mesh
    bad = set(np.flatnonzero((~np.isfinite(rv)).any(1)).tolist())
    for q in rf.tolist():
        u = list(dict.fromkeys(q))
        if bad and any(i in bad for i in u): continue
        if len(u) < 3: st["raw_collapsed"] += 1; continue
        if len(u) < len(q): st["raw_tri_as_quad"] += 1
        try: bm.faces.new([vs[i] for i in u])
        except ValueError: st["raw_duplicate"] += 1
    for i in sorted(bad): bm.verts.remove(vs[i])
    bm.verts.index_update(); bm.normal_update()
    return bm, st


# ----------------------------------------------------------------------------- diagnostics
def boundary_loops(bm):
    """Connected groups of boundary edges. Returns list of (edges, simple) where simple = every vert has 2 boundary edges."""
    be = [e for e in bm.edges if len(e.link_faces) == 1]
    seen = set(); out = []
    vmap = {}
    for e in be:
        for v in e.verts: vmap.setdefault(v, []).append(e)
    for e in be:
        if e in seen: continue
        comp = []; stack = [e]; seen.add(e)
        while stack:
            x = stack.pop(); comp.append(x)
            for v in x.verts:
                for y in vmap[v]:
                    if y not in seen: seen.add(y); stack.append(y)
        simple = all(len(vmap[v]) == 2 for x in comp for v in x.verts)
        out.append((comp, simple))
    return out


def face_islands(bm):
    """Face islands connected through edges. Returns list of face lists."""
    seen = set(); out = []
    for f in bm.faces:
        if f in seen: continue
        comp = []; stack = [f]; seen.add(f)
        while stack:
            x = stack.pop(); comp.append(x)
            for e in x.edges:
                for y in e.link_faces:
                    if y not in seen: seen.add(y); stack.append(y)
        out.append(comp)
    return out


def bowtie_verts(bm):
    """Verts whose faces form more than one fan (touching cones)."""
    n = 0
    for v in bm.verts:
        fs = v.link_faces
        if len(fs) < 2: continue
        idx = {f: i for i, f in enumerate(fs)}; par = list(range(len(fs)))
        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for e in v.link_edges:
            lf = e.link_faces
            for k in range(1, len(lf)): par[find(idx[lf[0]])] = find(idx[lf[k]])
        if len({find(i) for i in range(len(fs))}) > 1: n += 1
    return n


def diag(bm, src=None):
    bm.normal_update()
    nf = len(bm.faces)
    sides = [len(f.verts) for f in bm.faces]
    areas = np.array([f.calc_area() for f in bm.faces]) if nf else np.zeros(1)
    med = float(np.median(areas))
    d = dict(verts=len(bm.verts), faces=nf, tris=sides.count(3), quads=sides.count(4), ngons=sum(s > 4 for s in sides))
    d["quad_share"] = round(d["quads"] / max(1, nf), 4)
    d["boundary_edges"] = sum(len(e.link_faces) == 1 for e in bm.edges)
    d["wire_edges"] = sum(len(e.link_faces) == 0 for e in bm.edges)
    d["nonmanifold_edges"] = sum(len(e.link_faces) > 2 for e in bm.edges)
    d["bowtie_verts"] = bowtie_verts(bm)
    d["loose_verts"] = sum(len(v.link_edges) == 0 for v in bm.verts)
    d["coincident_verts"] = len(bmesh.ops.find_doubles(bm, verts=bm.verts, dist=1e-4)["targetmap"])
    d["degenerate_faces"] = int((areas < 1e-3 * med).sum()) if nf else 0
    # winding: a manifold edge must be walked in opposite directions by its two faces
    d["inconsistent_edges"] = sum(1 for e in bm.edges if len(e.link_loops) == 2 and e.link_loops[0].vert is e.link_loops[1].vert)
    loops = boundary_loops(bm)
    d["holes"] = len(loops); d["hole_sizes"] = sorted((len(c) for c, _ in loops), reverse=True)[:12]
    d["holes_complex"] = sum(not s for _, s in loops)
    isl = face_islands(bm)
    d["islands"] = len(isl); d["islands_small"] = sum(len(c) < 8 for c in isl)
    if src is not None and nf:
        flipped = 0
        for f in bm.faces:
            loc, nrm, idx, dist = src.bvh.find_nearest(f.calc_center_median())
            if nrm is not None and f.normal.dot(nrm) < -0.2: flipped += 1
        d["flipped_vs_source"] = flipped
    val = [len(v.link_edges) for v in bm.verts if not v.is_boundary and v.link_edges]
    d["irregular_vert_share"] = round(sum(x != 4 for x in val) / max(1, len(val)), 4)
    return d


# ----------------------------------------------------------------------------- post-clean
def boundary_cycles(bm):
    """Boundary loops walked through the faces, so two holes that touch in one vert come out as two cycles.
    Each cycle is a vert list in the direction a NEW face must have (against the neighbour faces). Needs consistent winding."""
    start = {}
    for e in bm.edges:
        if len(e.link_loops) == 1: start[e] = e.link_loops[0]
    seen = set(); out = []
    for e0, l0 in start.items():
        if e0 in seen: continue
        cyc = []; l = l0; ok = True
        for _ in range(100000):
            seen.add(l.edge); cyc.append(l.link_loop_next.vert)          # the face runs a -> b; the hole side runs b -> a
            # next boundary edge around a = l.vert: turn through the faces
            p = l.link_loop_prev; guard = 0
            while len(p.edge.link_loops) != 1:
                r = p.link_loop_radial_next
                if r is p or r.vert is p.vert or guard > 64: ok = False; break     # wire-like or inconsistent winding
                p = r.link_loop_prev; guard += 1
            if not ok: break
            l = p
            if l is l0: break
        else: ok = False
        if not ok: out.append((cyc, False)); continue
        # a hole that touches itself in one vert: cut the cycle there into simple cycles
        todo = [cyc]
        while todo:
            c = todo.pop(); first = {}; cut = None
            for i, x in enumerate(c):
                if x in first: cut = (first[x], i); break
                first[x] = i
            if cut is None:
                if len(c) >= 3: out.append((c, True))
            else:
                i, j = cut; todo.append(c[i:j]); todo.append(c[j:] + c[:i])
    return out


def _ladder(w):
    """Quad strip across a closed loop w[0..n-1]: rungs join w[1+i] and w[n-2-i]. Returns (faces as vert lists, rungs as vert pairs)."""
    faces = []; rungs = []; lo, hi = 0, len(w) - 1
    while hi - lo >= 3:
        faces.append([w[lo], w[lo + 1], w[hi - 1], w[hi]])
        if hi - lo > 3: rungs.append((w[lo + 1], w[hi - 1]))
        lo += 1; hi -= 1
    if hi - lo == 2: faces.append([w[lo], w[lo + 1], w[hi]])
    return faces, rungs


def fill_hole(bm, vs, med, max_width=4.5, grid_from=1.6, surf=None):
    """Fill one boundary cycle (verts in new-face direction).
    Narrow hole: a strip of quads across it (one triangle when the loop is odd), in the direction with the shortest rungs.
    Wider hole with an even loop: Blender's grid fill between the two long sides.
    Returns dict(faces, width in median edges, kind) ; faces None when the hole is wider than max_width."""
    n = len(vs); best = None
    for r in range(n if n % 2 else n // 2):
        w = vs[r:] + vs[:r]; faces, rungs = _ladder(w)
        ln = [(a.co - b.co).length for a, b in rungs]
        cost = sum(x * x for x in ln)
        if best is None or cost < best[0]: best = (cost, faces, max(ln) if ln else 0.0, w, rungs)
    width = best[2] / med; w = best[3]
    info = dict(faces=None, width=round(width, 2), kind="too wide", edges=n, sheet=False)
    if surf is not None and best[4]:
        # outline of an open sheet (a thin part that collapsed to one layer): the rungs run along existing faces
        near = [surf.find_nearest((a.co + b.co) / 2)[3] < 0.15 * med for a, b in best[4]]
        info["sheet"] = sum(near) > 0.6 * len(near)
    if width > max_width: return info
    span = int(round(width))
    if width > grid_from and n % 2 == 0 and span >= 2 and n - 2 * span >= 2:
        # caps of `span` edges at both ends, rails between them. ladder end edges are (w[n-1], w[0]) and (w[n/2-1], w[n/2])
        h = n // 2; k0 = (span - 1) // 2; k1 = span - 1 - k0
        railA = [bm.edges.get((w[i], w[i + 1])) for i in range(k1, h - 1 - k0)]
        railB = [bm.edges.get((w[i], w[i + 1])) for i in range(h + k1, n - 1 - k0)]
        if len(railA) == len(railB) and railA and all(railA) and all(railB):
            try:
                fs = bmesh.ops.grid_fill(bm, edges=railA + railB, use_interp_simple=True)["faces"]
                if fs:
                    a, b = fs[0].loops[0].vert, None            # orientation is fixed later by recalc_face_normals
                    info.update(faces=fs, kind="grid"); return info
            except Exception: pass
    out = []
    for fv in best[1]:
        try: out.append(bm.faces.new(fv))
        except ValueError: pass
    info.update(faces=out, kind="strip"); return info


def post_clean(bm, src=None, merge_dist=None, max_hole_width=4.5, drop_islands_under=12, keep_island_gap=1.5, join_tris=True, keep_hole=None):
    """Fix what Instant Meshes leaves behind. Returns a report dict.
    Holes are filled when they are narrow (up to max_hole_width median edges across, any length); wider ones are reported.
    keep_hole (Finding 10, default None = old behaviour): callable(vert cycle) -> True for a boundary loop that must stay open."""
    R = {}
    el = np.array([e.calc_length() for e in bm.edges]) if bm.edges else np.ones(1)
    med = float(np.median(el)); R["median_edge"] = round(med, 4)
    # 1. debris: tiny islands (closed 6-face boxes inside the body, 6-8-face flaps hanging on two verts of a 4-edge hole).
    #    An island stays when it is the only cover of its piece of the source (a fragment of a thin strap or tip).
    isl = face_islands(bm); small = [c for c in isl if len(c) < drop_islands_under]
    n = k = kept = 0
    if small:
        big = None
        if src is not None:
            bf = [f for c in isl if len(c) >= drop_islands_under for f in c]
            if bf:
                vi = {}; pv = []; pf = []
                for f in bf: pf.append([vi.setdefault(x, len(vi)) for x in f.verts])
                pv = [None] * len(vi)
                for x, i in vi.items(): pv[i] = x.co.copy()
                big = BVHTree.FromPolygons(pv, pf)
        for comp in small:
            if big is not None:
                far = 0.0
                for x in {x for f in comp for x in f.verts}:
                    loc = src.bvh.find_nearest(x.co)[0]
                    if loc is not None: far = max(far, big.find_nearest(loc)[3])
                if far > keep_island_gap * med: kept += 1; continue
            k += 1
            for f in comp: bm.faces.remove(f); n += 1
    R["removed_debris_islands"] = k; R["removed_debris_faces"] = n; R["kept_small_islands"] = kept
    # 2. merge close verts (cracks), dissolve collapsed faces
    md = merge_dist if merge_dist is not None else 0.02 * med
    nv = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=md)
    bmesh.ops.dissolve_degenerate(bm, dist=md, edges=bm.edges)
    R["merged_verts"] = nv - len(bm.verts)
    # 3. faces on edges shared by more than two faces: drop the smallest until the edge is manifold
    n = 0
    for e in [e for e in bm.edges if len(e.link_faces) > 2]:
        if not e.is_valid: continue
        fs = sorted(e.link_faces, key=lambda f: f.calc_area())
        for f in fs[:len(fs) - 2]:
            if f.is_valid: bm.faces.remove(f); n += 1
    R["removed_nonmanifold_faces"] = n
    for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
    for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
    # the boundary walk needs consistent winding: where recalc cannot make it consistent, drop the smaller face at the bad edge
    n = 0
    for _ in range(4):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bad = [e for e in bm.edges if len(e.link_loops) == 2 and e.link_loops[0].vert is e.link_loops[1].vert]
        if not bad: break
        for e in bad:
            if e.is_valid and len(e.link_faces) == 2:
                bm.faces.remove(min(e.link_faces, key=lambda f: f.calc_area())); n += 1
    R["removed_unorientable_faces"] = n
    for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
    for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
    # 4. fill holes
    surf = BVHTree.FromBMesh(bm) if any(len(e.link_faces) == 1 for e in bm.edges) else None
    kinds = {"strip": 0, "grid": 0}; fq = ft = 0; large = []; complex_ = 0; widths = []; sheets = 0
    for cyc, ok in boundary_cycles(bm):
        if not ok or not all(v.is_valid for v in cyc): complex_ += 1; large.append((len(cyc), None)); continue
        if keep_hole is not None and keep_hole(cyc): R["holes_kept_open"] = R.get("holes_kept_open", 0) + 1; continue
        r = fill_hole(bm, cyc, med, max_hole_width, surf=surf)
        if r["faces"] is None: large.append((r["edges"], r["width"])); continue
        kinds[r["kind"]] += 1; widths.append(r["width"]); sheets += bool(r["sheet"])
        fq += sum(len(f.verts) == 4 for f in r["faces"]); ft += sum(len(f.verts) == 3 for f in r["faces"])
    R["holes_filled"] = kinds["strip"] + kinds["grid"]; R["fill_kinds"] = kinds; R["fill_quads"] = fq; R["fill_tris"] = ft
    R["fill_max_width"] = max(widths) if widths else 0; R["open_sheets_closed"] = sheets
    R["holes_large_left"] = large; R["holes_complex"] = complex_
    # a small island that is still open (one or two faces: its back side would repeat the same verts) cannot be closed: drop it
    n = 0
    for comp in face_islands(bm):
        if len(comp) < drop_islands_under and any(len(e.link_faces) == 1 for f in comp for e in f.edges):
            for f in comp: bm.faces.remove(f); n += 1
    R["removed_open_fragments_faces"] = n
    for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
    for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
    # verts where two fans of faces touch: give every fan its own vert
    n = 0
    for v in list(bm.verts):
        if v.is_valid and not v.is_manifold and not v.is_boundary and v.link_faces:
            try: n += len(bmesh.utils.vert_separate(v, [])) - 1
            except Exception: pass
    R["split_bowtie_verts"] = n
    # 5. triangles -> quads where two triangles sit side by side
    if join_tris:
        tris = [f for f in bm.faces if f.is_valid and len(f.verts) == 3]
        R["tris_before_join"] = len(tris)
        if tris:
            bmesh.ops.join_triangles(bm, faces=tris, angle_face_threshold=math.radians(60), angle_shape_threshold=math.radians(80))
        R["tris_after_join"] = sum(len(f.verts) == 3 for f in bm.faces)
    # 6. consistent normals, then outward by the source (per island majority vote)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    flips = 0
    if src is not None:
        for comp in face_islands(bm):
            step = max(1, len(comp) // 200); vote = 0
            for f in comp[::step]:
                loc, nrm, idx, dist = src.bvh.find_nearest(f.calc_center_median())
                if nrm is not None: vote += 1 if f.normal.dot(nrm) > 0 else -1
            if vote < 0:
                bmesh.ops.reverse_faces(bm, faces=comp); flips += 1
    R["islands_flipped_by_source"] = flips
    bm.verts.index_update(); bm.normal_update()
    return R


# ----------------------------------------------------------------------------- deviation
def deviation(src, bm, sample=None):
    """Two-sided surface distance in mesh units (== percent of the diagonal at diag 100).
    source verts -> low surface (ALL verts unless sample) and low verts + face centres -> source surface."""
    bm.verts.index_update()
    lb = BVHTree.FromBMesh(bm)
    sv = src.vl
    if sample and len(sv) > sample:
        import random
        sv = random.Random(2).sample(sv, sample)
    d1 = np.array([lb.find_nearest(p)[3] for p in sv])
    lp = [v.co for v in bm.verts] + [f.calc_center_median() for f in bm.faces]
    nn = [src.bvh.find_nearest(p) for p in lp]
    d2 = np.array([x[3] for x in nn])
    # normal noise: angle between the low face normal and the source normal under the face centre
    ang = []
    for f, x in zip(bm.faces, nn[len(bm.verts):]):
        if x[1] is not None: ang.append(math.degrees(math.acos(max(-1.0, min(1.0, f.normal.dot(x[1]))))))
    ang = np.array(ang) if ang else np.zeros(1)
    return dict(s2l_mean=round(float(d1.mean()), 4), s2l_p99=round(float(np.percentile(d1, 99)), 3), s2l_max=round(float(d1.max()), 3),
                l2s_p99=round(float(np.percentile(d2, 99)), 3), l2s_max=round(float(d2.max()), 3),
                p99=round(float(np.percentile(d1, 99)), 3), max=round(float(max(d1.max(), d2.max())), 3),
                normal_err_mean_deg=round(float(ang.mean()), 2), normal_err_p95_deg=round(float(np.percentile(ang, 95)), 2))


# ----------------------------------------------------------------------------- smoothing / projection
def project(bm, src, smooth_iters=0, factor=0.5):
    """Optional: Laplacian smooth, then snap every vert to the nearest source point."""
    for _ in range(smooth_iters):
        bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=factor, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    for v in bm.verts:
        loc = src.bvh.find_nearest(v.co)[0]
        if loc is not None: v.co = loc
    bm.normal_update()


# ----------------------------------------------------------------------------- target loop
def remesh_once(v, f, face_count, src=None, clean=True, unsub=0, diag_raw=False, clean_kw=None, **imkw):
    """One Instant Meshes run + post-clean. unsub > 0: the run is 2**unsub times denser than asked and is reduced
    with Un-Subdivide afterwards (for sources whose walls are thinner than the quad edge)."""
    t = time.perf_counter()
    rv, rf = im_run(v, f, face_count=face_count * (2 ** unsub), **imkw)
    t_im = time.perf_counter() - t
    bm, st = build_bm(rv, rf)
    rep = dict(raw=st, face_count_arg=int(face_count), unsub=unsub, t_im=round(t_im, 2))
    if diag_raw: rep["diag_raw"] = diag(bm, src)
    if clean:
        t = time.perf_counter(); rep["clean"] = post_clean(bm, src, **(clean_kw or {}))
        if unsub:
            rep["dense_faces"] = len(bm.faces)
            bmesh.ops.unsubdivide(bm, verts=bm.verts, iterations=unsub)
            rep["clean_after_unsub"] = post_clean(bm, src)
        rep["t_clean"] = round(time.perf_counter() - t, 2)
    return bm, rep


def pick_unsub(src, target, max_iters=4):
    """0 for normal sources. For thin-walled ones: how many Un-Subdivide steps bring a run with quad edge <= wall thickness back to the budget."""
    th = thickness_profile(src, target)
    if th["thin_share_half"] < 0.3: return 0, th
    ratio = th["quad_edge"] / max(1e-6, th["thickness_median"])
    return min(max_iters, max(1, math.ceil(math.log2(ratio * ratio)))), th


def remesh_to_target(v, f, target, src=None, tol=0.05, max_extra=3, unsub=0, **imkw):
    """Hit `target` faces (after post-clean) within tol using at most max_extra extra runs. Keeps the closest run."""
    fc = target / 4.0; best = None; runs = []
    lo = hi = None                                   # bracketing (arg, faces) pairs below / above the target
    for i in range(1 + max_extra):
        bm, rep = remesh_once(v, f, int(round(fc)), src, unsub=unsub, **imkw)
        got = len(bm.faces); err = (got - target) / target
        runs.append(dict(arg=int(round(fc)), faces=got, err=round(err, 4), t=round(rep["t_im"] + rep.get("t_clean", 0), 2)))
        if best is None or abs(err) < abs(best[2]):
            if best: best[0].free()
            best = [bm, rep, err]
        else: bm.free()
        if abs(err) <= tol: break
        if got < target: lo = (fc, got) if lo is None or got > lo[1] else lo
        else: hi = (fc, got) if hi is None or got < hi[1] else hi
        if lo and hi: fc = lo[0] + (hi[0] - lo[0]) * (target - lo[1]) / max(1, hi[1] - lo[1])     # interpolate inside the bracket
        else: fc = fc * target / max(1, got)                                                      # proportional step
    bm, rep, err = best
    rep["loop"] = dict(runs=runs, n_runs=len(runs), extra_runs=len(runs) - 1, first_err=runs[0]["err"], final_err=round(err, 4), hit=abs(err) <= tol)
    return bm, rep
