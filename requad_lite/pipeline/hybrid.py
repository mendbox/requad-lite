# SPDX-License-Identifier: GPL-3.0-or-later
# SHARED WITH ASSETBAKE: copied by tools/sync_shared.py from aiasset/ai_asset_maker/pipeline/hybrid.py - do not edit here.
"""Quad-dominant ("hybrid") low mesh: quads on the thick body, decimated source triangles on thin regions, welded
into one mesh. Taken over from the research code (research/ai-remesh-2026-11/hybrid.py, Findings 10 and 11), kept
close to the measured code on purpose. Runs in the worker only.

    S = C.Src(v, f); T = Topo(v, f)                   # precleaned source triangles at bbox diagonal 100
    bm, R = hybrid_to_target(S, T, target=10000)      # face int layer "cls": 0 body, 1 thin triangle, 2 seam triangle
    chk = result_check(S, T, bm, R)                   # the check that decides Quad-dominant or Game

Repeatable: the remesher is single-threaded and every step walks its elements in mesh order (never in the order
of a Python set of bmesh elements, which is memory-address order).
All lengths are in percent of the bbox diagonal (the source is scaled to diagonal 100).
"""
import bpy, bmesh, time, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from mathutils.geometry import tessellate_polygon

from . import imclean as C

DEF = dict(
    thin_k=1.25,       # a face is thin when the wall under it is thinner than thin_k x quad edge
    close_r=1.0,       # closing radius (x edge): joins thin speckles into regions
    noise_area=2.0,    # thin regions under this many quad areas are noise (stay with the body)
    grow=1.0,          # the thin region is grown by this (x edge) so the cut runs through properly thick surface
    gap=0.0,           # "strip" stitch only: width of the source band left out between body and thin part (x edge)
    body_open=1.5,     # body strips narrower than 2 x this (x edge) go to the thin part (0 = off)
    body_min=30.0,     # body pieces under this many quad areas go to the thin part
    sheet_open=0.02,   # a source part whose boundary-edge share is above this is an open sheet: all thin
    tri_density=0.75,  # triangles per quad-equivalent in thin parts (1.0 = same vertex density as the quads)
    align=True,        # Instant Meshes align_to_boundaries on the open body
    stitch="weld",     # weld     = approach 3: merge the uncovered source triangles into the body border at source resolution, then decimate with the seam locked
                       # loopweld = approach 2: decimate the thin part on its own, then match its open loops to the body's loops and merge
                       # strip    = approach 1: leave a gap of `gap` edges and fill it with a triangle strip (needs matching loop pairs)
                       # shells   = close both sides separately (two closed shells that touch), none = leave open
    passes=2,          # fixed-point passes for the quad edge (it depends on the thin share)
)
MIN_REGION = 0.5       # hidden_layers: shut-in specks under this many quad areas stay with the seen skin
SHUT_SAMPLES = 120000  # shut_in_faces: faces tested before the rest take the answer of their nearest tested face
SEEN_SAMPLES = 6000    # hidden_layers: shut-in faces tried with 256 rays for an opening
SEEN_RAYS = 2          # _shut_in: a face is seen when this many of the 13 rays of one side leave


# ----------------------------------------------------------------------------- import / preclean (as exp_real.py)
def preclean_keep_winding(bm):
    """Merge, recalc normals, then turn back whatever recalc turned over (closed islands by volume sign, open ones by the file's winding)."""
    PC = dict(verts_in=len(bm.verts), faces_in=len(bm.faces))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=3e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=3e-4, edges=bm.edges)
    bm.normal_update(); bm.faces.index_update()
    n0 = np.array([f.normal[:] for f in bm.faces], np.float32)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.normal_update()
    n1 = np.array([f.normal[:] for f in bm.faces], np.float32)
    turned = (n0 * n1).sum(1) < 0
    isl = C.face_islands(bm); k_open = k_vol = 0
    for comp in isl:
        whole = turned[[f.index for f in comp]].mean() > 0.5
        if any(len(e.link_faces) != 2 for f in comp for e in f.edges):
            if whole: bmesh.ops.reverse_faces(bm, faces=comp); k_open += 1
        else:
            vol = 0.0
            for f in comp:
                vs = f.verts; a = vs[0].co
                for i in range(1, len(vs) - 1): vol += a.dot(vs[i].co.cross(vs[i + 1].co))
            if vol < 0: bmesh.ops.reverse_faces(bm, faces=comp); k_vol += 1
    bm.normal_update()
    cnt = np.fromiter((len(e.link_faces) for e in bm.edges), np.int32, len(bm.edges))
    PC.update(verts=len(bm.verts), faces=len(bm.faces), islands=len(isl), open_islands_turned_back=k_open, closed_islands_flipped_by_volume=k_vol,
              boundary_edges=int((cnt == 1).sum()), nonmanifold_edges=int((cnt > 2).sum()))
    return PC


# ----------------------------------------------------------------------------- source topology in numpy
class Topo:
    def __init__(self, v, f):
        self.v = np.asarray(v, np.float64); self.f = np.asarray(f, np.int64); nv, nf = len(self.v), len(self.f)
        self.nv, self.nf = nv, nf
        a = self.v[self.f[:, 0]]; n = np.cross(self.v[self.f[:, 1]] - a, self.v[self.f[:, 2]] - a)
        l = np.linalg.norm(n, axis=1); self.area = 0.5 * l; self.n = n / np.maximum(l, 1e-20)[:, None]; self.c = self.v[self.f].mean(1)
        self.total_area = float(self.area.sum())
        vn = np.zeros((nv, 3)); np.add.at(vn, self.f.ravel(), np.repeat(n, 3, axis=0))            # area-weighted vertex normals
        self.vn = vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-20)[:, None]
        he = np.concatenate([self.f[:, [0, 1]], self.f[:, [1, 2]], self.f[:, [2, 0]]])
        key = he.min(1) * nv + he.max(1)
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        self.ev = np.stack([uk // nv, uk % nv], 1); self.elen = np.linalg.norm(self.v[self.ev[:, 0]] - self.v[self.ev[:, 1]], axis=1)
        self.fe = inv.reshape(3, nf).T; self.ecnt = cnt
        hf = np.tile(np.arange(nf), 3); order = np.argsort(inv, kind="stable"); so = inv[order]; sf = hf[order]
        same = so[1:] == so[:-1]
        self.pa = sf[:-1][same]; self.pb = sf[1:][same]; self.pe = so[:-1][same]          # face pairs across an edge


def components(n, a, b):
    """Connected-component label per node for undirected edges (a, b). Labels are the smallest node index of the component."""
    lab = np.arange(n)
    if len(a) == 0: return lab
    for _ in range(10000):
        la, lb = lab[a], lab[b]
        if (la == lb).all(): break
        m = np.minimum(la, lb)
        np.minimum.at(lab, la, m); np.minimum.at(lab, lb, m)
        while True:
            l2 = lab[lab]
            if (l2 == lab).all(): break
            lab = l2
    return lab


def face_components(T, mask=None):
    """Face labels of edge-connected components inside `mask` (label -1 outside)."""
    if mask is None: return components(T.nf, T.pa, T.pb)
    k = mask[T.pa] & mask[T.pb]
    lab = components(T.nf, T.pa[k], T.pb[k]); lab[~mask] = -1
    return lab


def vert_dist(T, seed, rmax):
    """Distance along mesh edges from the seed verts, exact up to rmax (inf beyond)."""
    d = np.full(T.nv, np.inf); d[seed] = 0.0
    a, b, L = T.ev[:, 0], T.ev[:, 1], T.elen
    act = np.arange(len(a))
    for _ in range(100000):
        da, db = d[a[act]], d[b[act]]
        m = np.minimum(da, db) < rmax
        act = act[m]; da = da[m]; db = db[m]
        if not len(act): break
        l = L[act]; na = db + l; nb = da + l
        ia = na < da - 1e-9; ib = nb < db - 1e-9
        if not (ia.any() or ib.any()): break
        np.minimum.at(d, a[act][ia], na[ia]); np.minimum.at(d, b[act][ib], nb[ib])
    d[d > rmax] = np.inf
    return d


def dilate(T, mask, r):
    """Faces within geodesic distance r of the masked faces (all three corners inside)."""
    if not mask.any() or r <= 0: return mask.copy()
    d = vert_dist(T, np.unique(T.f[mask]), r)
    return mask | (d[T.f].max(1) <= r)


def face_thickness(S, T, dmax):
    """Wall thickness under every source face: ray from the face centre against the normal to the first BACK side it meets
    (front faces of other, intersecting parts are passed through). inf when nothing within dmax."""
    P = (T.c - 1e-3 * T.n).tolist(); D = (-T.n).tolist(); out = np.full(T.nf, np.inf); rc = S.bvh.ray_cast
    for i in range(T.nf):
        p = P[i]; d = D[i]; t = 0.0
        for _ in range(3):
            h = rc(p, d, dmax - t)
            if h[0] is None: break
            n = h[1]
            if n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0: out[i] = t + h[3]; break
            t += h[3] + 1e-3; p = h[0] + Vector(d) * 1e-3
            if t >= dmax: break
    return out


# ----------------------------------------------------------------------------- 0. hidden layers
def _hemisphere(n):
    """13 unit directions around the unit normal n (the pole, six at 45 degrees, six at 75 degrees), one at a time."""
    yield n
    h = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    t = n.cross(h).normalized(); b = n.cross(t)
    for tilt, phase in ((45.0, 0.0), (75.0, 30.0)):
        s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
        for k in range(6):
            a = math.radians(phase + 60.0 * k); yield t * (s * math.cos(a)) + b * (s * math.sin(a)) + n * c


def _shut_in(rc, c, n, start=2e-3, need=SEEN_RAYS):
    """True when the point c of a face with normal n is not seen from outside: fewer than `need` of 13 rays leave on the
    front side AND on the back side (a face that only points the wrong way has an open back). The same 13 directions as
    the first pass of lowmesh.hidden_faces, but ONE ray that leaves is not enough here: the bottom of a deep gap and
    clutter behind a slit (seen under about a tenth of the sky) is surface the quad remesher cannot follow, and it is
    under 2 % of what is seen on the models this was measured on. A face in the open leaves on its first two rays."""
    for m in (n, -n):
        p = c + m * start; k = 0
        for d in _hemisphere(m):
            if rc(p, d)[0] is None:
                k += 1
                if k >= need: return False
    return True


def spread(T, known, inside=None):
    """For every face the nearest face of `known` (face ids), counted in steps across edges, -1 when none can be reached.
    inside: the walk stays on these faces."""
    own = np.full(T.nf, -1, np.int64); own[known] = known
    pa, pb = T.pa, T.pb
    if inside is not None:
        k = inside[pa] & inside[pb]; pa, pb = pa[k], pb[k]
    for _ in range(100000):
        oa, ob = own[pa], own[pb]
        k = (oa < 0) | (ob < 0)                                        # pairs that are not settled yet
        pa, pb, oa, ob = pa[k], pb[k], oa[k], ob[k]
        fwd = (oa >= 0) & (ob < 0); back = (ob >= 0) & (oa < 0)
        if not (fwd.any() or back.any()): break
        own[pb[fwd]] = oa[fwd]; own[pa[back]] = ob[back]
    return own


def shut_in_faces(S, T, cap=SHUT_SAMPLES):
    """Mask of the source faces that nothing outside can see (_shut_in at the face centre). Returns (mask, faces tested).

    Above `cap` faces not every face is tested (a million faces would take half a minute): `cap` faces picked with a fixed
    seed are, every other face takes the answer of the nearest tested one along the surface, and where the answer changes
    from one face to the next the faces on both sides are tested themselves. Hidden layers are large connected sheets, so the
    line between seen and shut in is found exactly and only specks smaller than the sample spacing can be missed."""
    rc = S.bvh.ray_cast; out = np.zeros(T.nf, bool)
    def test(ids):
        for i in ids.tolist(): out[i] = _shut_in(rc, Vector(T.c[i]), Vector(T.n[i]))
    if T.nf <= cap:
        test(np.arange(T.nf)); return out, T.nf
    pick = np.sort(np.random.default_rng(11).choice(T.nf, cap, replace=False)); test(pick)
    done = np.zeros(T.nf, bool); done[pick] = True
    own = spread(T, pick)
    lone = np.flatnonzero(own < 0)[:cap]                              # pieces without a tested face: tested themselves
    test(lone); done[lone] = True
    k = own >= 0; out[k & ~done] = out[own[k & ~done]]
    for _ in range(2):                                                # the line between the two answers, two faces wide
        d = out[T.pa] != out[T.pb]
        edge = np.zeros(T.nf, bool); edge[T.pa[d]] = True; edge[T.pb[d]] = True
        ids = np.flatnonzero(edge & ~done)
        if not len(ids): break
        test(ids); done[ids] = True
    return out, int(done.sum())


def _sees_out(rc, c, n, dirs, need):
    """True when at least `need` of the rays from just in front of the face into the hemisphere around its normal leave."""
    h = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    t = n.cross(h).normalized(); b = n.cross(t); p = c + n * 2e-3; k = 0
    for x, y, z in dirs:
        if rc(p, t * x + b * y + n * z)[0] is None:
            k += 1
            if k >= need: return True
    return False


def _open_share(rc, c, n, dirs):
    """Share of the rays from just in front of the face into the hemisphere around its normal that leave."""
    h = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    t = n.cross(h).normalized(); b = n.cross(t); p = c + n * 2e-3
    return sum(rc(p, t * x + b * y + n * z)[0] is None for x, y, z in dirs) / len(dirs)


def hidden_layers(S, T, target, min_region=MIN_REGION, min_seen=4.0, dense=256, need=8, reach=1.5, cap=SEEN_SAMPLES, side_piece=0.05, in_the_open=0.25):
    """Faces of inner layers that are left out before the wall thickness is read. Returns (mask, info).

    Some generators (TRELLIS.2) write every surface as a crust: the skin that is seen, a second skin a voxel or two under it,
    and more layers inside. Every face then has a back side 0.1 % of the model size behind it and all of it reads as thin.
      1. shut-in faces: 13 rays per side, at most one leaves (shut_in_faces).
      2. an inside that is seen through an opening stays, as in lowmesh.hidden_faces, but without 256 rays for every face:
         one shut-in face per quad area (at most `cap`) is tried with `dense` rays, and only around those that see out
         (within `reach` quad edges along the surface) the shut-in faces are tried (at most 2 x `cap`, the others take the
         answer of the nearest tried face). "Sees out": `need` rays leave (3 % of the hemisphere; a pinhole of the crust
         that lets a ray through is not an opening). What is seen that way counts from `min_seen` quad areas of connected
         surface on (a room behind a window, not a glimpse through a keyhole: the remesher cannot keep such a patch).
      3. shut-in specks under `min_region` quad areas stay (the bottom of a crease of the seen skin: no pinholes in the skin).
      4. crumbs of the rest that the removal cut loose go too: under `min_seen` quad areas (inner faces behind a pinhole) or
         under `side_piece` of the largest piece that is left of the same part; and whole parts under `min_seen` quad areas
         from which less than `in_the_open` of the sky is seen."""
    A = T.area; info = dict(shut_in_share=0.0, hidden_share=0.0, faces_tested=0, samples=0, samples_see_out=0, tried_around=0, seen_through_share=0.0,
                            glimpses=0, specks_kept=0, crumbs=0, parts_in_gaps=0)
    t = time.perf_counter()
    shut, info["faces_tested"] = shut_in_faces(S, T); info["shut_in_share"] = round(float(A[shut].sum() / T.total_area), 4)
    info["t_shut_in"] = round(time.perf_counter() - t, 2); t = time.perf_counter()
    hidden = np.zeros(T.nf, bool)
    if not shut.any(): return hidden, info
    q = float(A[~shut].sum()) / max(1, target)                        # the quad area on what is seen for certain
    if not q > 0: return hidden, info
    fib = []; golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(dense):
        z = (i + 0.5) / dense; r = math.sqrt(1.0 - z * z); fib.append((r * math.cos(golden * i), r * math.sin(golden * i), z))
    rc = S.bvh.ray_cast; ks = np.flatnonzero(shut); rng = np.random.default_rng(7)
    look = lambda ids: np.array([_sees_out(rc, Vector(T.c[i]), Vector(T.n[i]), fib, need) for i in ids.tolist()], bool)
    n = int(min(np.count_nonzero(A[ks]), cap, max(200, round(float(A[ks].sum()) / q))))
    if n < 1: return hidden, info
    pick = np.sort(rng.choice(ks, n, replace=False, p=A[ks] / A[ks].sum()))
    out = look(pick)
    info["samples"] = int(n); info["samples_see_out"] = int(out.sum())
    seen = np.zeros(T.nf, bool)
    if out.any():
        m = np.zeros(T.nf, bool); m[pick[out]] = True
        around = dilate(T, m, reach * math.sqrt(q)) & shut; near = np.flatnonzero(around)
        if len(near) > 2 * cap:
            tried = np.sort(rng.choice(near, 2 * cap, replace=False)); seen[tried] = look(tried)
            own = spread(T, tried, around); k = around & (own >= 0); seen[k] = seen[own[k]]
        else:
            tried = near; seen[near] = look(near)
        info["tried_around"] = int(len(tried))
        lab = face_components(T, seen); k = np.flatnonzero(lab >= 0)
        if len(k):
            roots, inv = np.unique(lab[k], return_inverse=True); ar = np.bincount(inv, weights=A[k])
            info["glimpses"] = int((ar < min_seen * q).sum()); seen[k[(ar < min_seen * q)[inv]]] = False
        info["seen_through_share"] = round(float(A[seen].sum() / T.total_area), 4)
    info["t_seen_through"] = round(time.perf_counter() - t, 2)
    hidden = shut & ~seen
    if min_region > 0 and hidden.any():
        lab = face_components(T, hidden); k = np.flatnonzero(lab >= 0)
        roots, inv = np.unique(lab[k], return_inverse=True); ar = np.bincount(inv, weights=A[k])
        speck = ar < min_region * q; info["specks_kept"] = int(speck.sum()); hidden[k[speck[inv]]] = False
    if not hidden.any(): return hidden, info
    # crumbs: pieces of the rest that are not whole parts of the source and are too small for a few quads
    rest = ~hidden; whole = face_components(T); lab = face_components(T, rest); k = np.flatnonzero(rest)
    roots, inv = np.unique(lab[k], return_inverse=True); ar = np.bincount(inv, weights=A[k])
    lost = np.zeros(T.nf, bool); lost[whole[hidden]] = True                                 # source parts that lost faces (by label)
    cut = np.bincount(inv, weights=lost[whole[k]], minlength=len(roots)) > 0
    # ... or are a small piece next to what is left of their part (a patch at the bottom of a recess whose walls went: the
    # lid over the recess replaces it, and closed on its own it would be a skin without thickness)
    part = whole[k][np.unique(inv, return_index=True)[1]]             # the source part of every piece
    pr, pi = np.unique(part, return_inverse=True); biggest = np.zeros(len(pr)); np.maximum.at(biggest, pi, ar)
    crumb = cut & ((ar < min_seen * q) | (ar < side_piece * biggest[pi]))
    info["crumbs"] = int(crumb.sum())
    # ... and a whole small part that sits in a gap (it had a second ray out, no more): the remesher drops a part of under
    # four quads, and with nothing of the result near it the check would refuse the mesh for a speck nobody sees. A small
    # part in the open (a button) stays, and the check speaks for it.
    order = np.argsort(inv, kind="stable"); n_in = np.bincount(inv, minlength=len(roots)); start = np.cumsum(n_in) - n_in
    for j in np.flatnonzero(~cut & (ar < min_seen * q)).tolist():
        ids = k[order[start[j]:start[j] + n_in[j]]]; ids = ids[:: max(1, len(ids) // 8)][:8]
        leave = sum(_open_share(rc, Vector(T.c[i]), Vector(T.n[i]), fib[::4]) for i in ids.tolist()) / len(ids)
        if leave < in_the_open: crumb[j] = True; info["parts_in_gaps"] += 1
    hidden[k[crumb[inv]]] = True
    info["hidden_share"] = round(float(A[hidden].sum() / T.total_area), 4)
    return hidden, info


def cut_edges(T2, ids, T):
    """Mask of the open edges of the reduced source T2 that the full source T has closed. ids: per vertex of T2 its index in T
    (-1 for a vertex that is not in T)."""
    a, b = ids[T2.ev[:, 0]], ids[T2.ev[:, 1]]
    was_open = (T.ev[:, 0] * T.nv + T.ev[:, 1])[T.ecnt == 1]
    return (T2.ecnt == 1) & ((a < 0) | (b < 0) | ~np.isin(np.minimum(a, b) * T.nv + np.maximum(a, b), was_open))


def close_cuts(T2, cut):
    """Close the holes that taking out the inner layers left in the seen skin: where the two skins of a crust met (the rim of
    a pinhole) and where one part runs into another (the arm of a figure ends at the body). Every loop of open edges that is
    mostly cut edges gets a lid of triangles between its own vertices, so every part is a closed solid again, as in the files
    this mode was tuned on. Open edges of the source itself stay open. Returns (vertices, faces, mask of the faces that are lids, info)."""
    fi, k = np.nonzero(T2.ecnt[T2.fe] == 1)
    a = T2.f[fi, k]; b = T2.f[fi, (k + 1) % 3]; e = T2.fe[fi, k]; n = len(a)
    info = dict(open_edges=int(n), cut_edges=int(cut.sum()), loops=0, loops_closed=0, edges_closed=0, faces_added=0, longest_closed=0.0, cut_edges_left=0, fans=0, flat_faces_dropped=0)
    if not n: return T2.v, T2.f, np.zeros(T2.nf, bool), info
    out = {}
    for i, x in enumerate(a.tolist()): out.setdefault(x, []).append(i)
    used = np.zeros(n, bool); al = a.tolist(); bl = b.tolist(); loops = []
    for s in range(n):
        if used[s]: continue
        path = []; pos = {}; i = s
        while i is not None:
            used[i] = True; pos[al[i]] = len(path); path.append(i); nb = bl[i]
            if nb in pos:                                     # the walk met itself: that stretch is one simple loop
                p = pos[nb]; loop = path[p:]; del path[p:]
                for j in loop: del pos[al[j]]
                loops.append(loop)
            i = next((j for j in out.get(nb, ()) if not used[j]), None)
    info["loops"] = len(loops)
    cutl = cut[e]; elen = T2.elen[e]; newf = []; newv = []
    for loop in loops:
        if len(loop) < 3 or cutl[loop].mean() < 0.5:
            info["cut_edges_left"] += int(cutl[loop].sum()); continue
        ring = [al[j] for j in reversed(loop)]                       # the lid runs against the faces at the rim
        if len(ring) == 3: tris = [(0, 1, 2)]
        else:
            tris = []
            for x, y, z in tessellate_polygon([[Vector(T2.v[i]) for i in ring]]):
                x, y, z = sorted((x, y, z))
                if x != y and y != z: tris.append((x, y, z))         # ascending = the direction of the ring
        if len(tris) == len(ring) - 2:
            newf.extend((ring[x], ring[y], ring[z]) for x, y, z in tris)
        else:                                                        # a loop the tessellator cannot do (it crosses itself seen flat): a fan
            c = T2.nv + len(newv); newv.append(T2.v[ring].mean(0)); info["fans"] += 1
            newf.extend((ring[i], ring[(i + 1) % len(ring)], c) for i in range(len(ring)))
        info["loops_closed"] += 1; info["edges_closed"] += len(loop); info["longest_closed"] = max(info["longest_closed"], round(float(elen[loop].sum()), 3))
    info["faces_added"] = len(newf)
    if not newf: return T2.v, T2.f, np.zeros(T2.nf, bool), info
    v = np.concatenate([T2.v, np.array(newv, np.float64).reshape(-1, 3)]) if newv else T2.v
    f = np.concatenate([T2.f, np.array(newf, np.int64)]); made = np.arange(len(f)) >= T2.nf
    # a lid on the same three vertices as a face that is there: a lone triangle (or a flap one face wide) got its own back
    # side. Both go: a skin without thickness is nothing the remesher can use.
    u, inv, cnt = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    twin = (cnt[inv] > 1) & (np.bincount(inv, weights=made, minlength=len(u))[inv] > 0)
    info["flat_faces_dropped"] = int(twin.sum())
    if twin.any():
        f, made = f[~twin], made[~twin]
        used = np.zeros(len(v), bool); used[f.ravel()] = True                # their vertices must not stay as loose points
        v = v[used]; f = (np.cumsum(used) - 1)[f]
    return v, f, made, info


# ----------------------------------------------------------------------------- 1. thin regions
def thin_regions(T, th, edge, P):
    """Split the source faces into body / thin part / band. Returns (body, thinp, info); band = neither."""
    A = T.area; q = edge * edge; info = {}
    thin0 = th < P["thin_k"] * edge
    info["thin_raw_share"] = round(float(A[thin0].sum() / T.total_area), 4)
    # open sheets (a card, a leaf): the ray finds no back side, but Instant Meshes cannot do them either
    comp = face_components(T); roots, inv = np.unique(comp, return_inverse=True)
    be = T.ecnt == 1
    fb = be[T.fe].sum(1)                                              # boundary edges per face
    nb = np.bincount(inv, weights=fb, minlength=len(roots)); ne = np.bincount(inv, minlength=len(roots)) * 1.5
    sheet_c = (nb / np.maximum(ne, 1)) > P["sheet_open"]
    sheet = sheet_c[inv]
    info["source_parts"] = int(len(roots)); info["sheet_parts"] = int(sheet_c.sum()); info["sheet_share"] = round(float(A[sheet].sum() / T.total_area), 4)
    thin1 = thin0 | sheet
    # closing: grow then shrink, so speckles on one wing become one region
    r = P["close_r"] * edge
    if r > 0 and thin1.any():
        g = dilate(T, thin1, r); thin1 = thin1 | ~dilate(T, ~g, r)
    # noise: small thin regions stay with the body (Instant Meshes will cut such a tip; post-clean closes it)
    lab = face_components(T, thin1); k = lab >= 0
    if k.any():
        roots, inv = np.unique(lab[k], return_inverse=True); ar = np.bincount(inv, weights=A[k])
        small = np.zeros(T.nf, bool); small[np.flatnonzero(k)] = (ar < P["noise_area"] * q)[inv]
        info["noise_regions"] = int((ar < P["noise_area"] * q).sum()); thin1 &= ~small
    info["thin_closed_share"] = round(float(A[thin1].sum() / T.total_area), 4)
    if not thin1.any():
        return np.ones(T.nf, bool), np.zeros(T.nf, bool), dict(info, thin_share=0.0, band_share=0.0, body_share=1.0, thin_regions=0, body_parts_moved=0)
    # body = far enough from every thin face; small body pieces go to the thin part
    body = ~dilate(T, thin1, (P["grow"] + P["gap"]) * edge)
    if P["body_open"] > 0 and body.any():
        r = P["body_open"] * edge
        core = ~dilate(T, ~body, r)                                   # body faces further than r from the cut
        b2 = dilate(T, core, r) & body if core.any() else np.zeros(T.nf, bool)
        info["body_narrow_share"] = round(float(A[body & ~b2].sum() / T.total_area), 4); body = b2
    lab = face_components(T, body); k = lab >= 0; moved = 0
    if k.any():
        roots, inv = np.unique(lab[k], return_inverse=True); ar = np.bincount(inv, weights=A[k])
        small = np.zeros(T.nf, bool); small[np.flatnonzero(k)] = (ar < P["body_min"] * q)[inv]
        moved = int((ar < P["body_min"] * q).sum()); body &= ~small
    thinp = (~dilate(T, body, P["gap"] * edge) if P["gap"] > 0 else ~body) if body.any() else np.ones(T.nf, bool)
    lab = face_components(T, thinp)
    info.update(thin_share=round(float(A[thinp].sum() / T.total_area), 4), body_share=round(float(A[body].sum() / T.total_area), 4),
                band_share=round(float(A[~body & ~thinp].sum() / T.total_area), 4), thin_regions=int(len(np.unique(lab[lab >= 0]))), body_parts_moved=moved)
    return body, thinp, info


def plan(S, T, target, P, th=None):
    """Thickness, quad edge (fixed point: the edge depends on the thin share), masks and budgets."""
    t = time.perf_counter()
    e0 = math.sqrt(T.total_area / target)
    if th is None: th = face_thickness(S, T, 4.0 * e0)
    t_th = time.perf_counter() - t; t = time.perf_counter()
    edge = e0; hist = []
    for _ in range(P["passes"]):
        body, thinp, info = thin_regions(T, th, edge, P)
        ab = float(T.area[body].sum()); at = T.total_area - ab
        new = math.sqrt((ab + 2.0 * P["tri_density"] * at) / target)
        hist.append(round(edge, 4))
        if abs(new - edge) < 0.02 * edge: edge = new; break
        edge = new
    else:
        body, thinp, info = thin_regions(T, th, edge, P)
    ab = float(T.area[body].sum()); atp = float(T.area[thinp].sum()); aband = T.total_area - ab - atp
    q = edge * edge
    info.update(quad_edge_plain=round(e0, 4), quad_edge=round(edge, 4), edge_passes=hist,
                quads_planned=int(round(ab / q)), thin_tris_planned=int(round(2.0 * P["tri_density"] * atp / q)),
                band_tris_expected=int(round(2.0 * P["tri_density"] * aband / q)),
                t_thickness=round(t_th, 2), t_regions=round(time.perf_counter() - t, 2))
    return th, edge, body, thinp, info


def sub_arrays(T, fmask):
    f2 = T.f[fmask]; used = np.zeros(T.nv, bool); used[f2.ravel()] = True
    remap = np.cumsum(used) - 1
    return np.ascontiguousarray(T.v[used], np.float32), remap[f2].astype(np.uint32)


# ----------------------------------------------------------------------------- 2. parts
def border_tree(T, inside, other):
    """KD tree of the midpoints of source edges between an `inside` face and an `other` face. Returns (tree or None, ids of the `other` faces)."""
    k = (inside[T.pa] & other[T.pb]) | (inside[T.pb] & other[T.pa])
    if not k.any(): return None, np.zeros(0, np.int64)
    e = T.pe[k]; oth = np.where(other[T.pa[k]], T.pa[k], T.pb[k])
    mid = T.v[T.ev[e]].mean(1)
    kd = KDTree(len(mid))
    for i, p in enumerate(mid.tolist()): kd.insert(p, i)
    kd.balance()
    return kd, oth


def tidy_boundary(bm, rounds=3):
    """Remove ragged bits along open boundaries: faces with every corner on the boundary (ears, one-face-wide bridges),
    then the smaller fan at any vert where the boundary touches itself. Returns the number of faces removed."""
    n = 0
    for _ in range(rounds):
        bv = {v for e in bm.edges if len(e.link_faces) == 1 for v in e.verts}
        kill = [f for f in bm.faces if all(v in bv for v in f.verts) and sum(len(e.link_faces) == 1 for e in f.edges) >= 2]
        pinch = [v for v in bm.verts if v in bv and sum(len(e.link_faces) == 1 for e in v.link_edges) > 2]     # mesh order, not set order (T2)
        for v in pinch:
            fans = []; seen = set()
            for f0 in v.link_faces:
                if f0 in seen: continue
                fan = [f0]; seen.add(f0); stack = [f0]
                while stack:
                    x = stack.pop()
                    for e in x.edges:
                        if v in e.verts:
                            for y in e.link_faces:
                                if y not in seen: seen.add(y); fan.append(y); stack.append(y)
                fans.append(fan)
            fans.sort(key=len)
            for fan in fans[:-1]: kill.extend(fan)
        kill = [f for f in dict.fromkeys(kill) if f.is_valid]
        if not kill: break
        for f in kill: bm.faces.remove(f)
        n += len(kill)
        for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
        for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
    return n


def body_quads(S, T, body, quads, edge, P, border_kd):
    """Instant Meshes on the body faces only (an open mesh: the cuts are boundary loops), post-clean that keeps the cut loops open, snap."""
    vb, fb = sub_arrays(T, body)
    near = 1.25 * edge
    def keep_hole(cyc):
        if border_kd is None: return False
        k = sum(border_kd.find(v.co)[2] < near for v in cyc)
        return k >= 0.5 * len(cyc)
    bm, rep = C.remesh_to_target(vb, fb, quads, S, align=P["align"], clean_kw=dict(keep_hole=keep_hole))
    rep["tidy_removed"] = tidy_boundary(bm)
    C.project(bm, S)
    return bm, rep


def thin_tris(T, thinp, n_tris, name="hy_thin"):
    """Decimate (collapse) the thin part of the source to about n_tris triangles. Returns (v, f) arrays."""
    v, f = sub_arrays(T, thinp)
    me = bpy.data.meshes.new(name); me.from_pydata(v.astype(float).tolist(), [], f.tolist()); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new("dec", "DECIMATE"); md.ratio = min(1.0, max(n_tris, 4) / max(1, len(f))); md.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    m2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    b = bmesh.new(); b.from_mesh(m2); bmesh.ops.triangulate(b, faces=b.faces)
    # collapsed leftovers: faces on edges shared by more than two faces, loose bits
    for e in [e for e in b.edges if len(e.link_faces) > 2]:
        if not e.is_valid: continue
        fs = sorted(e.link_faces, key=lambda x: x.calc_area())
        for x in fs[:len(fs) - 2]:
            if x.is_valid: b.faces.remove(x)
    for e in [e for e in b.edges if not e.link_faces]: b.edges.remove(e)
    for x in [x for x in b.verts if not x.link_edges]: b.verts.remove(x)
    b.verts.index_update()
    ov = np.array([x.co[:] for x in b.verts], np.float64).reshape(-1, 3); of = np.array([[x.index for x in fc.verts] for fc in b.faces], np.int64).reshape(-1, 3)
    b.free(); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me); bpy.data.meshes.remove(m2)
    return ov, of


# ----------------------------------------------------------------------------- 3. stitch
def _coords(vs): return np.array([v.co[:] for v in vs], np.float64)


def zipper(bm, port, loop, cls_layer, max_cells=3_000_000):
    """Triangle strip between a body port and a thin-part loop. Both are vert cycles in new-face direction
    (so they run in opposite directions around the gap). Dynamic programming: minimal sum of squared rung lengths.
    Returns (faces, longest rung)."""
    Tr = loop[::-1]
    pc = _coords(port); tc = _coords(Tr); n, m = len(pc), len(tc)
    d2 = ((pc[:, None, :] - tc[None, :, :]) ** 2).sum(2) if n * m <= max_cells else None
    if d2 is not None:
        i0, j0 = np.unravel_index(int(np.argmin(d2)), d2.shape)
    else:
        kd = KDTree(m)
        for j, p in enumerate(tc.tolist()): kd.insert(p, j)
        kd.balance(); best = (1e30, 0, 0)
        for i in range(0, n, max(1, n // 200)):
            _, j, dist = kd.find(pc[i].tolist())
            if dist < best[0]: best = (dist, i, j)
        i0, j0 = best[1], best[2]
    port = port[i0:] + port[:i0]; Tr = Tr[j0:] + Tr[:j0]
    pc = np.roll(pc, -i0, 0); tc = np.roll(tc, -j0, 0)
    pcx = np.concatenate([pc, pc[:1]]); tcx = np.concatenate([tc, tc[:1]])             # index n / m = back at the start
    steps = []
    if d2 is not None and n * m <= 400_000:
        Dm = ((pcx[:, None, :] - tcx[None, :, :]) ** 2).sum(2).tolist()
        INF = 1e30; cost = [[INF] * (m + 1) for _ in range(n + 1)]; cost[0][0] = 0.0
        for i in range(n + 1):
            ci = cost[i]; cp = cost[i - 1] if i else None; Di = Dm[i]
            for j in range(m + 1):
                if i == 0 and j == 0: continue
                b = INF
                if i and cp[j] < b: b = cp[j]
                if j and ci[j - 1] < b: b = ci[j - 1]
                ci[j] = b + Di[j]
        i, j = n, m
        while i or j:
            if i and (not j or cost[i - 1][j] <= cost[i][j - 1]): steps.append(0); i -= 1
            else: steps.append(1); j -= 1
        steps.reverse()
    else:
        i = j = 0
        while i < n or j < m:
            if j >= m: s = 0
            elif i >= n: s = 1
            else:
                a = ((pcx[i + 1] - tcx[j]) ** 2).sum(); b = ((pcx[i] - tcx[j + 1]) ** 2).sum()
                # keep both loops advancing at the same relative pace
                s = 0 if a + 1e-3 * ((i + 1) / n - j / m) <= b + 1e-3 * ((j + 1) / m - i / n) else 1
            steps.append(s); i += (s == 0); j += (s == 1)
    faces = []; i = j = 0; longest = 0.0
    P = port + port[:1]; Q = Tr + Tr[:1]
    for s in steps:
        tri = (P[i], P[i + 1], Q[j]) if s == 0 else (Q[j + 1], Q[j], P[i])
        i += (s == 0); j += (s == 1)
        longest = max(longest, (P[i].co - Q[j].co).length)
        if len(set(tri)) < 3: continue
        try:
            f = bm.faces.new(tri); f[cls_layer] = 2; faces.append(f)
        except ValueError: pass
    return faces, longest


def cap_loop(bm, cyc, cls_layer):
    """Close one boundary loop with a triangle fan around its centre (used when a loop has no partner)."""
    c = bm.verts.new(sum((v.co for v in cyc), Vector()) / len(cyc)); out = []
    for a, b in zip(cyc, cyc[1:] + cyc[:1]):
        try:
            f = bm.faces.new((a, b, c)); f[cls_layer] = 2; out.append(f)
        except ValueError: pass
    return out


def label_loops(cycles, kd, oth, band_lab, near):
    """Band-component label for each boundary cycle (majority of its verts' nearest border edge), or -1 when it is not on a cut."""
    out = []
    for cyc in cycles:
        votes = {}; k = 0
        for v in cyc:
            _, i, d = kd.find(v.co)
            if d < near: k += 1; l = int(band_lab[oth[i]]); votes[l] = votes.get(l, 0) + 1
        out.append(max(votes, key=votes.get) if votes and k >= 0.5 * len(cyc) else -1)
    return out


def border_curves(T, body):
    """The cuts: closed curves of source edges between body faces and the rest.
    Returns (KD tree of edge midpoints, curve id per tree point, {id: dict(centre, radius, length)})."""
    k = body[T.pa] != body[T.pb]
    if not k.any(): return None, None, {}
    e = np.unique(T.pe[k]); a, b = T.ev[e, 0], T.ev[e, 1]
    cid = components(T.nv, a, b)[a]
    mid = T.v[T.ev[e]].mean(1); ln = T.elen[e]
    kd = KDTree(len(mid))
    for i, p in enumerate(mid.tolist()): kd.insert(p, i)
    kd.balance(); curves = {}
    for c in np.unique(cid):
        m = cid == c; cen = mid[m].mean(0)
        curves[int(c)] = dict(centre=cen, radius=float(np.linalg.norm(mid[m] - cen, axis=1).mean()), length=float(ln[m].sum()))
    return kd, cid, curves


def conform_weld(bm, port, loop, step, part_layer, closed=True):
    """Make the thin part end exactly on the body's open loop: every vert of the thin-part loop is merged into a port vert,
    and where the thin loop has no vert for a port vert its edge is split there first. The matching is monotone along both
    loops (dynamic programming over points sampled on the thin loop, minimal sum of squared distances).
    closed=False: `port` is an open chain of port verts (one thin loop of several along the same port); the thin loop
    starts at the chain's first vert and ends at its last.
    Returns dict(target map, new verts, longest move) or None."""
    Tr = loop[::-1]; n, m = len(port), len(Tr)
    pc = _coords(port); tc = _coords(Tr)
    kd = KDTree(m)
    for j, q in enumerate(tc.tolist()): kd.insert(q, j)
    kd.balance()
    if closed:
        best = (1e30, 0, 0)
        for i in range(n):
            _, j, dist = kd.find(pc[i].tolist())
            if dist < best[0]: best = (dist, i, j)
        i0, j0 = best[1], best[2]
        port = port[i0:] + port[:i0]; pc = np.roll(pc, -i0, 0)
    else:
        j0 = kd.find(pc[0].tolist())[1]
    Tr = Tr[j0:] + Tr[:j0]; tc = np.roll(tc, -j0, 0)
    seg = np.roll(tc, -1, 0) - tc; L = np.linalg.norm(seg, axis=1)
    nst = n + 1 if closed else n                         # states: port index (closed: index n = back at port[0])
    while True:
        cnt = np.maximum(1, np.ceil(L / step)).astype(np.int64); M = int(cnt.sum())
        if M * nst <= 150_000_000 or step > 1e6: break
        step *= 2
    if M < nst:                                          # tiny loop: sample finer so that every port vert can get a point
        cnt = np.maximum(cnt, int(math.ceil(nst / max(1, m))) + 1); M = int(cnt.sum())
    sk = np.repeat(np.arange(m), cnt); su = np.concatenate([np.arange(c) / c for c in cnt.tolist()]); sp = tc[sk] + su[:, None] * seg[sk]
    pcx = np.concatenate([pc, pc[:1]]) if closed else pc; INF = 1e30
    prev = np.full(nst, INF); prev[0] = ((sp[0] - pcx[0]) ** 2).sum()
    choice = np.zeros((M, nst), bool); sh = np.empty(nst)
    for j in range(1, M):
        d = ((pcx - sp[j]) ** 2).sum(1)
        sh[0] = INF; sh[1:] = prev[:-1]
        take = sh < prev
        prev = np.where(take, sh, prev) + d; choice[j] = take
    i = nst - 1
    if closed and prev[n - 1] < prev[n]: i = n - 1
    if prev[i] >= INF: return None
    assign = np.empty(M, np.int64)
    for j in range(M - 1, -1, -1):
        assign[j] = i
        if choice[j, i]: i -= 1
    if closed: assign %= n
    dist = np.linalg.norm(sp - pc[assign], axis=1)
    orig = su == 0
    target = {}; splits = {}; longest = 0.0
    has_orig = np.zeros(n, bool); has_orig[assign[orig]] = True
    for j in np.flatnonzero(orig).tolist():
        target[Tr[int(sk[j])]] = port[int(assign[j])]; longest = max(longest, float(dist[j]))
    order = np.argsort(assign, kind="stable"); bounds = np.searchsorted(assign[order], np.arange(n + 1))
    for i in np.flatnonzero(~has_orig).tolist():
        js = order[bounds[i]:bounds[i + 1]]
        if not len(js): return None
        j = int(js[np.argmin(dist[js])]); splits.setdefault(int(sk[j]), []).append((float(su[j]), i)); longest = max(longest, float(dist[j]))
    new = []
    for k, lst in splits.items():
        a, b = Tr[k], Tr[(k + 1) % m]; a0 = a.co.copy(); b0 = b.co.copy()
        e = bm.edges.get((a, b)); u_prev = 1.0
        if e is None: return None
        for u, i in sorted(lst, reverse=True):
            if u <= 0.0: continue
            e2, nv = bmesh.utils.edge_split(e, a, u / u_prev)
            nv.co = a0 + (b0 - a0) * u; nv[part_layer] = 1
            target[nv] = port[i]; new.append(nv)
            e = bm.edges.get((a, nv)); u_prev = u
            if e is None: return None
    return dict(target=target, new=new, longest=longest, port_verts=n, loop_verts=m, split=len(new))


def weld_port(bm, port, loops, step, part_layer):
    """One port, one or several thin loops along it. Several loops (the thin part pinched into pieces along the same body loop):
    every port vert goes to its nearest loop, each loop is welded to its run of port verts; neighbouring runs share their end vert.
    Returns list of conform_weld results (None entries = failed)."""
    if len(loops) == 1: return [conform_weld(bm, port, loops[0], step, part_layer)]
    pts = []
    for q, lp in enumerate(loops):
        for a, b in zip(lp, lp[1:] + lp[:1]):
            pts.append((a.co, q)); pts.append((a.co.lerp(b.co, 0.5), q))
    kd = KDTree(len(pts))
    for i, (c, q) in enumerate(pts): kd.insert(c, i)
    kd.balance()
    n = len(port); lab = [pts[kd.find(v.co)[1]][1] for v in port]
    # single-vert runs are noise: give them to the previous run
    for _ in range(2):
        for i in range(n):
            if lab[i] != lab[i - 1] and lab[i] != lab[(i + 1) % n]: lab[i] = lab[i - 1]
    starts = [i for i in range(n) if lab[i] != lab[i - 1]]
    if len(starts) < 2: return [conform_weld(bm, port, loops[lab[0]], step, part_layer)] + [None] * 0
    out = []; used = set()
    for a, b in zip(starts, starts[1:] + starts[:1]):
        q = lab[a]
        if q in used: out.append(None); continue          # a loop with two runs: not handled, the safety net closes what is left
        used.add(q)
        idx = []; i = a
        while True:
            idx.append(i)
            if i == b: break
            i = (i + 1) % n
        chain = [port[i] for i in idx]
        out.append(conform_weld(bm, chain, loops[q], step, part_layer, closed=False) if len(chain) >= 2 else None)
    return out


def _seg_dist(p, a, b):
    ab = b - a; l2 = ab.length_squared
    if l2 < 1e-20: return (p - a).length
    u = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    return (p - (a + ab * u)).length


def smooth_mask(T, U, min_area):
    """Tidy the uncovered mask: fill notches (a face with two or three uncovered neighbours joins), drop specks under min_area."""
    for _ in range(2):
        k = np.zeros(T.nf, np.int32); np.add.at(k, T.pa, U[T.pb]); np.add.at(k, T.pb, U[T.pa])
        U = U | (k >= 2)
    lab = face_components(T, U); m = lab >= 0
    if m.any():
        roots, inv = np.unique(lab[m], return_inverse=True); ar = np.bincount(inv, weights=T.area[m])
        small = np.zeros(T.nf, bool); small[np.flatnonzero(m)] = (ar < min_area)[inv]; U = U & ~small
    return U


def prune_body(bm, S, T, body, edge, min_island=12, rounds=6):
    """Throw away every body face that the result check would complain about, then say which part of the source the body
    still covers. Removed per round: faces away from the source (caps that Instant Meshes puts over a cut, webs), faces turned
    against the source, collapsed double layers, faces that hide source geometry more than one edge away (a cut-off spike),
    islands under min_island faces, ragged boundary bits.
    Returns (covered: bool per source vert, report). A source vert is covered when its nearest body point is not on the body's open border."""
    rep = dict(stray=0, flipped=0, collapsed=0, occluding=0, small_islands=0, tidy=0, rounds=0, converged=False, round_limit=rounds)
    vsel = np.unique(T.f[body]); n = len(vsel)
    # thin-side verts just beyond the planned cuts: the body must be open there, so nothing of it may lie over them
    inb = np.zeros(T.nv, bool); inb[vsel] = True
    cutv = np.zeros(T.nv, bool); cutv[np.unique(T.f[~body])] = True; cutv &= inb
    if cutv.any():
        d = vert_dist(T, np.flatnonzero(cutv), 0.75 * edge); vnear = np.flatnonzero(np.isfinite(d) & ~inb)
    else: vnear = np.zeros(0, np.int64)
    rep["cut_side_verts"] = int(len(vnear))
    P = [Vector(p) for p in T.v[np.concatenate([vsel, vnear])].tolist()]; nall = len(P)
    vface = [None] * nall; vloc = [None] * nall; vdist = np.zeros(nall); todo = list(range(nall))
    tol = 1e-3
    for rnd in range(rounds):
        rep["rounds"] = rnd + 1
        bm.faces.ensure_lookup_table(); bm.faces.index_update(); bm.normal_update()
        if not bm.faces: rep["converged"] = True; break
        lb = BVHTree.FromBMesh(bm); kill = {}
        # per-face tests
        rc = lb.ray_cast; eps = 0.03 * edge
        for f in bm.faces:
            c = f.calc_center_median(); loc, nrm, idx, dist = S.bvh.find_nearest(c)
            if loc is None: continue
            if dist > 0.5 * edge: kill[f] = None; rep["stray"] += 1; continue
            if f.normal.dot(nrm) < -0.2: kill[f] = None; rep["flipped"] += 1; continue
            h = rc(c - f.normal * 1e-4, -f.normal, eps)
            if h[0] is not None and h[2] != f.index:
                hs = S.bvh.ray_cast(loc - nrm * 1e-4, -nrm, 2 * eps)
                if hs[0] is None: kill[f] = None; kill[bm.faces[h[2]]] = None; rep["collapsed"] += 1
        # source verts -> nearest body point
        fn = lb.find_nearest; faces = bm.faces
        for i in todo:
            loc, nrm, idx, dist = fn(P[i])
            f = faces[idx]; vface[i] = f; vloc[i] = loc; vdist[i] = dist
            if (dist > edge or i >= n) and f not in kill:
                # hidden geometry: only when the nearest point is inside the face (beyond the open border it is simply "not covered").
                # A cut-side vert under a border face that hangs over the cut by under half an edge is fine: it counts as covered.
                bd = [_seg_dist(loc, e.verts[0].co, e.verts[1].co) for e in f.edges if len(e.link_faces) == 1]
                if not bd or (min(bd) > (tol if i < n else 0.5 * edge)):
                    kill[f] = None; rep["occluding"] += 1
        if kill:
            for f in kill:
                if f.is_valid: bm.faces.remove(f)
        k = 0
        for comp in C.face_islands(bm):
            if len(comp) < min_island:
                for f in comp: bm.faces.remove(f); k += 1
        rep["small_islands"] += k
        for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
        for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
        t = tidy_boundary(bm); rep["tidy"] += t
        if not kill and not k and not t: rep["converged"] = True; break
        todo = [i for i in range(nall) if not vface[i].is_valid]
    else:
        # faces went in the last round: the verts that pointed at them need a new nearest point
        bm.faces.ensure_lookup_table(); bm.faces.index_update()
        if bm.faces:
            lb = BVHTree.FromBMesh(bm); fn = lb.find_nearest; faces = bm.faces
            for i in todo:
                loc, nrm, idx, dist = fn(P[i]); vface[i] = faces[idx]; vloc[i] = loc; vdist[i] = dist
    covered = np.zeros(T.nv, bool)
    if bm.faces:
        # final pass. Covered = some body face within reach has the vert's projection inside it (not on the body's open border)
        # and faces the same way as the source there. "Some face", not "the nearest": next to another sheet (cloth layers, hair
        # on a head) the nearest body point can be the open border of the wrong sheet.
        bm.faces.ensure_lookup_table(); bm.faces.index_update(); bm.normal_update()
        lb = BVHTree.FromBMesh(bm); fn = lb.find_nearest; fr = lb.find_nearest_range; faces = bm.faces
        VN = T.vn[np.concatenate([vsel, vnear])].tolist(); reach = 0.6 * edge; near0 = 0.1 * edge
        cov = np.zeros(nall, bool); segs = {}; slow = 0
        def inside(loc, idx):
            sg = segs.get(idx)
            if sg is None: sg = segs[idx] = [(e.verts[0].co, e.verts[1].co) for e in faces[idx].edges if len(e.link_faces) == 1]
            return not sg or not any(_seg_dist(loc, a, b_) < tol for a, b_ in sg)
        for i in range(nall):
            loc, nrm, idx, dist = fn(P[i]); vn = VN[i]; vdist[i] = dist
            if inside(loc, idx) and (dist < reach or nrm[0] * vn[0] + nrm[1] * vn[1] + nrm[2] * vn[2] > 0): cov[i] = True; continue
            slow += 1
            for loc, nrm, idx, dist in fr(P[i], reach):
                if nrm[0] * vn[0] + nrm[1] * vn[1] + nrm[2] * vn[2] > 0.2 and inside(loc, idx): cov[i] = True; break
        covered[vsel] = cov[:n]; covered[vnear] = cov[n:]
        rep["far_covered_verts"] = int((cov[:n] & (vdist[:n] > edge)).sum()); rep["overhang_covered_verts"] = int(cov[n:].sum()); rep["coverage_second_looks"] = slow
    rep["covered_vert_share"] = round(float(covered[vsel].mean()), 4) if n else 0.0
    return covered, rep


def source_cycles(T, U):
    """Closed loops of the border between uncovered (U) and covered source faces, as source vert index arrays, walked in the
    winding direction of the U faces (the direction a face added on the body side must NOT have, i.e. the port's "new face" direction).
    Loops that pass a vert twice cannot be walked and are left out (their verts fall back to nearest-vert welding)."""
    f = T.f[U]
    if not len(f): return []
    fid = np.flatnonzero(U)
    # an edge is on the border when its other face is covered
    eu = np.zeros(len(T.ev), np.int32); np.add.at(eu, T.fe[fid].ravel(), 1)
    cut = (eu < T.ecnt)                                            # some face on this edge is not in U
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]); b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    k = cut[np.concatenate([T.fe[fid, 0], T.fe[fid, 1], T.fe[fid, 2]])]
    a = a[k]; b = b[k]
    if not len(a): return []
    outdeg = np.bincount(a, minlength=T.nv)
    nxt = {}; bad = set(np.flatnonzero(outdeg > 1).tolist())
    for x, y in zip(a.tolist(), b.tolist()): nxt[x] = y
    seen = set(); out = []
    for x0 in nxt:
        if x0 in seen: continue
        cyc = []; x = x0; ok = True
        while x not in seen:
            seen.add(x); cyc.append(x)
            if x in bad: ok = False
            x = nxt.get(x)
            if x is None: ok = False; break
        if ok and x == x0 and len(cyc) >= 3: out.append(np.array(cyc, np.int64))
    return out


def unpinch(T, U, rounds=4):
    """Where the uncovered region touches itself in one vert, add the faces around that vert, so that its border is made of simple loops."""
    n = 0
    for _ in range(rounds):
        fid = np.flatnonzero(U)
        if not len(fid): break
        eu = np.zeros(len(T.ev), np.int32); np.add.at(eu, T.fe[fid].ravel(), 1)
        cut = eu < T.ecnt
        f = T.f[fid]; a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
        k = cut[np.concatenate([T.fe[fid, 0], T.fe[fid, 1], T.fe[fid, 2]])]
        pin = np.bincount(a[k], minlength=T.nv) > 1
        if not pin.any(): break
        add = pin[T.f].any(1) & ~U
        if not add.any(): break
        U = U | add; n += int(pin.sum())
    return U, n


def monotone_assign(pc, sp):
    """Port loop pc (n, 3) and a denser source loop sp (m, 3), both closed and walked the same way. Returns for every source vert
    the index of the port vert it merges into: monotone along both loops, every port vert gets at least one source vert,
    minimal sum of squared distances (dynamic programming). None when the source loop has fewer verts than the port."""
    n, m = len(pc), len(sp)
    if m < n or n < 3: return None
    kd = KDTree(m)
    for j, q in enumerate(sp.tolist()): kd.insert(q, j)
    kd.balance(); best = (1e30, 0, 0)
    for i in range(0, n, max(1, n // 400)):
        _, j, d = kd.find(pc[i].tolist())
        if d < best[0]: best = (d, i, j)
    i0, j0 = best[1], best[2]
    pcx = np.roll(pc, -i0, 0); pcx = np.concatenate([pcx, pcx[:1]]); spx = np.roll(sp, -j0, 0)
    if m * (n + 1) > 400_000_000: return None
    INF = 1e30; prev = np.full(n + 1, INF); prev[0] = ((spx[0] - pcx[0]) ** 2).sum()
    choice = np.zeros((m, n + 1), bool); sh = np.empty(n + 1)
    for j in range(1, m):
        d = ((pcx - spx[j]) ** 2).sum(1)
        sh[0] = INF; sh[1:] = prev[:-1]
        take = sh < prev
        prev = np.where(take, sh, prev) + d; choice[j] = take
    i = n if prev[n] <= prev[n - 1] else n - 1
    if prev[i] >= INF: return None
    a = np.empty(m, np.int64)
    for j in range(m - 1, -1, -1):
        a[j] = i
        if choice[j, i]: i -= 1
    out = np.empty(m, np.int64); out[(np.arange(m) + j0) % m] = (a + i0) % n
    return out


def attach_locked(bm, T, U, edge, ntri, max_weld=1.0):
    """Stitch approach 3 (the one that works): join the uncovered source triangles to the body at SOURCE resolution, then decimate
    them with the seam locked.
      1. every source vert on the border of the uncovered region is merged into the nearest open-border vert of the body
         (the source is 4-10 times denser than the quads, so every body border vert gets a partner and the match is plain nearest-vert);
      2. Decimate (collapse) with a vertex group that holds only the thin-part verts: Blender then never moves or removes a
         body vert, and the quads stay quads.
    Returns (new bmesh with layers cls / part, report)."""
    rep = {}
    bm.verts.index_update(); nb = len(bm.verts)
    bco = np.array([v.co[:] for v in bm.verts], np.float64).reshape(-1, 3)
    bf = [[v.index for v in f.verts] for f in bm.faces]
    port = [v.index for v in bm.verts if v.is_boundary]
    fU = T.f[U]
    usedU = np.zeros(T.nv, bool); usedU[fU.ravel()] = True
    usedN = np.zeros(T.nv, bool); usedN[T.f[~U].ravel()] = True
    remap = np.full(T.nv, -1, np.int64); nweld = 0; longest = 0.0; far = 0
    lim = max_weld * edge
    if port:
        # the body's open loops, and the loops of the uncovered region's border (source verts, same walking direction as the port)
        pcyc = [c for c, ok in C.boundary_cycles(bm) if ok and len(c) >= 3]
        pidx = [[v.index for v in c] for c in pcyc]
        kd = KDTree(len(port)); owner = {}
        for q, c in enumerate(pidx):
            for j in c: owner[j] = q
        for i, j in enumerate(port): kd.insert(bco[j], i)
        kd.balance()
        ucyc = source_cycles(T, U)
        rep["port_loops"] = len(pidx); rep["source_loops"] = len(ucyc); groups = {}
        loose = []
        for c in ucyc:
            votes = {}; k = 0
            for q in T.v[c[::max(1, len(c) // 200)]].tolist():
                _, i, d = kd.find(q)
                if d < lim and port[i] in owner: k += 1; o = owner[port[i]]; votes[o] = votes.get(o, 0) + 1
            if votes: groups.setdefault(max(votes, key=votes.get), []).append(c)
            else: loose.append(c)
        done = np.zeros(T.nv, bool); n_dp = n_multi = n_short = 0
        for q, cs in groups.items():
            if len(cs) != 1: n_multi += 1; continue
            c = cs[0]; pc = bco[pidx[q]]; a_ = monotone_assign(pc, T.v[c])
            if a_ is None: n_short += 1; continue
            tgt = np.array(pidx[q], np.int64)[a_]
            d = np.linalg.norm(T.v[c] - bco[tgt], axis=1)
            remap[c] = tgt; done[c] = True; n_dp += 1; nweld += len(c); longest = max(longest, float(d.max()))
        rep["loops_matched"] = n_dp; rep["ports_with_several_loops"] = n_multi; rep["loops_shorter_than_port"] = n_short; rep["source_loops_not_at_a_port"] = len(loose)
        rep["port_loops_without_source_loop"] = len(pidx) - len(groups)
        # what the loop matching did not take (several loops on one port, loops walked wrongly): plain nearest border vert
        rest = np.flatnonzero(usedU & usedN & ~done); nn = 0
        for i, q in zip(rest.tolist(), T.v[rest].tolist()):
            _, j, d = kd.find(q)
            if d < lim: remap[i] = port[j]; nn += 1; longest = max(longest, d)
            else: far += 1
        rep["port_verts"] = len(port); rep["welded_by_nearest"] = nn; nweld += nn
    rep["welded_source_verts"] = nweld; rep["border_verts_too_far"] = far; rep["longest_move"] = round(longest / edge, 2)
    if port:
        # an uncovered patch with a cut border of which no vert found the body border: the body is closed over it (the patch came from
        # a false "not covered"). Joining it would put a second skin there, so it is left out; the coverage check sees it if that was wrong.
        labU = face_components(T, U); fidU = np.flatnonzero(U)
        roots, inv = np.unique(labU[fidU], return_inverse=True)
        welded_f = (remap[T.f[fidU]] >= 0).any(1); cut_f = usedN[T.f[fidU]].any(1)
        has_w = np.bincount(inv, weights=welded_f, minlength=len(roots)) > 0; has_c = np.bincount(inv, weights=cut_f, minlength=len(roots)) > 0
        orphan = has_c & ~has_w
        if orphan.any():
            U = U.copy(); U[fidU[orphan[inv]]] = False; fU = T.f[U]
            usedU = np.zeros(T.nv, bool); usedU[fU.ravel()] = True
        rep["orphan_patches_left_out"] = int(orphan.sum()); rep["orphan_area_q"] = round(float(T.area[fidU[orphan[inv]]].sum() / (edge * edge)), 1)
    free = usedU & (remap < 0); remap[free] = nb + np.arange(int(free.sum()))
    f2 = remap[fU]; ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2]); f2 = f2[ok]
    # several source triangles can land on the same three verts (a small hole in the body: all its corners merge into the rim)
    key = np.sort(f2, axis=1); _, first = np.unique(key, axis=0, return_index=True); rep["duplicate_tris_dropped"] = int(len(f2) - len(first)); f2 = f2[np.sort(first)]
    # ... or build a fin on an edge that already has two faces: keep the two largest faces per edge among body-only edges
    bset = set()
    for x in bf:
        for a_, b_ in zip(x, x[1:] + x[:1]): bset.add((a_, b_) if a_ < b_ else (b_, a_))
    onb = (f2 < nb)
    cand = np.flatnonzero(onb.sum(1) >= 2); drop = []; seen = {}
    if len(cand):
        co_all = np.concatenate([bco, T.v[free]])
        ar = np.linalg.norm(np.cross(co_all[f2[cand, 1]] - co_all[f2[cand, 0]], co_all[f2[cand, 2]] - co_all[f2[cand, 0]]), axis=1)
        for k in np.argsort(-ar, kind="stable").tolist():
            tri = f2[cand[k]].tolist(); bad = False; es = []
            for a_, b_ in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                if a_ < nb and b_ < nb:
                    e_ = (a_, b_) if a_ < b_ else (b_, a_); es.append(e_)
                    # a body border edge has one body face: room for one thin triangle; an edge between two border verts that is not a body edge: room for two
                    if seen.get(e_, 0) >= (1 if e_ in bset else 2): bad = True
            if bad: drop.append(cand[k])
            else:
                for e_ in es: seen[e_] = seen.get(e_, 0) + 1
    rep["fin_tris_dropped"] = len(drop)
    if drop:
        keep = np.ones(len(f2), bool); keep[drop] = False; f2 = f2[keep]
    co = np.concatenate([bco, T.v[free]]); nv = len(co)
    if len(f2):
        he = np.concatenate([f2[:, [0, 1]], f2[:, [1, 2]], f2[:, [2, 0]]]); key = he.min(1) * nv + he.max(1)
        uk, cn = np.unique(key, return_counts=True); rep["thin_edges_over_two_faces_before_decimate"] = int((cn > 2).sum())
    # the thin part alone goes through the Decimate modifier (the quads never enter it); its seam verts carry the body vert index
    # and are outside the vertex group, so they are neither moved nor removed
    used = np.zeros(nv, bool); used[f2.ravel()] = True; loc = np.cumsum(used) - 1; ids = np.flatnonzero(used)
    me = bpy.data.meshes.new("hy_thin"); n3 = len(f2)
    me.vertices.add(len(ids)); me.loops.add(3 * n3); me.polygons.add(n3)
    me.vertices.foreach_set("co", co[ids].ravel()); me.loops.foreach_set("vertex_index", loc[f2].ravel().astype(np.int32))
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * n3, 3, dtype=np.int32)); me.polygons.foreach_set("loop_total", np.full(n3, 3, np.int32))
    # verts on the source's own open edges are locked too: a flat card (two triangles, zero collapse cost) would otherwise be decimated away
    sopen = np.zeros(T.nv, bool); sopen[T.ev[T.ecnt == 1].ravel()] = True
    src_of = np.full(nv, -1, np.int64); src_of[remap[free]] = np.flatnonzero(free)
    lockv = (ids >= nb) & sopen[np.maximum(src_of[ids], 0)] & (src_of[ids] >= 0)
    rep["source_border_verts_locked"] = int(lockv.sum())
    a = me.attributes.new("bid", "INT", "POINT"); a.data.foreach_set("value", np.where(ids < nb, ids + 1, np.where(lockv, -1, 0)).astype(np.int32))
    me.update(calc_edges=True); me.validate()
    ob = bpy.data.objects.new("hy_thin", me); bpy.context.scene.collection.objects.link(ob)
    bid = np.zeros(len(me.vertices), np.int32); me.attributes["bid"].data.foreach_get("value", bid)
    vg = ob.vertex_groups.new(name="thin"); vg.add(np.flatnonzero(bid == 0).tolist(), 1.0, "REPLACE")
    ntri = ntri + len(port)                                # one triangle per body border edge is the least the seam needs
    rep["thin_tris_wanted"] = ntri; thin_now = len(me.polygons)
    md = ob.modifiers.new("dec", "DECIMATE"); md.use_collapse_triangulate = True
    if (bid != 0).any(): md.vertex_group = "thin"; md.vertex_group_factor = 1000.0
    md.ratio = float(min(1.0, max(1e-5, ntri / max(1, thin_now))))
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    m2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    nv2 = len(m2.vertices); co2 = np.zeros(nv2 * 3); m2.vertices.foreach_get("co", co2); co2 = co2.reshape(-1, 3)
    bid2 = np.zeros(nv2, np.int32)
    if "bid" in m2.attributes: m2.attributes["bid"].data.foreach_get("value", bid2)
    lt = np.zeros(len(m2.polygons), np.int32); m2.polygons.foreach_get("loop_total", lt)
    lv = np.zeros(len(m2.loops), np.int32); m2.loops.foreach_get("vertex_index", lv)
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me); bpy.data.meshes.remove(m2)
    rep["thin_tris_before_decimate"] = thin_now; rep["thin_tris_after_decimate"] = int(len(lt))
    rep["seam_verts_before"] = int((bid > 0).sum()); rep["seam_verts_after"] = int((bid2 > 0).sum())
    if bid2.max(initial=0) > 0:
        moved = np.linalg.norm(co2[bid2 > 0] - bco[bid2[bid2 > 0] - 1], axis=1); rep["seam_verts_moved"] = int((moved > 1e-5).sum())
    cls = bm.faces.layers.int.new("cls"); prt = bm.verts.layers.int.new("part")
    bm.verts.ensure_lookup_table(); bv = bm.verts
    vs = [bv[b_ - 1] if b_ > 0 else None for b_ in bid2.tolist()]
    for i, q in enumerate(co2.tolist()):
        if vs[i] is None: x = bm.verts.new(q); x[prt] = 1; vs[i] = x
    k = 0; dup = 0
    for n_ in lt.tolist():
        tri = [vs[i] for i in lv[k:k + n_].tolist()]; k += n_
        if len(set(tri)) < 3: continue
        try: bm.faces.new(tri)[cls] = 1
        except ValueError: dup += 1
    rep["thin_faces_refused"] = dup
    bm.verts.index_update(); bm.faces.index_update(); bm.normal_update()
    return bm, rep


class EdgeSet:
    """Distance from a point to a set of source edges (the source's own open or non-manifold edges)."""
    def __init__(self, T, mask):
        self.bvh = None
        if mask.any():
            ev = T.ev[mask]; a = T.v[ev[:, 0]]; b = T.v[ev[:, 1]]; n = len(ev)
            c = b + 1e-4 * (np.abs(b - a)[:, [1, 2, 0]] + 1e-3)             # a sliver triangle per edge
            self.bvh = BVHTree.FromPolygons(np.concatenate([a, b, c]).tolist(), [[i, i + n, i + 2 * n] for i in range(n)], all_triangles=True)
    def near(self, p, r):
        return self.bvh is not None and self.bvh.find_nearest(p, r)[0] is not None


def close_leftovers(bm, T, edge, cls):
    """Safety net: any loop that is still open and is not an open edge of the source is closed (3 edges: one triangle, more: a fan).
    Returns (loops closed, edges closed)."""
    sbd = EdgeSet(T, T.ecnt == 1)
    bm.normal_update(); net = 0; net_edges = 0
    for c, ok in C.boundary_cycles(bm):
        if not ok or len(c) < 3 or not all(v.is_valid for v in c): continue
        if sum(sbd.near(v.co, 0.5 * edge) for v in c) >= 0.5 * len(c): continue      # the source is open here too
        net += 1; net_edges += len(c)
        if len(c) == 3:
            try: bm.faces.new(c)[cls] = 2
            except ValueError: pass
        else: cap_loop(bm, c, cls)
    # loops the walk could not follow (they touch themselves): Blender's own hole fill, then triangles
    left = [e for e in bm.edges if len(e.link_faces) == 1 and not sbd.near((e.verts[0].co + e.verts[1].co) / 2, 0.5 * edge)]
    if left:
        try:
            fs = bmesh.ops.holes_fill(bm, edges=left, sides=0)["faces"]
            for f in fs: f[cls] = 2
            ng = [f for f in fs if len(f.verts) > 3]
            if ng:
                for f in bmesh.ops.triangulate(bm, faces=ng)["faces"]: f[cls] = 2
            net += 1; net_edges += len(left)
        except Exception: pass
    return net, net_edges


def seal(bm, S, T, edge, cls, part, rounds=6):
    """Last step of the weld stitch: make the seam clean. Per round: delete thin triangles that came out turned over (an edge
    walked the same way by both of its faces: body quads are never deleted), thin faces on edges with more than two faces,
    lone triangles; then close what is open. Stops when a round changes nothing."""
    rep = dict(turned_tris=0, nonmanifold_thin_faces=0, lone_tris=0, loops_closed=0, edges_closed=0, rounds=0, converged=False, round_limit=rounds)
    sbd = EdgeSet(T, T.ecnt == 1)
    at_source_border = lambda e: sbd.near((e.verts[0].co + e.verts[1].co) / 2, 0.5 * edge)
    lab = face_components(T); roots, comp_lab = np.unique(lab, return_inverse=True); comp_area = np.bincount(comp_lab, weights=T.area)
    for rnd in range(rounds):
        rep["rounds"] = rnd + 1
        kill = {}                                        # insertion-ordered (a set of bmesh faces iterates in memory-address order: T2)
        for e in bm.edges:
            ll = e.link_loops
            if len(ll) == 2 and ll[0].vert is ll[1].vert:
                fa, fb = ll[0].face, ll[1].face; ta, tb = fa[cls] != 0, fb[cls] != 0
                if ta and tb: kill[min(fa, fb, key=lambda x: x.calc_area())] = None
                elif ta: kill[fa] = None
                elif tb: kill[fb] = None
        for f in kill: bm.faces.remove(f)
        rep["turned_tris"] += len(kill); changed = len(kill)
        k = 0
        for e in [e for e in bm.edges if len(e.link_faces) > 2]:
            if not e.is_valid: continue
            fs = sorted(e.link_faces, key=lambda x: (x[cls] == 0, x.calc_area()))
            for x in fs[:len(fs) - 2]:
                if x.is_valid and x[cls] != 0: bm.faces.remove(x); k += 1
        rep["nonmanifold_thin_faces"] += k; changed += k
        k = 0
        for comp in C.face_islands(bm):
            # debris: an island made of thin triangles only that is not a whole part of the source (a patch that found no body border
            # and was closed on itself, two triangles back to back ...). A real small part (a card, a floating button) has about
            # the area of its source part and stays.
            if any(x[cls] == 0 for x in comp): continue
            ar = sum(x.calc_area() for x in comp)
            if ar > 30.0 * edge * edge: continue
            fi = S.bvh.find_nearest(comp[0].calc_center_median())[2]
            if fi is not None and ar < 0.3 * comp_area[comp_lab[fi]]:
                for x in comp: bm.faces.remove(x); k += 1
        rep["lone_tris"] += k; changed += k
        if rnd >= 2:
            # the same spots keep coming back: open them one ring wider (thin faces only) before closing again
            ov = {v for e in bm.edges if len(e.link_faces) == 1 and not at_source_border(e) for v in e.verts}
            ring = [f for f in bm.faces if f[cls] != 0 and any(v in ov for v in f.verts)]
            for f in ring: bm.faces.remove(f)
            rep["ring_faces_removed"] = rep.get("ring_faces_removed", 0) + len(ring)
        for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
        for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
        a, b = close_leftovers(bm, T, edge, cls)
        rep["loops_closed"] += a; rep["edges_closed"] += b
        if not changed and not a: rep["converged"] = True; break
    return rep


def hybrid(S, T, target=10000, th=None, **opts):
    """Returns (bmesh, report). The bmesh has a face int layer 'cls' (0 body, 1 thin triangles, 2 stitch) and a vert int layer 'part'."""
    P = dict(DEF, **opts); R = dict(params=P, target=target); t0 = time.perf_counter()
    if P["stitch"] == "strip" and P["gap"] <= 0: P["gap"] = 1.0
    th, edge, body, thinp, info = plan(S, T, target, P, th)
    R["plan"] = info
    band = ~body & ~thinp
    R["thin_area_share_planned"] = round(1.0 - info["body_share"], 4)
    t = time.perf_counter()
    kd_c, cid, curves = border_curves(T, body)
    st = dict(method=P["stitch"], cuts=len(curves), ports=0, loops=0, stitched=0, problems=[], ports_filled=0, capped=0, strip_tris=0, longest_move=0.0)
    # --- body
    U = ~body
    if body.any():
        bm, rep = body_quads(S, T, body, max(100, info["quads_planned"]), edge, P, kd_c)
        R["body"] = dict(loop=rep["loop"], clean={k: v for k, v in rep["clean"].items() if k != "holes_large_left"}, holes_large_left=len(rep["clean"]["holes_large_left"]),
                         tidy_removed=rep["tidy_removed"], faces_before_prune=len(bm.faces))
        R["t_body"] = round(time.perf_counter() - t, 2); t = time.perf_counter()
        if P["stitch"] != "strip":
            covered, R["prune"] = prune_body(bm, S, T, body, edge, min_island=int(P["body_min"]))
            U = ~covered[T.f].all(1)
            U = smooth_mask(T, U, 0.15 * edge * edge)
            U, R["prune"]["unpinched_verts"] = unpinch(T, U)
            R["t_prune"] = round(time.perf_counter() - t, 2); t = time.perf_counter()
        R["body"]["faces"] = len(bm.faces)
    else:
        bm = bmesh.new(); R["body"] = dict(faces=0); R["t_body"] = 0.0
    if P["stitch"] == "strip": U = thinp
    R["_masks"] = (body, U, th)
    R["thin_area_share"] = round(float(T.area[U].sum() / T.total_area), 4)
    nthin = 0
    if P["stitch"] == "weld":
        ntri = int(round(2.0 * P["tri_density"] * float(T.area[U].sum()) / (edge * edge))) if U.any() else 0
        if U.any():
            bm, R["attach"] = attach_locked(bm, T, U, edge, ntri)
        cls = bm.faces.layers.int.get("cls") or bm.faces.layers.int.new("cls"); part = bm.verts.layers.int.get("part") or bm.verts.layers.int.new("part")
        nthin = sum(1 for f in bm.faces if f[cls] == 1)
        R["t_thin"] = round(time.perf_counter() - t, 2); t = time.perf_counter()
        for f in bm.faces:
            if f[cls] == 1 and any(v[part] == 0 for v in f.verts): f[cls] = 2
        R["seal"] = seal(bm, S, T, edge, cls, part)
        st["net_loops_closed"], st["net_edges_closed"] = R["seal"]["loops_closed"], R["seal"]["edges_closed"]
        for f in bm.faces:
            if f[cls] == 1 and any(v[part] == 0 for v in f.verts): f[cls] = 2
        st["strip_tris"] = sum(1 for f in bm.faces if f[cls] == 2)
        if "attach" in R: st["longest_move"] = R["attach"]["longest_move"]; st["ports"] = R["attach"].get("port_verts", 0)
    else: cls = bm.faces.layers.int.new("cls"); part = bm.verts.layers.int.new("part")
    # --- thin part (approaches 1, 2 and "shells"): the source faces the body does not cover, decimated on their own
    if U.any() and P["stitch"] != "weld":
        ntri = int(round(2.0 * P["tri_density"] * float(T.area[U].sum()) / (edge * edge)))
        tv, tf = thin_tris(T, U, ntri)
        vs = [bm.verts.new(p) for p in tv.tolist()]
        for x in vs: x[part] = 1
        for a, b, c in tf.tolist():
            try:
                f = bm.faces.new((vs[a], vs[b], vs[c])); f[cls] = 1; nthin += 1
            except ValueError: pass
    R["thin_tris"] = nthin
    if P["stitch"] != "weld": R["t_thin"] = round(time.perf_counter() - t, 2); t = time.perf_counter()
    bm.verts.index_update(); bm.normal_update()
    # --- stitch
    near = 1.5 * edge
    if P["stitch"] in ("loopweld", "shells") and nthin and R["body"]["faces"]:
        cycles = [c for c, ok in C.boundary_cycles(bm) if ok and len(c) >= 3]
        pc = [c for c in cycles if c[0][part] == 0]; tc = [c for c in cycles if c[0][part] == 1]
        # every body loop is a port; a thin-part loop belongs to the port it runs along
        pts = []
        for j, c in enumerate(pc):
            for a, b in zip(c, c[1:] + c[:1]): pts.append((a.co, j)); pts.append(((a.co + b.co) / 2, j))
        kd = KDTree(len(pts))
        for i, (q, j) in enumerate(pts): kd.insert(q, i)
        kd.balance(); groups = {j: [] for j in range(len(pc))}; st["ports"] = len(pc)
        for c in tc:
            votes = {}; k = 0
            for v in c:
                _, i, d = kd.find(v.co)
                if d < 0.75 * edge: k += 1; j = pts[i][1]; votes[j] = votes.get(j, 0) + 1
            if votes and k >= 0.5 * len(c): groups[max(votes, key=votes.get)].append(c); st["loops"] += 1
        wmap = {}; new = []; seam_ports = set(); lone_ports = []
        for j, ts in groups.items():
            p_ = pc[j]
            if not ts: lone_ports.append(p_); continue
            ts = sorted(ts, key=len, reverse=True)
            if len(ts) > 1: st["multi_loop_ports"] = st.get("multi_loop_ports", 0) + 1
            if P["stitch"] == "shells":
                st["capped"] += 1 + len(ts); cap_loop(bm, p_, cls)
                for x in ts: cap_loop(bm, x, cls)
                continue
            ws = weld_port(bm, p_, ts, 0.25 * edge, part)
            if any(w is None for w in ws): st["problems"].append(dict(port=len(p_), loops=[len(x) for x in ts], failed=sum(w is None for w in ws)))
            for w in ws:
                if w is None: continue
                wmap.update(w["target"]); new += w["new"]
                st["longest_move"] = max(st["longest_move"], w["longest"])
                st.setdefault("welds", []).append((w["port_verts"], w["loop_verts"], w["split"], round(w["longest"] / edge, 2)))
            seam_ports.update(p_); st["stitched"] += 1
        if wmap:
            ng = list({f for v in new for f in v.link_faces if len(f.verts) > 3})
            if ng: bmesh.ops.triangulate(bm, faces=ng)
            bmesh.ops.weld_verts(bm, targetmap=wmap)
            for v in seam_ports:
                if not v.is_valid: continue
                for f in v.link_faces:
                    if f[cls] == 1: f[cls] = 2
        # body loops with nothing behind them (a crack, a pinhole): close them
        if P["stitch"] == "loopweld":
            el = np.array([e.calc_length() for e in bm.edges if e.verts[0][part] == 0 and e.verts[1][part] == 0]); med = float(np.median(el)) if len(el) else edge
            for p_ in lone_ports:
                if not all(v.is_valid for v in p_): continue
                r = C.fill_hole(bm, p_, med, max_width=4.5)
                if r["faces"] is None: cap_loop(bm, p_, cls); st["capped"] += 1
                st["ports_filled"] += 1
            # safety net: whatever is still open and is not an open edge of the source gets closed (small: a fan; the count is reported)
            sb = T.ecnt == 1; skd = None
            if sb.any():
                mid = T.v[T.ev[sb]].mean(1); skd = KDTree(len(mid))
                for i, q in enumerate(mid.tolist()): skd.insert(q, i)
                skd.balance()
            bm.normal_update(); net = 0; net_edges = 0
            for c, ok in C.boundary_cycles(bm):
                if not ok or len(c) < 3 or not all(v.is_valid for v in c): continue
                if skd is not None and sum(skd.find(v.co)[2] < 0.5 * edge for v in c) >= 0.5 * len(c): continue      # the source is open here too
                net += 1; net_edges += len(c)
                if len(c) == 3:
                    try: bm.faces.new(c)[cls] = 2
                    except ValueError: pass
                else: cap_loop(bm, c, cls)
            st["net_loops_closed"] = net; st["net_edges_closed"] = net_edges
        st["split_verts"] = len(new); st["longest_move"] = round(st["longest_move"] / edge, 2)
        if "welds" in st: st["welds"] = sorted(st["welds"], key=lambda x: -x[3])[:12]
        st["strip_tris"] = sum(1 for f in bm.faces if f[cls] == 2)
    elif P["stitch"] == "strip" and band.any() and nthin:
        kd_b, oth_b = border_tree(T, body, band)
        band_lab = face_components(T, band)
        kd_t, oth_t = border_tree(T, thinp, band)
        cycles = [c for c, ok in C.boundary_cycles(bm) if ok and len(c) >= 3]
        pc = [c for c in cycles if c[0][part] == 0]; tc = [c for c in cycles if c[0][part] == 1]
        pl = label_loops(pc, kd_b, oth_b, band_lab, near); tl = label_loops(tc, kd_t, oth_t, band_lab, near) if kd_t is not None else [-1] * len(tc)
        groups = {}
        for c, l in zip(pc, pl):
            if l >= 0: groups.setdefault(l, ([], []))[0].append(c)
        for c, l in zip(tc, tl):
            if l >= 0: groups.setdefault(l, ([], []))[1].append(c)
        st["ports"] = sum(l >= 0 for l in pl); st["loops"] = sum(l >= 0 for l in tl); st["bands"] = int(len(np.unique(band_lab[band_lab >= 0])))
        longest = 0.0
        for l, (ps, ts) in groups.items():
            if len(ps) == 1 and len(ts) == 1:
                fs, lg = zipper(bm, ps[0], ts[0], cls); st["stitched"] += 1; longest = max(longest, lg)
            else:
                st["problems"].append(dict(band=int(l), ports=[len(x) for x in ps], loops=[len(x) for x in ts]))
                for x in ps + ts: st["capped"] += 1; cap_loop(bm, x, cls)
        st["longest_move"] = round(longest / edge, 2); st["strip_tris"] = sum(1 for f in bm.faces if f[cls] == 2)
    st["n_problems"] = len(st["problems"]); st["problems"] = st["problems"][:40]
    R["stitch"] = st
    for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
    for v in [v for v in bm.verts if not v.link_edges]: bm.verts.remove(v)
    bm.verts.index_update(); bm.faces.index_update(); bm.normal_update()
    R["t_stitch"] = round(time.perf_counter() - t, 2); R["t_hybrid"] = round(time.perf_counter() - t0, 2)
    sides = [len(f.verts) for f in bm.faces]; nf = max(1, len(sides))
    R["faces"] = len(sides); R["quads"] = sides.count(4); R["tris"] = sides.count(3)
    R["quad_share"] = round(sides.count(4) / nf, 4); R["tri_share"] = round(sides.count(3) / nf, 4)
    R["target_err"] = round((len(sides) - target) / target, 4)
    return bm, R


def hybrid_to_target(S, T, target, tol=0.05, max_extra=2, th=None, **opts):
    """hybrid() in a small loop: the seam and the thin parts add faces that the plan cannot know, so rerun with a scaled budget
    until the face count is within tol of the target (at most max_extra extra runs; one run is 1-5 s). Keeps the closest run."""
    t = float(target); best = None; runs = []                  # th: face thickness from an earlier plan() (it does not depend on the target)
    for i in range(1 + max_extra):
        bm, R = hybrid(S, T, int(round(t)), th=th, **opts)
        th = R["_masks"][2]; err = (R["faces"] - target) / target
        runs.append(dict(asked=int(round(t)), faces=R["faces"], err=round(err, 4), t=R["t_hybrid"]))
        if best is None or abs(err) < abs(best[2]):
            if best: best[0].free()
            best = (bm, R, err)
        else: bm.free()
        if abs(err) <= tol: break
        t = t * target / max(1, R["faces"])
    bm, R, err = best
    R["target"] = target; R["target_err"] = round(err, 4); R["target_runs"] = runs; R["target_hit"] = bool(abs(err) <= tol); R["t_hybrid_all_runs"] = round(sum(r["t"] for r in runs), 2)
    return bm, R


def limits_hit(R):
    """T2: loops that stopped at their round limit instead of settling. Such a mesh is a half-finished repair and is never
    handed out as Quads: verdict() turns every entry into a fallback reason."""
    out = []
    pr, se = R.get("prune"), R.get("seal")
    if pr and not pr.get("converged", False) and pr.get("rounds", 0) >= pr.get("round_limit", 6):
        out.append("quad clean-up did not settle in %d rounds" % pr["rounds"])
    if se and not se.get("converged", False) and se.get("rounds", 0) >= se.get("round_limit", 6):
        out.append("seam repair did not settle in %d rounds" % se["rounds"])
    return out


def verdict(R, chk, max_thin=0.5):
    """("hybrid", []) or ("game", [reasons in plain words])."""
    why = list(chk["reasons"]) + limits_hit(R)
    if R["thin_area_share"] > max_thin:
        why.insert(0, "%d %% of the surface is thinner than a quad edge (%.2f): the result would be %d %% triangles" % (round(100 * R["thin_area_share"]), R["plan"]["quad_edge"], round(100 * R["tri_share"])))
    return ("game" if why else "hybrid"), why


# ----------------------------------------------------------------------------- 4. result check
def source_parts(T, min_area):
    lab = face_components(T); roots, inv = np.unique(lab, return_inverse=True); ar = np.bincount(inv, weights=T.area)
    return int((ar >= min_area).sum()), int(len(roots))


def result_check(S, T, bm, R=None, edge=None, body=None, seam_r=1.0, made=None):
    """Would this result be handed to a user? Counts parts, open / non-manifold edges, coverage of the source and collapsed
    double layers, per region (body / thin). Returns dict with 'ok' and 'reasons'.
    made: mask of source faces that close_cuts added. A double layer of the result there does not count: the file has its
    inner layers at that spot, and the lid stands where the surface goes out of sight."""
    if edge is None: edge = R["plan"]["quad_edge"]
    if body is None: body = R["_masks"][0] if R is not None else np.ones(T.nf, bool)
    q = edge * edge; out = {}
    bm.verts.index_update(); bm.faces.index_update(); bm.normal_update()
    # parts
    isl = C.face_islands(bm); ar = [sum(f.calc_area() for f in c) for c in isl]
    src_big, src_all = source_parts(T, 4.0 * q)
    out["parts_source"] = src_big; out["parts_source_all"] = src_all; out["parts_result"] = sum(a >= 4.0 * q for a in ar); out["parts_result_all"] = len(isl)
    # edges
    cnt = np.fromiter((len(e.link_faces) for e in bm.edges), np.int32, len(bm.edges))
    out["boundary_edges"] = int((cnt == 1).sum()); out["nonmanifold_edges"] = int((cnt > 2).sum())
    out["boundary_edges_source"] = int((T.ecnt == 1).sum()); out["nonmanifold_edges_source"] = int((T.ecnt > 2).sum())
    out["holes"] = len(C.boundary_loops(bm))
    # "as closed as the source": an open or non-manifold edge only counts against the result when the source has none there
    kb, kn = EdgeSet(T, T.ecnt == 1), EdgeSet(T, T.ecnt > 2)
    new = lambda e, es: not es.near((e.verts[0].co + e.verts[1].co) / 2, 0.75 * edge)
    out["open_edges_new"] = sum(1 for e in bm.edges if len(e.link_faces) == 1 and new(e, kb))
    out["nonmanifold_edges_new"] = sum(1 for e in bm.edges if len(e.link_faces) > 2 and new(e, kn))
    cls = bm.faces.layers.int.get("cls")
    if cls is not None:
        sv = {v for f in bm.faces if f[cls] == 2 for v in f.verts}
        # open edges on or next to the seam
        out["boundary_edges_at_seam"] = sum(1 for e in bm.edges if len(e.link_faces) == 1 and (e.verts[0] in sv or e.verts[1] in sv))
        out["nonmanifold_edges_at_seam"] = sum(1 for e in bm.edges if len(e.link_faces) > 2 and (e.verts[0] in sv or e.verts[1] in sv))
    # coverage: source -> result, per region
    lb = BVHTree.FromBMesh(bm); fn = lb.find_nearest
    d1 = np.array([fn(p)[3] for p in S.vl])
    vthin = np.zeros(T.nv, bool); vthin[np.unique(T.f[~body])] = True
    # vertex area weights
    w = np.zeros(T.nv); np.add.at(w, T.f.ravel(), np.repeat(T.area / 3.0, 3))
    def reg(m):
        if not m.any(): return dict(share=0.0)
        d = d1[m]; ww = w[m]
        return dict(share=round(float(ww.sum() / w.sum()), 4), mean=round(float((d * ww).sum() / ww.sum()), 4), p99=round(float(np.percentile(d, 99)), 3), max=round(float(d.max()), 3),
                    uncovered_share=round(float(ww[d > 0.5 * edge].sum() / ww.sum()), 5))
    out["dev_body"] = reg(~vthin); out["dev_thin"] = reg(vthin); out["dev_all"] = reg(np.ones(T.nv, bool))
    out["uncovered_area_q"] = round(float(w[d1 > 0.5 * edge].sum() / q), 1)          # source area with no result within half an edge, in quad areas
    # result -> source (webs, stray faces) and collapsed double layers (front and back on top of each other)
    lp = [f.calc_center_median() for f in bm.faces]; fa = np.array([f.calc_area() for f in bm.faces])
    nn = [S.bvh.find_nearest(p) for p in lp]; d2 = np.array([x[3] for x in nn])
    out["l2s_p99"] = round(float(np.percentile(d2, 99)), 3); out["l2s_max"] = round(float(d2.max()), 3)
    out["stray_area_share"] = round(float(fa[d2 > 0.5 * edge].sum() / fa.sum()), 5)
    flip = np.array([x[1] is not None and f.normal.dot(x[1]) < -0.2 for f, x in zip(bm.faces, nn)])
    out["flipped_vs_source"] = int(flip.sum()); out["flipped_area_share"] = round(float(fa[flip].sum() / fa.sum()), 5)
    rc = lb.ray_cast; col = np.zeros(len(lp), bool); eps = 0.03 * edge
    for i, f in enumerate(bm.faces):
        n = f.normal; h = rc(lp[i] - n * 1e-4, -n, eps)
        if h[0] is not None and h[2] != f.index: col[i] = True
    # ... but only where the source is not that thin itself
    if col.any():
        for i in np.flatnonzero(col):
            x = nn[i]
            if x[1] is None: continue
            if made is not None and made[x[2]]: col[i] = False; continue
            h = S.bvh.ray_cast(x[0] - x[1] * 1e-4, -x[1], 2 * eps)
            if h[0] is not None: col[i] = False
    out["collapsed_faces"] = int(col.sum()); out["collapsed_area_share"] = round(float(fa[col].sum() / fa.sum()), 5)
    out["dev_max"] = round(float(max(d1.max(), d2.max())), 3)
    # verdict
    why = []
    if out["parts_result"] > out["parts_source"]: why.append("parts %d -> %d" % (out["parts_source"], out["parts_result"]))
    if out["open_edges_new"]: why.append("%d open edges where the source is closed" % out["open_edges_new"])
    if out["nonmanifold_edges_new"]: why.append("%d non-manifold edges where the source has none" % out["nonmanifold_edges_new"])
    if out["dev_all"]["uncovered_share"] > 0.005: why.append("source not covered: %.1f quad areas (%.2f %%)" % (out["uncovered_area_q"], 100 * out["dev_all"]["uncovered_share"]))
    if out["stray_area_share"] > 0.005: why.append("stray faces %.2f %% of the area" % (100 * out["stray_area_share"]))
    if out["collapsed_area_share"] > 0.005: why.append("collapsed double layer %.2f %% of the area" % (100 * out["collapsed_area_share"]))
    if out["dev_max"] > 3.0 * edge: why.append("max deviation %.2f = %.1f quad edges" % (out["dev_max"], out["dev_max"] / edge))
    out["torn"] = bool(out["parts_result"] > out["parts_source"] or out["dev_all"]["uncovered_share"] > 0.005)
    out["ok"] = not why; out["reasons"] = why
    return out


def orient_by_source(bm, S):
    """Per island majority vote against the source normals (never recalc_face_normals: it can turn a closed island inside out)."""
    flips = 0
    for comp in C.face_islands(bm):
        step = max(1, len(comp) // 300); vote = 0
        for f in comp[::step]:
            loc, nrm, idx, dist = S.bvh.find_nearest(f.calc_center_median())
            if nrm is not None: vote += 1 if f.normal.dot(nrm) > 0 else -1
        if vote < 0: bmesh.ops.reverse_faces(bm, faces=comp); flips += 1
    bm.normal_update()
    return flips
