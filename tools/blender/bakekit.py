"""
bakekit — carve a detailed version of a prop, bake its detail onto a light one (runs inside Blender; MIT).

A Part keeps two versions of the same thing: `lo` (few triangles, what is drawn) and `hi` (bevels, rivets, planks,
dents, wear). bake() unwraps the light one, gives it a rectangle of the atlas and bakes the normals and the colour (with
its rust, its worn edges and its own shadows) of the detailed one on it. A part made with half=True is only its +x half:
the script that places it mirrors it, so both sides share the same pixels.
"""
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meshkit import Mesh, merge, box, cyl, lathe, tube  # noqa: E402


class Part:
    def __init__(self, name, rect, half=False, ray=0.03):
        self.name, self.rect, self.half, self.ray = name, rect, half, ray
        self.L, self.H = [], []

    def lo(self, m):
        self.L.append(m); return self

    def hi(self, m, bevel=0.0, dent=0.0, smooth=False):
        self.H.append((m, bevel, dent, smooth)); return self

    def both(self, m, bevel=0.012, dent=0.0, smooth=False):
        self.lo(m.copy()); return self.hi(m, bevel, dent, smooth)

    def box(self, w, h, d, c, at=(0, 0, 0), rot=(0, 0, 0), bevel=0.012, dent=0.0, lo=True):
        m = box(w, h, d, c).R(*rot).T(*at)
        return self.both(m, bevel, dent) if lo else self.hi(m, bevel, dent)

    def cyl(self, r1, r2, h, c, at=(0, 0, 0), rot=(0, 0, 0), seg=8, caps=True, bevel=0.008, dent=0.0, lo=True):
        if lo:
            k = 1 / math.cos(math.pi / seg) ** 0.5                       # the few sides go halfway in and out of the true circle
            self.lo(cyl(r1 * k, r2 * k, h, c, seg=seg, caps=caps).R(*rot).T(*at))
        return self.hi(cyl(r1, r2, h, c, seg=40, caps=caps).R(*rot).T(*at), bevel, dent, True)

    def lathe(self, prof, c, at=(0, 0, 0), rot=(0, 0, 0), seg=12, axis="y", fine=None, lo=True):
        if lo:
            self.lo(lathe(prof, c, seg=seg, axis=axis).R(*rot).T(*at))
        return self.hi(lathe(fine or prof, c, seg=48, axis=axis).R(*rot).T(*at), 0, 0, True)

    def tube(self, pts, r, c, seg=5, lo=True):
        if lo:
            self.lo(tube(pts, r, c, seg=seg))
        P = np.asarray(pts, float)
        return self.hi(tube(P, r, c, seg=16), 0, 0, True)

    def rivets(self, pts, n, r=0.012, c=(0.4, 0.4, 0.4)):
        """Domes at pts, facing n."""
        n = np.asarray(n, float); n = n / np.linalg.norm(n)
        t = np.cross(n, [0, 1, 0]) if abs(n[1]) < 0.9 else np.cross(n, [1, 0, 0]); t /= np.linalg.norm(t); b = np.cross(n, t)
        P = []
        for p in pts:
            a = np.linspace(0, 2 * math.pi, 7)[:-1]
            ring = [np.asarray(p, float) + r * (np.cos(x) * t + np.sin(x) * b) for x in a]; mid = [np.asarray(p, float) + n * r * 0.5 + r * 0.6 * (np.cos(x) * t + np.sin(x) * b) for x in a]
            v = ring + mid + [np.asarray(p, float) + n * r * 0.75]
            f = [(i, (i + 1) % 6, 6 + (i + 1) % 6) for i in range(6)] + [(i, 6 + (i + 1) % 6, 6 + i) for i in range(6)] + [(6 + i, 6 + (i + 1) % 6, 12) for i in range(6)]
            P.append(Mesh(v, f, c))
        return self.hi(merge(P), 0, 0, True)


def _cut(m):
    """Only the +x half, without the faces on the middle plane."""
    v = m.v.copy(); f = m.f
    neg = v[:, 0] < -1e-6
    if neg.any():                                                        # clip through the triangles
        from wreckkit import tear
        m = tear(m, -v[:, 0] - 1e-5, thick=0, crumbs=0); v = m.v; f = m.f
    on = np.abs(v[:, 0]) < 2e-4
    return Mesh(v, f[~on[f].all(1)], m.c)


def _obj(m, name, weld=True, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(m.v.tolist(), [], m.f.tolist())
    a = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.hstack([np.clip(m.c, 0, 1) ** 2.2, np.ones((len(m.c), 1))]).astype(np.float32).ravel())
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    if weld:
        w = o.modifiers.new("w", "WELD"); w.merge_threshold = 1e-4
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return o


def _material(rust, seed):
    """Paint from the point colours; rust on the worn edges and in patches; grime in the corners (all baked as light)."""
    mt = bpy.data.materials.new("bake"); mt.use_nodes = True
    n, l = mt.node_tree.nodes, mt.node_tree.links; n.clear()
    N = lambda t, **k: (lambda x: ([setattr(x, a, b) for a, b in k.items()], x)[1])(n.new(t))
    col = N("ShaderNodeVertexColor", layer_name="Col"); geo = N("ShaderNodeNewGeometry"); tc = N("ShaderNodeTexCoord")
    n1 = N("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 3.1; n1.inputs["Detail"].default_value = 9
    n2 = N("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 26; n2.inputs["Detail"].default_value = 6
    mp = N("ShaderNodeMapping"); mp.inputs["Location"].default_value = (seed * 3.7, seed * 1.3, seed)
    l.new(tc.outputs["Object"], mp.inputs[0]); l.new(mp.outputs[0], n1.inputs["Vector"]); l.new(mp.outputs[0], n2.inputs["Vector"])
    def math_(op, a, b=None, c=None):
        x = N("ShaderNodeMath", operation=op)
        for i, q in enumerate((a, b, c)):
            if q is None: continue
            if isinstance(q, (int, float)): x.inputs[i].default_value = q
            else: l.new(q, x.inputs[i])
        return x.outputs[0]
    bev = N("ShaderNodeBevel"); bev.samples = 4; bev.inputs["Radius"].default_value = 0.02
    dot = N("ShaderNodeVectorMath", operation="DOT_PRODUCT"); l.new(bev.outputs[0], dot.inputs[0]); l.new(geo.outputs["Normal"], dot.inputs[1])
    edge = math_("MULTIPLY", math_("SUBTRACT", 1.0, dot.outputs["Value"]), 5.0)
    r = math_("ADD", math_("MULTIPLY", math_("SUBTRACT", n1.outputs["Fac"], 0.62 - 0.24 * rust), 5.0), math_("MULTIPLY", edge, 0.7 * min(1.0, max(0.0, rust * 2))))   # (new paint: no worn edges)
    r = math_("ADD", r, math_("MULTIPLY", math_("SUBTRACT", n2.outputs["Fac"], 0.5), 1.6))
    cl = N("ShaderNodeClamp"); l.new(r, cl.inputs[0])
    rc = N("ShaderNodeMix", data_type="RGBA"); rc.inputs[6].default_value = (0.055, 0.020, 0.010, 1); rc.inputs[7].default_value = (0.26, 0.105, 0.040, 1); l.new(n2.outputs["Fac"], rc.inputs[0])
    mix = N("ShaderNodeMix", data_type="RGBA"); l.new(cl.outputs[0], mix.inputs[0]); l.new(col.outputs[0], mix.inputs[6]); l.new(rc.outputs[2], mix.inputs[7])
    ao = N("ShaderNodeAmbientOcclusion"); ao.samples = 12; ao.inputs["Distance"].default_value = 0.35
    k = math_("ADD", 0.22, math_("MULTIPLY", math_("POWER", ao.outputs["AO"], 1.4), 0.78))
    mu = N("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY"); mu.inputs[0].default_value = 1; l.new(mix.outputs[2], mu.inputs[6]); l.new(k, mu.inputs[7])
    em = N("ShaderNodeEmission"); l.new(mu.outputs[2], em.inputs[0]); out = N("ShaderNodeOutputMaterial"); l.new(em.outputs[0], out.inputs[0])
    return mt


def bake(parts, size, out, rust=0.5, samples=12):
    """Bake every part in its rectangle (x, y, w, h in 0..1, from the bottom left). Writes out_n.png, out_c.png, out.npz."""
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.samples = samples; sc.cycles.use_denoising = False
    pr = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            pr.compute_device_type = t; pr.get_devices()
            if any(d.type == t for d in pr.devices):
                for d in pr.devices: d.use = d.type == t
                sc.cycles.device = "GPU"; break
        except TypeError:
            pass
    dent = bpy.data.textures.new("d", "CLOUDS"); dent.noise_scale = 0.45; dent.noise_depth = 2
    An = np.zeros((size, size, 3), np.float32); An[:] = (0.5, 0.5, 1); Ac = np.zeros((size, size, 3), np.float32); Ac[:] = 0.15
    data = {}
    for k, p in enumerate(parts):
        T0 = time.time(); say = lambda *a: print('PART', p.name, round(time.time() - T0, 1), *a, flush=True)
        for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
        mt = _material(getattr(p, "rust", None) if getattr(p, "rust", None) is not None else rust, k + 1)      # (p.rust: cloth, glass, card do not rust)
        cut = _cut if p.half else (lambda m: m)
        lm = cut(merge(p.L)); lo = _obj(lm, "lo")
        bpy.ops.object.select_all(action="DESELECT"); lo.select_set(True); bpy.context.view_layer.objects.active = lo
        bpy.ops.object.modifier_apply(modifier="w")
        lo.data.shade_smooth(); bpy.ops.object.shade_auto_smooth(angle=math.radians(38)) if False else None
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        x, y, w, h = p.rect
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.006, area_weight=0.0, correct_aspect=False, scale_to_bounds=False)
        bpy.ops.uv.pack_islands(rotate=True, margin=0.003, margin_method="ADD")
        bpy.ops.object.mode_set(mode="OBJECT")
        say('uv')
        hs = []
        for m, bv, dn, sm in p.H:                                         # (the detailed one, whole: its middle has no edge)
            o = _obj(m, "h", smooth=sm)
            if bv:
                b = o.modifiers.new("b", "BEVEL"); b.width = bv; b.segments = 2; b.limit_method = "ANGLE"; b.harden_normals = False
            if dn:
                s = o.modifiers.new("s", "SUBSURF"); s.subdivision_type = "SIMPLE"; s.levels = s.render_levels = 3
                d = o.modifiers.new("d", "DISPLACE"); d.texture = dent; d.strength = dn; d.mid_level = 0.55; d.texture_coords = "GLOBAL"
                o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
            o.data.materials.append(mt); hs.append(o)
        # one object: baking pays for each one selected
        bpy.ops.object.select_all(action="DESELECT")
        for o in hs: o.select_set(True)
        bpy.context.view_layer.objects.active = hs[0]
        bpy.ops.object.convert(target="MESH"); bpy.ops.object.join(); hs = [bpy.context.view_layer.objects.active]
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT")
        say('hi', len(hs[0].data.polygons)); lo.select_set(True); bpy.context.view_layer.objects.active = lo
        # hard edges by angle: the light mesh is split there (as it will be drawn)
        me = lo.data; me.set_sharp_from_angle(angle=math.radians(38))
        W, H = max(16, round(w * size)), max(16, round(h * size))
        im = bpy.data.images.new("b", W, H, alpha=False, float_buffer=True); im.colorspace_settings.name = "Non-Color"
        bm = bpy.data.materials.new("lo"); bm.use_nodes = True; t = bm.node_tree.nodes.new("ShaderNodeTexImage"); t.image = im; bm.node_tree.nodes.active = t; lo.data.materials.append(bm)
        for o in hs: o.select_set(True)
        lo.select_set(True); bpy.context.view_layer.objects.active = lo
        kw = dict(use_selected_to_active=True, cage_extrusion=p.ray, max_ray_distance=p.ray * 3, margin=6, use_clear=True)
        X, Y = round(x * size), round(y * size)
        for kind, A in (("NORMAL", An), ("EMIT", Ac)):
            bpy.ops.object.bake(type=kind, **kw); say(kind)
            a = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(H, W, 4)[..., :3]
            A[Y:Y + H, X:X + W] = a if kind == "NORMAL" else np.clip(a, 0, 1) ** (1 / 2.2)
        # what is drawn: a corner per point and face, joined where the position, the uv and the normal agree
        nl = len(me.loops); vi = np.empty(nl, np.int64); me.loops.foreach_get("vertex_index", vi)
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        uv = np.empty(nl * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        cn = np.empty(nl * 3); me.corner_normals.foreach_get("vector", cn); cn = cn.reshape(-1, 3)
        me.calc_loop_triangles(); lt = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("loops", lt)
        key = np.hstack([vi[:, None], np.round(uv * 8192), np.round(cn * 50)]).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        f = inv.ravel()[lt].reshape(-1, 3)
        U = uv[first] * [w, h] + [x, y]; U[:, 1] = 1 - U[:, 1]              # glTF: the first row is the top one
        data[p.name + "_v"], data[p.name + "_f"], data[p.name + "_uv"], data[p.name + "_n"] = co[vi[first]], f, U, cn[first]
        print(f"PART {p.name}: {len(f)} triangles, {len(first)} points, {W}x{H}", flush=True)
    np.savez_compressed(str(out) + ".npz", half=np.array([p.name for p in parts if p.half]), **data)
    for A, s in ((An, "_n"), (Ac, "_c")):
        im = bpy.data.images.new("o" + s, size, size, alpha=False); im.colorspace_settings.name = "Non-Color"
        im.pixels.foreach_set(np.dstack([np.clip(A, 0, 1), np.ones((size, size), np.float32)]).astype(np.float32).ravel())
        im.filepath_raw = str(out) + s + ".png"; im.file_format = "PNG"; im.save()
