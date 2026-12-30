"""Shared helpers: configuration, paths, EXR files, natural drift, and small Blender builders."""
import json, os
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
import OpenEXR

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
with open(os.path.join(ROOT, 'project_config.json')) as _f:
    CONFIG = json.load(_f)
FPS = CONFIG['fps']
DURATION = CONFIG['duration_seconds']
FRAME_COUNT = round(FPS*DURATION)
FIRST_FRAME = round(FPS*CONFIG['start_seconds'])          # the film opens here; the movement before it only gives him momentum


def project_path(kind, *parts):
    """Path inside one of the config's `paths` folders ('cache', 'previews', 'final'); parent folders are created."""
    p = os.path.join(ROOT, CONFIG['paths'][kind], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def cache_path(name, quality):
    """Intermediate file, kept separate for each quality so preview and final never mix."""
    return project_path('cache', quality, name)


def write_exr(p, a, half=True):
    a = np.ascontiguousarray(a.astype(np.float16 if half else np.float32))
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB' if a.shape[2] == 3 else 'RGBA': a}).write(p)

def read_exr(p):
    """dict of channel name -> array (channels kept separate)"""
    out = {}
    with OpenEXR.File(p, separate_channels=True) as f:
        for q in f.parts:
            if 'Noisy' in (q.name() or ''): continue
            for k, c in q.channels.items(): out[k] = c.pixels.copy()
    return out


def read_rgb(path):
    """Read an EXR's colour as one (h, w, 3) array."""
    d = read_exr(path)
    return np.stack([d[c] for c in 'RGB'], -1) if 'R' in d else d['RGB']


@lru_cache(maxsize=None)
def _drift(seed, rate):
    k = np.arange(-3, DURATION+4, 1/rate); return CubicSpline(k, np.random.default_rng(seed).normal(0, .55, len(k)))


def wander(t, seed, rate):
    """Smooth band-limited drift in about [-1, 1]; `rate` is roughly the number of changes per second."""
    return _drift(seed, rate)(t)


# --- Blender builders. bpy is only imported by the stages that need it.
try:
    import bpy
except ImportError:
    bpy = None


UV_METRES = .145          # one repeat of the engraving on the armour (character/ornament.py)


def new_material(name):
    """Empty node material plus a compact node builder `N(type, inputs, **props)` with common helpers attached."""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    def N(t, inp=None, **kw):
        n = nt.nodes.new('ShaderNode'+t)
        for k, v in kw.items(): setattr(n, k, v)
        for k, v in (inp or {}).items():
            if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, n.inputs[k])
            else: n.inputs[k].default_value = v
        return n
    N.noise = lambda v, s, d=5, r=.55: N('TexNoise', {'Vector': v, 'Scale': s, 'Detail': d, 'Roughness': r}).outputs[0]
    N.math = lambda op, a, b=0.: N('Math', {0: a, 1: b}, operation=op).outputs[0]
    N.step = lambda v, a, b, lo=0., hi=1.: N('MapRange', {0: v, 1: a, 2: b, 3: lo, 4: hi}, interpolation_type='SMOOTHSTEP').outputs[0]
    N.mix = lambda f, a, b: N('MixRGB', {0: f, 1: a, 2: b}).outputs[0]
    N.map = lambda v, sc_, rot=(0, 0, 0): N('Mapping', {0: v, 2: rot, 3: sc_}).outputs[0]
    def image(path, vec):          # data, not colour: values are read as they are
        n = N('TexImage', {'Vector': vec}, interpolation='Cubic'); n.image = bpy.data.images.load(path, check_existing=True); n.image.colorspace_settings.name = 'Non-Color'; return n.outputs[0]
    N.image = image
    N.normal_map = lambda path, strength=1., scale=1.: N('NormalMap', {'Color': image(path, N.map(N('UVMap', uv_map='UVMap').outputs[0], (scale,)*3)), 'Strength': strength}, space='TANGENT', uv_map='UVMap').outputs[0]
    # how much of the open sky a point sees within `reach` metres: 1 free, 0 buried in a crevice
    N.occlusion = lambda reach, normal=None, samples=4: N('AmbientOcclusion', {'Distance': reach, **({'Normal': normal} if normal else {})}, samples=samples).outputs['AO']
    N.shmix = lambda f, a, b: N('MixShader', {0: f, 1: a, 2: b}).outputs[0]
    def out(s, cheap=None):
        # detail is evaluated for what the eye sees; bounced light gets the averaged surface (large speed-up, same look)
        if cheap: s = N.shmix(N('LightPath').outputs['Is Camera Ray'], N('BsdfPrincipled', {'Base Color': cheap[0]+(1,), 'Metallic': cheap[1], 'Roughness': cheap[2]}).outputs[0], s)
        N('OutputMaterial', {0: s})
    N.out = out
    N.tree = nt
    return m, N


def new_object(name, vf, mat, parent=None, smooth=True, attrs=None, uv=None):
    """Mesh object from (vertices, quads), with optional per-vertex float attributes and texture coordinates for the shaders."""
    v, f = vf[:2]; attrs = dict(attrs or {})
    if len(vf) > 2:
        attrs.update(zip(('trim', 'orn', 'ou', 'ov'), vf[2].T))
        if np.ptp(vf[2][:, 2]) > 0: uv = vf[2][:, 2:4]/UV_METRES
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', np.asarray(v, np.float32).ravel()); me.loops.add(f.size); me.loops.foreach_set('vertex_index', np.asarray(f, np.int32).ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, 4, dtype=np.int32)); me.polygons.foreach_set('use_smooth', np.full(len(f), smooth)); me.materials.append(mat)
    for k, a in (attrs or {}).items(): me.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', np.asarray(a, np.float32).ravel())
    if uv is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, np.float32)[np.asarray(f).ravel()].ravel())
    me.update(calc_edges=True); me.validate(); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.parent = parent; return o

def new_empty(name, parent=None): o = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(o); o.parent = parent; return o
