"""Are all twelve image techniques really part of the film? python tests/check_techniques.py

Builds the scene and looks at what feeds the picture: a node counts only if it is connected through to the material's output."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import main
from animation import spray, weather
from animation.camera import shutter
from rendering import finishing
from scene.materials import ice_material
from utils.helpers import CONFIG

scene, _ = main.knight_scene('preview'); ice_material(); import bpy


def used(mat):
    """All nodes whose result reaches the output of a material."""
    todo = [n for n in mat.node_tree.nodes if n.type == 'OUTPUT_MATERIAL']; seen = set()
    while todo:
        n = todo.pop()
        if n.name in seen: continue
        seen.add(n.name); todo += [l.from_node for i in n.inputs for l in i.links]
    return [mat.node_tree.nodes[k] for k in seen]


def images(nodes): return {os.path.basename(n.image.filepath) for n in nodes if n.type == 'TEX_IMAGE' and n.image and n.image.has_data or n.type == 'TEX_IMAGE' and n.image and n.image.size[0]}
nodes = {m.name: used(m) for m in bpy.data.materials if m.node_tree}; kinds = lambda k: {m for m, ns in nodes.items() if any(n.type == k for n in ns)}
snow = nodes['NearSnow']; steel = next(ns for m, ns in nodes.items() if any('engraving_normal' in i for i in images(ns)))
bsdf = [n for n in snow if n.type == 'BSDF_PRINCIPLED']; skin = [n for n in bsdf if n.inputs['Subsurface Weight'].default_value > 0]
suns = {o.name: o.data for o in scene.objects if o.type == 'LIGHT'}; sky = [n for n in scene.world.node_tree.nodes if n.type == 'TEX_ENVIRONMENT']; hdr = np.empty(len(sky[0].image.pixels), np.float32); sky[0].image.pixels.foreach_get(hdr)
ice = [n for n in nodes['FrozenLake'] if n.type == 'BSDF_PRINCIPLED']; on = lambda s, *k: all(CONFIG[s][q]['enabled'] and CONFIG[s][q].get('amount', 1) for q in k)
src = open(os.path.join(os.path.dirname(__file__), '..', 'src', 'scene', 'atmosphere.py')).read()
uv = [o.name for o in scene.objects if o.type == 'MESH' and o.data.uv_layers]
found = [
    ('Procedural noise', len(kinds('TEX_NOISE')) >= 5, f"{len(kinds('TEX_NOISE'))} materials"),
    ('Normal maps', kinds('NORMAL_MAP') >= {'NearSnow'} and len(kinds('NORMAL_MAP')) > 1 and len(uv) > 1, f"snow and {len(kinds('NORMAL_MAP'))-1} armour materials, {len(uv)} mapped objects"),
    ('Roughness map', 'snow_roughness.png' in images(snow) and any(n.inputs['Roughness'].links for n in steel if n.type == 'BSDF_PRINCIPLED'), 'image map on snow, procedural on steel'),
    ('Ambient occlusion', len(kinds('AMBIENT_OCCLUSION')) > 1, ', '.join(sorted(kinds('AMBIENT_OCCLUSION')))),
    ('HDRI sky', sky and hdr.max() > 2, f'{sky[0].image.size[0]} x {sky[0].image.size[1]}, brightest {hdr.max():.0f}'),
    ('Soft shadows', suns['VeiledSun'].angle > .1 and suns['VeiledSun'].use_shadow, f"sun {np.degrees(suns['VeiledSun'].angle):.0f} degrees wide"),
    ('Planar reflection', ice and min(n.inputs['Roughness'].default_value for n in ice) < .06, 'flat ice of the frozen lake'),
    ('Subsurface scattering', skin and all(CONFIG['quality'][q]['subsurface_snow'] for q in CONFIG['quality']), f"snow, weight {skin[0].inputs['Subsurface Weight'].default_value:.2f}" if skin else ''),
    ('Particles', len(finishing.flakes(5.)) > 1000 and len(spray.PT) > 1000 and weather.flurry(6.5) > .5, f'{len(finishing.flakes(5.))} flakes, {finishing.NST} in the flurry, {len(spray.PT)} grains, {len(spray.CT)} clumps'),
    ('Volumetric light', 'shafts' in src and on('atmosphere', 'aerial_haze', 'ground_fog'), 'light marched through mist and cloud gaps'),
    ('Motion blur', scene.render.use_motion_blur and shutter(5) > shutter(12) > 0, f'shutter {shutter(5):.2f}, later {shutter(12):.2f}'),
    ('Colour grade', on('film_look', 'contrast') and CONFIG['film_look']['colour']['enabled'] and CONFIG['film_look']['exposure']['enabled'], 'film look'),
]
for k, (name, ok, what) in enumerate(found, 1): print(f'{k:3d}  {name:24s}{"yes" if ok else "MISSING":9s}{what}')
sys.exit(not all(ok for _, ok, _ in found))
