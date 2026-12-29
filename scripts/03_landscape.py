"""Builds and renders the far landscape in Cycles as a high-dynamic-range panorama seen from the knight's eyes.
usage: 03_landscape.py px_per_degree samples [tag]"""
import bpy, numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from noise import grid, fbm
from pine import conifer
from scipy.ndimage import map_coordinates, gaussian_filter
PPD = float(sys.argv[1]); SPP = int(sys.argv[2]); TAG = ([a for a in sys.argv[3:] if a[:2] != '--']+[''])[0]
Q = min(1, PPD/20)
t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
T = np.load(OUT+'/terrain.npz'); H = T['h']; SDF = T['sdf']; X0, X1, Y0, Y1 = T['ext']; D = (X1-X0)/(H.shape[1]-1)
def samp(A, x, y, o=1): return map_coordinates(A, [(y-Y0)/D, (x-X0)/D], order=o, mode='nearest', prefilter=False)

_g = np.gradient(gaussian_filter(H, 2.2)[::4, ::4], D*4); _s = np.hypot(*_g)[600//4:2300//4, 700//4:2300//4]
TH = float(np.percentile(_s[_s > .2], 64)); print('rock threshold', TH)
def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    def N(t, inp=None, **kw):
        n = nt.nodes.new('ShaderNode'+t)
        for k, v in kw.items(): setattr(n, k, v)
        for k, v in (inp or {}).items():
            s = n.inputs[k]
            if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, s)
            else: s.default_value = v
        return n
    return m, nt, N

def mesh(name, V, F, mats, fm=None, smooth=True):
    me = bpy.data.meshes.new(name); k = F.shape[1]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32))
    if fm is not None: me.polygons.foreach_set('material_index', fm.astype(np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(F), smooth))
    for m in mats: me.materials.append(m)
    me.update(calc_edges=True); return me

# ---------------------------------------------------------------- materials
def terrain_mat():
    m, nt, N = nodes('SnowRock'); P = N('NewGeometry').outputs['Position']; nz = N('SeparateXYZ', {0: N('NewGeometry').outputs['Normal']}).outputs[2]
    steep = N('Attribute', attribute_name='steep').outputs['Fac']; dist = N('Attribute', attribute_name='dist').outputs['Fac']
    def noise(scale, det, rough=.55, vec=P): return N('TexNoise', {'Vector': vec, 'Scale': scale, 'Detail': det, 'Roughness': rough}).outputs[0]
    def math(op, a, b=0., c=0.): return N('Math', {0: a, 1: b, 2: c}, operation=op).outputs[0]
    str_v = N('Mapping', {0: P, 3: (1, 1, .28)}).outputs[0]
    n1 = noise(.0065, 8, .62, str_v); n2 = noise(.035, 7, .65)
    k = math('ADD', steep, math('MULTIPLY', math('SUBTRACT', n1, .5), 1.7)); k = math('ADD', k, math('MULTIPLY', math('SUBTRACT', n2, .5), .9))
    rockf = N('MapRange', {0: k, 1: TH-.02, 2: TH+.22}, interpolation_type='SMOOTHSTEP').outputs[0]
    strata = noise(.02, 9, .7, N('Mapping', {0: P, 2: (.25, .12, 0), 3: (.35, .35, 2.2)}).outputs[0])
    rc = N('ValToRGB', {0: strata}).outputs[0]; e = rc.node.color_ramp.elements
    e[0].position = .32; e[0].color = (.018, .021, .027, 1); e[1].position = .72; e[1].color = (.125, .122, .125, 1)
    bump = N('Bump', {'Strength': .55, 'Distance': 9., 'Height': noise(.05, 8, .65)}).outputs[0]
    rock = N('BsdfPrincipled', {'Base Color': rc, 'Roughness': .82, 'Normal': bump})
    sb = N('Bump', {'Strength': .35, 'Distance': 2.5, 'Height': noise(.05, 6, .55, N('Mapping', {0: P, 3: (1, .45, 1)}).outputs[0])}).outputs[0]
    fb = N('Bump', {'Strength': .30, 'Distance': .12, 'Height': noise(1.1, 6, .55, N('Mapping', {0: P, 3: (1, .4, 1)}).outputs[0]), 'Normal': sb}).outputs[0]
    dust = N('MapRange', {0: math('ADD', noise(.11, 6, .7, N('Mapping', {0: P, 3: (.5, .5, 1.9)}).outputs[0]), math('MULTIPLY', math('SUBTRACT', n1, .5), .8)), 1: .47, 2: .60, 3: 0., 4: .8}).outputs[0]
    nt.links.new(N('MixRGB', {0: dust, 1: rc, 2: (.66, .70, .76, 1)}).outputs[0], rock.inputs['Base Color'])
    snow = N('BsdfPrincipled', {'Base Color': (.80, .845, .90, 1), 'Roughness': .62, 'Specular IOR Level': .25, 'Normal': fb})
    out = N('OutputMaterial', {0: N('MixShader', {0: rockf, 1: snow.outputs[0], 2: rock.outputs[0]}).outputs[0]}); return m

def ice_mat():
    m, nt, N = nodes('FrozenLake'); P = N('NewGeometry').outputs['Position']
    def noise(s, d, r=.55, v=P): return N('TexNoise', {'Vector': v, 'Scale': s, 'Detail': d, 'Roughness': r}).outputs[0]
    wind = N('Mapping', {0: P, 2: (0, 0, .5), 3: (1, .33, 1)}).outputs[0]
    cov = N('MapRange', {0: noise(.0046, 9, .62, wind), 1: .505, 2: .60}, interpolation_type='SMOOTHSTEP').outputs[0]
    warp = N('VectorMath', {0: P, 1: N('VectorMath', {0: N('TexNoise', {'Vector': P, 'Scale': .01, 'Detail': 4}).outputs[1], 1: (70, 70, 0)}, operation='MULTIPLY').outputs[0]}, operation='ADD').outputs[0]
    cr = N('TexVoronoi', {'Vector': warp, 'Scale': .0036}, feature='DISTANCE_TO_EDGE').outputs[0]
    cf = N('MapRange', {0: cr, 1: 0., 2: .010, 3: .42, 4: 0.}).outputs[0]
    f = N('Math', {0: cov, 1: cf}, operation='MAXIMUM').outputs[0]
    nr = N('Bump', {'Strength': .05, 'Distance': .3, 'Height': noise(.08, 4)}).outputs[0]
    ice = N('BsdfPrincipled', {'Base Color': (.030, .060, .080, 1), 'Roughness': .10, 'IOR': 1.40, 'Specular IOR Level': .9, 'Normal': nr})
    snow = N('BsdfPrincipled', {'Base Color': (.76, .81, .87, 1), 'Roughness': .6})
    N('OutputMaterial', {0: N('MixShader', {0: f, 1: ice.outputs[0], 2: snow.outputs[0]}).outputs[0]}); return m

def simple(name, col, rough, trans=0):
    m, nt, N = nodes(name)
    rnd = N('ObjectInfo').outputs['Random']; hsv = N('HueSaturation', {'Color': (*col, 1), 'Value': N('MapRange', {0: rnd, 3: .65, 4: 1.3}).outputs[0]}).outputs[0]
    N('OutputMaterial', {0: N('BsdfPrincipled', {'Base Color': hsv if name == 'Needles' else (*col, 1), 'Roughness': rough}).outputs[0]}); return m
MT, MI = terrain_mat(), ice_mat()
PM = [simple('Needles', (.014, .034, .026), .7), simple('BranchSnow', (.80, .845, .90), .6), simple('Bark', (.03, .024, .02), .9)]

# ---------------------------------------------------------------- terrain in a view-adaptive polar grid
na, nr = int(2700*Q), int(2100*Q)
az = np.radians(np.linspace(PLATE_YAW[0]-6, PLATE_YAW[1]+8, na)); rr = np.geomspace(2.5, 15500, nr)
AZ, RR = np.meshgrid(az, rr); gx, gy = np.sin(AZ)*RR, np.cos(AZ)*RR
Hs = gaussian_filter(H, 2.2); sy, sx = np.gradient(Hs, D); SL = np.hypot(sx, sy)
SL = SL-np.clip((gaussian_filter(H, 7)-Hs)/38, -.55, .65)      # gullies hold snow, ribs shed it
z = samp(H, gx, gy, 1); sd = samp(SDF, gx, gy)
from scipy.ndimage import spline_filter
near = RR < 1500; Hsp = spline_filter(H[:900, 1000:2000], order=3)
z[near] = map_coordinates(Hsp, [(gy[near]-Y0)/D, (gx[near]-X0)/D-1000], order=3, prefilter=False, mode='nearest')
g = lambda s, sd_, o: grid(gx/s, gy/s, sd_, o, 0)
# wind-carved drifts running across the slope
z += (grid((gx+.35*gy)/9, (gy-.35*gx)/3.2, 3.9, 4, 1)-.5)*.55*np.clip(RR/20, 0, 1)*np.clip(1.4-RR/500, 0, 1)
z += (g(16, 1.1, 5)*1.4+g(4., 2.1, 4)*.22)*np.clip(RR/25, 0, 1)*np.clip(1.6-RR/2500, 0, 1)
z[sd < 0] = -2
z -= (gx*gx+gy*gy)/(2*6.371e6)
V = np.stack([gx, gy, z], -1).reshape(-1, 3)
i = np.arange(na*nr).reshape(nr, na); F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)[:, ::-1]
me = mesh('Mountains', V, F, [MT])
a = me.attributes.new('steep', 'FLOAT', 'POINT'); a.data.foreach_set('value', samp(SL, gx, gy).astype(np.float32).ravel())
a = me.attributes.new('dist', 'FLOAT', 'POINT'); a.data.foreach_set('value', RR.astype(np.float32).ravel())
sc.collection.objects.link(bpy.data.objects.new('Mountains', me))
V = np.array([[-5000, 500, 0], [5000, 500, 0], [5000, 8000, 0], [-5000, 8000, 0]], float); sc.collection.objects.link(bpy.data.objects.new('FrozenLake', mesh('FrozenLake', V, np.array([[0, 1, 2, 3]]), [MI])))

# ---------------------------------------------------------------- pine forest
rng = np.random.default_rng(11)
def scatter(n, rmax, rmin, dens_scale):
    a = np.radians(rng.uniform(PLATE_YAW[0]-3, PLATE_YAW[1]+5, n)); r = np.sqrt(rng.uniform(rmin**2, rmax**2, n)); x, y = np.sin(a)*r, np.cos(a)*r
    h = samp(H, x, y); s = samp(SL, x, y); d = samp(SDF, x, y)
    nn = grid((x/340)[None], (y/340)[None], 5.1, 4, 0)[0]; n2 = grid((x/60)[None], (y/60)[None], 8.1, 3, 0)[0]
    line = 820+420*nn+rng.normal(0, 70, n)
    p = np.clip((line-h)/160, 0, 1)*np.clip((2.3-s)/.5, 0, 1)*np.clip((nn+.27+.5*n2)*6, 0, 1)*np.clip((d-12)/30, 0, 1)
    k = rng.random(n) < p*dens_scale; return x[k], y[k], h[k]
xs, ys, hs = scatter(int(2600000*max(Q, .4)), 8200, 420, 1.)
# framing trees on the knight's own slope: explicit (azimuth deg, distance m, height m)
fr = [(-21.5, 62, 21), (-18.6, 78, 17), (-24.5, 74, 25), (-16.4, 104, 19), (-28, 58, 18), (-13.8, 150, 20), (-19.6, 135, 24), (-11.6, 205, 21), (-23, 112, 23), (-15.2, 190, 22), (-32, 80, 24), (-37, 66, 21), (-43, 90, 25),
      (22.4, 88, 19), (19.4, 130, 20), (24.6, 105, 24), (17.4, 180, 19), (27.5, 80, 22), (21, 170, 23), (14.8, 240, 19), (32, 95, 24)]
for _ in range(260):
    s = rng.choice([-1, 1]); a = s*rng.uniform(9, 40); fr.append((a, rng.uniform(170, 460)*(1+4/abs(a)), rng.uniform(9, 24)))
fr = np.array(fr); fx, fy = np.sin(np.radians(fr[:, 0]))*fr[:, 1], np.cos(np.radians(fr[:, 0]))*fr[:, 1]; fh = samp(H, fx, fy)
hero = np.r_[np.ones(len(fx), bool), np.hypot(xs, ys) < 900]
size = np.r_[fr[:, 2], rng.uniform(9, 24, len(xs))*np.clip(1.15-hs/1600, .5, 1.1)]
tx = np.r_[fx, xs]; ty = np.r_[fy, ys]; tz = np.r_[fh, hs]-.3-(tx**2*0+np.r_[fx, xs]**2+np.r_[fy, ys]**2)/(2*6.371e6)
print('trees', len(tx), 'hero', hero.sum())
def forest(name, mask, protos):
    col = bpy.data.collections.new(name+'Src')
    for q, (v, f, m) in enumerate(protos):
        col.objects.link(bpy.data.objects.new(f'{name}{q}', mesh(f'{name}{q}', v, f, PM, m, False)))
    n = mask.sum(); me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co', np.stack([tx, ty, tz], 1)[mask].astype(np.float32).ravel())
    for k, v in (('sz', size[mask]), ('rz', rng.uniform(0, 6.28, n)), ('wd', rng.uniform(.8, 1.25, n))):
        me.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', v.astype(np.float32))
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    nt = bpy.data.node_groups.new(name, 'GeometryNodeTree'); nt.interface.new_socket('G', in_out='INPUT', socket_type='NodeSocketGeometry'); nt.interface.new_socket('G', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = nt.nodes.new; L = nt.links.new
    gi, go = N('NodeGroupInput'), N('NodeGroupOutput'); mp = N('GeometryNodeMeshToPoints'); ip = N('GeometryNodeInstanceOnPoints'); ci = N('GeometryNodeCollectionInfo')
    ci.inputs['Collection'].default_value = col; ci.inputs['Separate Children'].default_value = True; ip.inputs['Pick Instance'].default_value = True
    def attr(nm): q = N('GeometryNodeInputNamedAttribute'); q.data_type = 'FLOAT'; q.inputs[0].default_value = nm; return q.outputs[0]
    cx = N('ShaderNodeCombineXYZ'); L(attr('rz'), cx.inputs[2]); mu = N('ShaderNodeMath'); mu.operation = 'MULTIPLY'; L(attr('sz'), mu.inputs[0]); L(attr('wd'), mu.inputs[1])
    cs = N('ShaderNodeCombineXYZ'); L(mu.outputs[0], cs.inputs[0]); L(mu.outputs[0], cs.inputs[1]); L(attr('sz'), cs.inputs[2])
    L(gi.outputs[0], mp.inputs[0]); L(mp.outputs[0], ip.inputs['Points']); L(ci.outputs[0], ip.inputs['Instance']); L(cx.outputs[0], ip.inputs['Rotation']); L(cs.outputs[0], ip.inputs['Scale']); L(ip.outputs[0], go.inputs[0])
    o.modifiers.new('f', 'NODES').node_group = nt
forest('PineHero', hero, [conifer(s, 58, 10, 13, sl) for s, sl in ((1, .15), (2, .18), (3, .135), (4, .165))])
forest('PineFar', ~hero, [conifer(s, 20, 6, 4, sl, .62) for s, sl in ((11, .15), (12, .18), (13, .13), (14, .16))])

# ---------------------------------------------------------------- light
w = bpy.data.worlds.new('Sky'); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value[2] = -np.pi/2
et = nt.nodes.new('ShaderNodeTexEnvironment'); et.image = bpy.data.images.load(OUT+'/sky.exr'); et.image.colorspace_settings.name = 'Linear Rec.709'
cool = nt.nodes.new('ShaderNodeMixRGB'); cool.blend_type = 'MULTIPLY'; cool.inputs[2].default_value = (.84, .97, 1.13, 1); lp_ = nt.nodes.new('ShaderNodeLightPath'); iv = nt.nodes.new('ShaderNodeMath'); iv.operation = 'SUBTRACT'; iv.inputs[0].default_value = 1
bg = nt.nodes.new('ShaderNodeBackground'); wo = nt.nodes.new('ShaderNodeOutputWorld')
for a, b in ((tc.outputs['Generated'], mp.inputs[0]), (mp.outputs[0], et.inputs[0]), (et.outputs[0], cool.inputs[1]), (cool.outputs[0], bg.inputs[0]), (lp_.outputs['Is Camera Ray'], iv.inputs[1]), (iv.outputs[0], cool.inputs[0]), (bg.outputs[0], wo.inputs[0])): nt.links.new(a, b)
sl = bpy.data.lights.new('Sun', 'SUN'); sl.energy = 5.2; sl.color = (1, .54, .31); sl.angle = .02; so = bpy.data.objects.new('Sun', sl); sc.collection.objects.link(so)
from mathutils import Vector
so.rotation_euler = Vector(SUN).to_track_quat('Z', 'Y').to_euler()

# a ridge outside the view keeps the knight's own slope in cold shade; the summits keep the last sun
import math
bm = bpy.data.meshes.new('Shade'); a_ = np.linspace(0, 2*np.pi, 48, endpoint=False); up = np.array([0, 0, 1.]); u_ = np.cross(up, SUN); u_ /= np.linalg.norm(u_); v_ = np.cross(SUN, u_)
c_ = np.array([30, 330, 330.])+SUN*2600; bm.from_pydata([tuple(c_+u_*np.cos(q)*560+v_*np.sin(q)*230) for q in a_], [], [list(range(48))])
bo = bpy.data.objects.new('Shade', bm); sc.collection.objects.link(bo)
bo.visible_camera = bo.visible_glossy = bo.visible_diffuse = False
# ---------------------------------------------------------------- panorama camera
cd = bpy.data.cameras.new('Plate'); co = bpy.data.objects.new('Plate', cd); sc.collection.objects.link(co); sc.camera = co
co.location = (0, 0, EYE_Z); co.rotation_euler = (np.pi/2, 0, 0); cd.type = 'PANO'; cd.clip_start = .5; cd.clip_end = 1e5
c = cd if hasattr(cd, 'panorama_type') else cd.cycles
c.panorama_type = 'EQUIRECTANGULAR'; c.longitude_min, c.longitude_max = np.radians(PLATE_YAW); c.latitude_min, c.latitude_max = np.radians(PLATE_EL)
sc.render.engine = 'CYCLES'; cy = sc.cycles; cy.device = 'CPU'; cy.samples = SPP; cy.use_adaptive_sampling = True; cy.adaptive_threshold = .02
cy.max_bounces = 4; cy.diffuse_bounces = 3; cy.glossy_bounces = 2; cy.use_denoising = True; cy.denoiser = 'OPENIMAGEDENOISE'; cy.caustics_reflective = False
sc.render.resolution_x = int((PLATE_YAW[1]-PLATE_YAW[0])*PPD); sc.render.resolution_y = int((PLATE_EL[1]-PLATE_EL[0])*PPD); sc.render.resolution_percentage = 100
sc.render.use_persistent_data = False; sc.view_settings.view_transform = 'Raw'
sc.view_layers[0].use_pass_z = True; print('passes', [q for q in dir(sc.view_layers[0]) if 'pass_z' in q or 'depth' in q], sc.view_layers[0].use_pass_z)
s = sc.render.image_settings
try: s.media_type = 'MULTI_LAYER_IMAGE'
except Exception as e: print(e)
s.file_format = 'OPEN_EXR_MULTILAYER'; s.color_depth = '32'
sc.render.filepath = OUT+f'/land{TAG}.exr'
if '--save' in sys.argv: bpy.ops.wm.save_as_mainfile(filepath=ROOT+'/landscape.blend', compress=True)
print('built', time.time()-t0, flush=True)
if '--dist-only' not in sys.argv: bpy.ops.render.render(write_still=True); print('rendered', time.time()-t0, flush=True)
# distance pass (km) for the atmosphere stage
m, nt, N = nodes('Dist'); d = N('VectorMath', {0: N('NewGeometry').outputs['Position'], 1: (0, 0, EYE_Z)}, operation='DISTANCE').outputs['Value']
N('OutputMaterial', {0: N('Emission', {0: (1, 1, 1, 1), 1: N('Math', {0: d, 1: 1000.}, operation='DIVIDE').outputs[0]}).outputs[0]})
sc.view_layers[0].material_override = m; sc.render.film_transparent = True; cy.samples = 12; cy.use_denoising = False; cy.use_adaptive_sampling = False; cy.max_bounces = 0; so.hide_render = True
sc.render.filepath = OUT+f'/dist{TAG}.exr'; bpy.ops.render.render(write_still=True); print('dist', time.time()-t0)
