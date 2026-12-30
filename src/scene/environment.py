"""The far landscape: mountains, frozen lake and forest, rendered once as a high-dynamic-range panorama from the knight's eyes.

It is real geometry, but it is kilometres away and his head moves by centimetres, so one panorama serves every frame."""
import bpy, os
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from rendering import render_setup
from scene.layout import EYE_Z, PLATE_EL, PLATE_YAW
from scene.lighting import light_landscape
from scene.materials import forest_material, ice_material, terrain_material
from scene.pines import conifer, conifer_close
from utils.helpers import CONFIG, cache_path, new_material, read_exr, write_exr
from utils.noise import grid


def mesh(name, V, F, mats, fm=None, smooth=True):
    me = bpy.data.meshes.new(name); k = F.shape[1]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32))
    if fm is not None: me.polygons.foreach_set('material_index', fm.astype(np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(F), smooth))
    for m in mats: me.materials.append(m)
    me.update(calc_edges=True); return me


def build_landscape(scene, quality):
    """Create terrain, lake and forest. Detail follows the panorama resolution."""
    sc = scene; Q = min(1, CONFIG['quality'][quality]['panorama_pixels_per_degree']/20)
    T = np.load(cache_path('terrain.npz', quality)); H = T['h']; SDF = T['sdf']; X0, X1, Y0, Y1 = T['ext']; D = (X1-X0)/(H.shape[1]-1)
    def samp(A, x, y, o=1): return map_coordinates(A, [(y-Y0)/D, (x-X0)/D], order=o, mode='nearest', prefilter=False)
    _g = np.gradient(gaussian_filter(H, 2.2)[::4, ::4], D*4); _s = np.hypot(*_g)[600//4:2300//4, 700//4:2300//4]
    TH = float(np.percentile(_s[_s > .2], 64)); print('rock threshold', TH)
    MT, MI = terrain_material(TH), ice_material()
    PM = [forest_material('Needles', (.014, .034, .026), .7), forest_material('BranchSnow', (.80, .845, .90), .6), forest_material('Bark', (.03, .024, .02), .9)]

    # terrain in a view-adaptive polar grid
    wide = (PLATE_YAW[1]-PLATE_YAW[0])/104       # keep the same detail per degree for any panorama width
    na, nr = int(2700*Q*wide), int(2100*Q)
    az = np.radians(np.linspace(PLATE_YAW[0]-6, PLATE_YAW[1]+8, na)); rr = np.geomspace(2.5, 15500, nr)
    AZ, RR = np.meshgrid(az, rr); gx, gy = np.sin(AZ)*RR, np.cos(AZ)*RR
    Hs = gaussian_filter(H, 2.2); sy, sx = np.gradient(Hs, D); SL = np.hypot(sx, sy)
    SL = SL-np.clip((gaussian_filter(H, 7)-Hs)/38, -.55, .65)      # gullies hold snow, ribs shed it
    z = samp(H, gx, gy, 1); sd = samp(SDF, gx, gy)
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
    mo = bpy.data.objects.new('Mountains', me); mo['grid'] = (nr, na); sc.collection.objects.link(mo)
    V = np.array([[-5000, 500, 0], [5000, 500, 0], [5000, 8000, 0], [-5000, 8000, 0]], float); sc.collection.objects.link(bpy.data.objects.new('FrozenLake', mesh('FrozenLake', V, np.array([[0, 1, 2, 3]]), [MI])))

    # pine forest
    rng = np.random.default_rng(11)
    def scatter(n, rmax, rmin, dens_scale):
        a = np.radians(rng.uniform(PLATE_YAW[0]-3, PLATE_YAW[1]+5, n)); r = np.sqrt(rng.uniform(rmin**2, rmax**2, n)); x, y = np.sin(a)*r, np.cos(a)*r
        h = samp(H, x, y); s = samp(SL, x, y); d = samp(SDF, x, y)
        nn = grid((x/340)[None], (y/340)[None], 5.1, 4, 0)[0]; n2 = grid((x/60)[None], (y/60)[None], 8.1, 3, 0)[0]
        line = 820+420*nn+rng.normal(0, 70, n)
        p = np.clip((line-h)/160, 0, 1)*np.clip((2.3-s)/.5, 0, 1)*np.clip((nn+.27+.5*n2)*6, 0, 1)*np.clip((d-12)/30, 0, 1)
        k = rng.random(n) < p*dens_scale; return x[k], y[k], h[k]
    xs, ys, hs = scatter(int(2600000*max(Q, .4)*wide), 8200, 420, 1.)
    # framing trees on the knight's own slope: explicit (azimuth deg, distance m, height m)
    fr = [(-21.5, 62, 21), (-18.6, 78, 17), (-24.5, 74, 25), (-16.4, 104, 19), (-28, 58, 18), (-13.8, 150, 20), (-19.6, 135, 24), (-11.6, 205, 21), (-23, 112, 23), (-15.2, 190, 22), (-32, 80, 24), (-37, 66, 21), (-43, 90, 25),
          (22.4, 88, 19), (19.4, 130, 20), (24.6, 105, 24), (17.4, 180, 19), (27.5, 80, 22), (21, 170, 23), (14.8, 240, 19), (32, 95, 24)]
    for _ in range(260):
        s = rng.choice([-1, 1]); a = s*rng.uniform(9, 40); fr.append((a, rng.uniform(170, 460)*(1+4/abs(a)), rng.uniform(9, 24)))
    for _ in range(170):       # further out to both sides
        s = rng.choice([-1, 1]); fr.append((s*rng.uniform(40, 100), rng.uniform(75, 420), rng.uniform(12, 25)))
    # tall pines close by on both sides: lying on his back, he sees them tower into the sky
    fr += [(-40.5, 27, 23), (-46.5, 23, 21), (-35.5, 37, 25), (-52, 29, 24), (41.5, 31, 24), (47.5, 25, 21), (36.8, 44, 24), (53, 33, 25)]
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
    forest('PineHero', hero, [conifer_close(s, sl) for s, sl in ((21, .150), (22, .135), (23, .165), (24, .142))])
    forest('PineFar', ~hero, [conifer(s, 20, 6, 4, sl, .62) for s, sl in ((11, .15), (12, .18), (13, .13), (14, .16))])


def panorama_camera(scene):
    sc = scene
    cd = bpy.data.cameras.new('Plate'); co = bpy.data.objects.new('Plate', cd); sc.collection.objects.link(co); sc.camera = co
    co.location = (0, 0, EYE_Z); co.rotation_euler = (np.pi/2, 0, 0); cd.type = 'PANO'; cd.clip_start = .5; cd.clip_end = 1e5
    c = cd if hasattr(cd, 'panorama_type') else cd.cycles
    c.panorama_type = 'EQUIRECTANGULAR'; c.longitude_min, c.longitude_max = np.radians(PLATE_YAW); c.latitude_min, c.latitude_max = np.radians(PLATE_EL)


def render_panorama(quality, distances=False):
    """Render the landscape's colour, or its distance in km for the atmosphere stage. One per process: together they need too much memory."""
    bpy.ops.wm.read_factory_settings(use_empty=True); scene = bpy.context.scene
    build_landscape(scene, quality); sun = light_landscape(scene, quality); panorama_camera(scene)
    render_setup.configure_panorama(scene, CONFIG['quality'][quality]); scene.render.film_transparent = True      # the sky is composited later, so clouds can drift
    if not distances:
        render_setup.render_to(scene, cache_path('landscape.exr', quality)); return
    ground = ground_distance(scene.objects['Mountains'], scene.render.resolution_x, scene.render.resolution_y)
    for n in ('Mountains', 'FrozenLake'): o = scene.objects[n]; me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)          # the whole scene does not fit into 16 GB at final quality
    m, N = new_material('Distance'); d = N('VectorMath', {0: N('NewGeometry').outputs['Position'], 1: (0, 0, EYE_Z)}, operation='DISTANCE').outputs['Value']
    N('OutputMaterial', {0: N('Emission', {0: (1, 1, 1, 1), 1: N('Math', {0: d, 1: 1000.}, operation='DIVIDE').outputs[0]}).outputs[0]})
    cy = scene.cycles; scene.view_layers[0].material_override = m; cy.samples = 12; cy.use_denoising = False; cy.use_adaptive_sampling = False; cy.max_bounces = 0; sun.hide_render = True
    part = cache_path('distance_trees.exr', quality)
    if not os.path.exists(part): render_setup.render_to(scene, part)
    d = read_exr(part); k = [q for q in d if q.endswith('Combined.R')][0][:-1]; join_nearest((d[k+'R'], d[k+'A']), ground, cache_path('distance.exr', quality)); os.remove(part)


def ground_distance(mountains, W, H, sub=(3, 4)):
    """Coverage-weighted distance in km and coverage of terrain and lake for every pixel of the panorama. The terrain is a polar grid around his
    eyes, so every direction needs only its own column of heights: the first point that rises above the line of sight is what he sees."""
    nr, na = mountains['grid']; co = np.empty(nr*na*3, np.float32); mountains.data.vertices.foreach_get('co', co); co = co.reshape(nr, na, 3); x, y, z = co[..., 0], co[..., 1], co[..., 2]
    z = np.where((np.abs(x) <= 5000) & (y >= 500) & (y <= 8000), np.maximum(z, 0), z)          # the ice
    az = np.arctan2(x[0], y[0]).astype(np.float64); az = np.linspace(az[0], az[-1], na) if np.all(np.diff(az) > 0) else np.unwrap(az)
    (a0, a1), (e0, e1) = np.radians(PLATE_YAW), np.radians(PLATE_EL); km, cover = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    _sight(z.astype(np.float32), np.hypot(x[:, 0], y[:, 0]).astype(np.float64), az, a0, a1, e0, e1, EYE_Z, *sub, km, cover); return km, cover


@njit(parallel=True)
def _sight(z, r, az, a0, a1, e0, e1, eye, sx, sy, km, cover):
    H, W = km.shape; nr, na = z.shape; share = 1/(sx*sy)
    for c in prange(W):
        s = np.empty(nr); top = np.empty(nr)
        for i in range(sx):
            f = (a0+(c+(i+.5)/sx)/W*(a1-a0)-az[0])/(az[-1]-az[0])*(na-1); j = min(max(int(f), 0), na-2); f -= j; m = -1e9
            for k in range(nr): s[k] = (z[k, j]*(1-f)+z[k, j+1]*f-eye)/r[k]; m = max(m, s[k]); top[k] = m
            for p in range(H*sy):
                e = np.tan(e1-(p+.5)/(H*sy)*(e1-e0)); k = np.searchsorted(top, e)
                if k == 0 or k == nr: continue
                g = (e-s[k-1])/(s[k]-s[k-1]); q = r[k-1]+(r[k]-r[k-1])*g; km[p//sy, c] += q*np.sqrt(1+e*e)/1000*share; cover[p//sy, c] += share


def join_nearest(a, b, path):
    """Lay two coverage-weighted distance images over each other, the nearer one in front."""
    (ar, aa), (br, ba) = a, b; far = lambda c, w: np.where(w > .001, c/np.maximum(w, .001), 1e6); front = far(ar, aa) <= far(br, ba)
    colour = np.where(front, ar+br*(1-aa), br+ar*(1-ba)); alpha = np.where(front, aa+ba*(1-aa), ba+aa*(1-ba)); write_exr(path, np.stack([colour]*3+[alpha], -1).astype(np.float32), half=False)
