"""The knight's body, arrows and gauntlet, the snow he lies in, and the single first-person take.
usage: 05_knight.py --size 1080x1920 --spp 64 --frames 0-503[:step] [--plate TAG] [--out DIR] [--save]"""
import bpy, numpy as np, sys, os, time, argparse
from mathutils import Matrix, Quaternion, Vector
sys.path.insert(0, os.path.dirname(__file__))
from common import *; import motion as M, knight_geo as G, exr
from noise import grid
import cv2
ap = argparse.ArgumentParser(); ap.add_argument('--size', default='360x640'); ap.add_argument('--spp', type=int, default=32); ap.add_argument('--frames', default='0'); ap.add_argument('--plate', default=''); ap.add_argument('--out', default='frames'); ap.add_argument('--save', action='store_true'); ap.add_argument('--still', action='store_true', help='one wide frame at 18 s that the final hold is cut from'); ap.add_argument('--crop', help='x0,x1,y0,y1 fractions, y up'); ap.add_argument('--fast', action='store_true'); ap.add_argument('--noblur', action='store_true'); ap.add_argument('--thr', type=float, default=.04); ap.add_argument('--threads', type=int, default=0)
A = ap.parse_args(); t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; W, H = map(int, A.size.split('x'))
sc.render.fps = M.FPS; sc.frame_start = 0; sc.frame_end = M.NF-1

# ------------------------------------------------------------ shading helpers
def nodes(name):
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
    N.shmix = lambda f, a, b: N('MixShader', {0: f, 1: a, 2: b}).outputs[0]
    def out(s, cheap=None):
        # detail is evaluated for what the eye sees; bounced light gets the averaged surface (large speed-up, same look)
        if cheap: s = N.shmix(N('LightPath').outputs['Is Camera Ray'], N('BsdfPrincipled', {'Base Color': cheap[0]+(1,), 'Metallic': cheap[1], 'Roughness': cheap[2]}).outputs[0], s)
        N('OutputMaterial', {0: s})
    N.out = out
    return m, N
SNOW = (.80, .845, .90, 1)
def frost(N, base, P, lo=.80, amt=1.):
    """settled snow and rime on whatever faces the sky"""
    nz = N('SeparateXYZ', {0: N('NewGeometry').outputs['Normal']}).outputs[2]
    k = N.math('ADD', N.math('MULTIPLY', nz, .55), N.math('ADD', N.math('MULTIPLY', N.noise(P, 34, 6, .65), .55), N.math('MULTIPLY', N.noise(P, 9, 3), .38)))
    f = N.math('MULTIPLY', N.step(k, lo, lo+.09), amt)
    bmp = N('Bump', {'Strength': .8, 'Distance': .002, 'Height': N.noise(P, 420, 3)}).outputs[0]
    return N.shmix(f, base, N('BsdfPrincipled', {'Base Color': SNOW, 'Roughness': .7, 'Normal': bmp}).outputs[0])
def steel(name, wounds=False, lo=.93, dark=1., amt=1.):
    m, N = nodes(name); P = N('TexCoord').outputs['Object']
    big = N.noise(P, 14, 6, .6); mid = N.noise(P, 70, 6, .65); fine = N.noise(P, 600, 3)
    scr = 0.
    hs = []
    for i, (rot, s) in enumerate((((.3, .2, .5), 1.), ((1.1, .4, 2.1), 1.2), ((.2, 1.3, 1.2), .8))):
        q = N.noise(N.map(N.map(P, (1, 1, 1), rot), (900*s, 14, 260*s)), 1., 2, .5); hs.append(N.step(q, .665, .73))
    scr = N.math('MAXIMUM', N.math('MAXIMUM', hs[0], hs[1]), hs[2]); scr = N.math('MULTIPLY', scr, N.step(N.noise(P, 21, 3), .42, .6))
    cav = N('NewGeometry').outputs['Pointiness']
    grime = N.math('MAXIMUM', N.step(N.math('ADD', big, N.math('MULTIPLY', mid, .55)), .80, 1.02), N.step(cav, .497, .47))
    col = N.mix(grime, (.285*dark, .30*dark, .325*dark, 1), (.060, .055, .052, 1)); col = N.mix(scr, col, (.68, .70, .73, 1))
    rust = N.step(N.math('ADD', N.math('MULTIPLY', grime, .4), N.noise(P, 46, 7, .7)), .86, 1.02); col = N.mix(N.math('MULTIPLY', rust, .75), col, (.115, .048, .022, 1))
    ro = N.math('ADD', N.math('ADD', .24, N.math('MULTIPLY', mid, .22)), N.math('MULTIPLY', grime, .26)); met = N.math('SUBTRACT', 1., N.math('MULTIPLY', rust, .8))
    ht = N.math('ADD', N.math('ADD', N.math('MULTIPLY', mid, .5), N.math('MULTIPLY', scr, -.35)), N.math('MULTIPLY', fine, .10)); bmp = N('Bump', {'Strength': .30, 'Distance': .0012, 'Height': ht}).outputs[0]
    b = N('BsdfPrincipled', {'Base Color': col, 'Metallic': met, 'Roughness': ro, 'Normal': bmp}); sh = frost(N, b.outputs[0], P, lo, amt)
    if wounds:
        w = N('Attribute', attribute_name='wound').outputs['Fac']; bl = N('Attribute', attribute_name='blood').outputs['Fac']; bf = N.step(N.math('ADD', bl, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, 160, 4), .5), .5)), .30, .62)
        blood = N('BsdfPrincipled', {'Base Color': N.mix(N.step(mid, .4, .6), (.105, .0045, .0035, 1), (.034, .0018, .0016, 1)), 'Roughness': .34, 'Specular IOR Level': .22, 'Normal': bmp})
        raw = N('BsdfPrincipled', {'Base Color': (.62, .64, .67, 1), 'Metallic': 1., 'Roughness': .33, 'Normal': bmp}); hole = N('BsdfDiffuse', {0: (.004, .002, .002, 1)})
        sh = N.shmix(N.math('MULTIPLY', N.step(w, .0125, .0095), .8), sh, raw.outputs[0]); sh = N.shmix(N.math('MULTIPLY', bf, .93), sh, blood.outputs[0]); sh = N.shmix(N.step(w, .0066, .0054), sh, hole.outputs[0])
    N.out(sh, ((.27, .28, .30), .9, .38)); return m
def cloth_mat(name, col, lo=.86, sc_=900):
    m, N = nodes(name); P = N('TexCoord').outputs['Object']; a = N('TexWave', {'Vector': P, 'Scale': sc_*.3, 'Distortion': 1.5, 'Detail': 2.}, bands_direction='X').outputs[1]; b = N('TexWave', {'Vector': P, 'Scale': sc_*.3, 'Distortion': 1.5, 'Detail': 2.}, bands_direction='Z').outputs[1]
    h = N.math('ADD', N.math('ADD', N.math('MULTIPLY', a, .2), N.math('MULTIPLY', b, .2)), N.noise(P, 60, 6, .7)); bmp = N('Bump', {'Strength': .7, 'Distance': .003, 'Height': h}).outputs[0]
    c = N.mix(N.noise(P, 25, 5), tuple(.55*x for x in col)+(1,), tuple(1.5*x for x in col)+(1,)); N.out(frost(N, N('BsdfPrincipled', {'Base Color': c, 'Roughness': .92, 'Sheen Weight': .25, 'Normal': bmp}).outputs[0], P, lo), (col, 0., .9)); return m
def leather_mat():
    m, N = nodes('GloveLeather'); P = N('TexCoord').outputs['Object']; v = N('TexVoronoi', {'Vector': P, 'Scale': 620.}, feature='DISTANCE_TO_EDGE').outputs[0]
    bmp = N('Bump', {'Strength': .5, 'Distance': .0008, 'Height': N.math('ADD', N.step(v, 0, .12), N.noise(P, 90, 5))}).outputs[0]
    N.out(N('BsdfPrincipled', {'Base Color': N.mix(N.noise(P, 40, 5), (.020, .012, .008, 1), (.060, .036, .022, 1)), 'Roughness': .58, 'Normal': bmp}).outputs[0]); return m
def wood_mat():
    m, N = nodes('AshShaft'); P = N('TexCoord').outputs['Object']; g = N.noise(N.map(P, (1500, 1500, 13)), 1., 4, .55); d = N.noise(P, 30, 4)
    c = N.mix(N.step(g, .25, .78), (.215, .128, .064, 1), (.40, .262, .145, 1)); c = N.mix(N.math('MULTIPLY', N.step(d, .5, .68), .6), c, (.075, .046, .028, 1))
    z = N('SeparateXYZ', {0: P}).outputs[2]; c = N.mix(N.step(N.math('ADD', z, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, 130, 3), .5), .05)), .040, .012), c, (.045, .004, .003, 1))
    N.out(N('BsdfPrincipled', {'Base Color': c, 'Roughness': .52, 'Normal': N('Bump', {'Strength': .18, 'Distance': .0003, 'Height': g}).outputs[0]}).outputs[0]); return m
def feather_mat(name, a, b):
    m, N = nodes(name); P = N('TexCoord').outputs['Object']; X = N('SeparateXYZ', {0: P}); r = N('VectorMath', {0: N('CombineXYZ', {0: X.outputs[0], 1: X.outputs[1]}).outputs[0]}, operation='LENGTH').outputs['Value']; z = X.outputs[2]
    t = N.math('SUBTRACT', z, N.math('MULTIPLY', r, 1.15)); barb = N('TexNoise', {'W': N.math('MULTIPLY', t, 1500.), 'Scale': 1., 'Detail': 3.}, noise_dimensions='1D').outputs[0]
    band = N('TexNoise', {'W': N.math('MULTIPLY', t, 95.), 'Scale': 1., 'Detail': 2.}, noise_dimensions='1D').outputs[0]
    c = N.mix(N.step(band, .47, .58), a+(1,), b+(1,)); c = N.mix(N.math('MULTIPLY', N.step(barb, .4, .7), .45), c, tuple(.35*x for x in b)+(1,)); bmp = N('Bump', {'Strength': .8, 'Distance': .0006, 'Height': barb}).outputs[0]
    s = N('BsdfPrincipled', {'Base Color': c, 'Roughness': .68, 'Sheen Weight': .2, 'Normal': bmp}).outputs[0]; s = N.shmix(.28, s, N('BsdfTranslucent', {0: c}).outputs[0])
    gap = N.math('MULTIPLY', N.step(barb, .70, .76), N.step(r, .009, .019)); N.out(N.shmix(gap, s, N('BsdfTransparent').outputs[0])); return m
def snow_mat():
    m, N = nodes('NearSnow'); P = N('NewGeometry').outputs['Position']; d = N('Attribute', attribute_name='rad').outputs['Fac']; bl = N('Attribute', attribute_name='blood').outputs['Fac']
    h = N.math('ADD', N.math('MULTIPLY', N.noise(P, 26, 8, .62), .9), N.math('MULTIPLY', N.noise(P, 240, 4, .6), .22)); bmp = N('Bump', {'Strength': .75, 'Distance': .012, 'Height': h}).outputs[0]
    cr = N('TexVoronoi', {'Vector': P, 'Scale': 900.}, feature='F1'); sp = N.math('MULTIPLY', N.step(N('SeparateXYZ', {0: cr.outputs['Color']}).outputs[0], .93, .97), N.step(d, 3., .8))
    c = N.mix(N.math('MULTIPLY', N.noise(P, 5, 5), .30), SNOW, (.66, .73, .82, 1)); c = N.mix(N.step(N.math('ADD', bl, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, 190, 4), .5), .7)), .35, .75), c, (.16, .008, .008, 1))
    s = N('BsdfPrincipled', {'Base Color': c, 'Roughness': N.mix(sp, (.62, .62, .62, 1), (.12, .12, .12, 1)), 'Subsurface Weight': 0. if A.fast else .35, 'Subsurface Radius': (.012, .018, .026), 'Subsurface Scale': 1., 'Specular IOR Level': .35, 'Normal': bmp}).outputs[0]
    f = N.step(N.math('ADD', d, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, .5, 5), .5), 9.)), 11., 20.); N.out(N.shmix(f, s, N('BsdfTransparent').outputs[0]), ((.76, .81, .87), 0., .7)); return m

def obj(name, vf, mat, parent=None, smooth=True, attrs=None):
    v, f = vf; me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', np.asarray(v, np.float32).ravel()); me.loops.add(f.size); me.loops.foreach_set('vertex_index', np.asarray(f, np.int32).ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, 4, dtype=np.int32)); me.polygons.foreach_set('use_smooth', np.full(len(f), smooth)); me.materials.append(mat)
    for k, a in (attrs or {}).items(): me.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', np.asarray(a, np.float32).ravel())
    me.update(calc_edges=True); me.validate(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o.parent = parent; return o
def empty(name, parent=None): o = bpy.data.objects.new(name, None); sc.collection.objects.link(o); o.parent = parent; return o

# ------------------------------------------------------------ body
body = empty('Body'); by = np.radians(-M.BODY_YAW); body.rotation_euler[2] = by; torso = empty('Torso', body)
ST, STL, CL, LE = steel('PlateSteel', True, 1.06), steel('PlateSteelLimbs', False, 1.0), cloth_mat('DarkWool', (.016, .018, .024)), leather_mat(); STG = steel('GauntletSteel', False, 1.12); ML = steel('MailSteel', False, .95, .7)
v, f, bl, wd = G.breastplate(); obj('Breastplate', (v, f), ST, torso, attrs=dict(blood=bl, wound=wd))
obj('Rivets', G.plackart_rivets(), STL, torso); s = np.linspace(-1, 1, 120)*np.radians(104); x, n = G.chest(np.full(120, .002), s); lift = .035*np.abs(np.sin(s))**2*.96; obj('NeckRoll', G.tube(G.body(.002-lift, x, n+.001), .0046, 12), STL, torso)
obj('Gambeson', G.torso_soft(), CL, torso); obj('MailCollar', G.collar(), ML, torso)
sh = G.shoulders(); obj('Pauldrons', sh['steel'], STL, torso); obj('Sleeves', sh['cloth'], CL, torso)
lb = G.lower_body(); obj('LegHarness', lb['steel'], STL, body); obj('Hose', lb['cloth'], CL, body); obj('TassetEdge', lb['edge'], STL, body); obj('Straps', lb['straps'], LE, body)
def skirt(u, v):
    a = (u-.5)*np.radians(190); w = .045+.12*v; return G.body(np.array(.50+.105*v), np.array((.185+.02*v)*np.sin(a)), np.array((.098+.012*v)*np.abs(np.cos(a))**.8-.085-.06*v+.007*np.sin(a*11)*v))
obj('MailSkirt', G.mail(skirt, 84, 17, .0050, .0008), ML, body)
WO, FE = wood_mat(), [feather_mat('GooseGrey', (.42, .40, .38), (.13, .12, .12)), feather_mat('GooseWhite', (.62, .60, .56), (.30, .28, .26)), feather_mat('GooseRusset', (.34, .10, .065), (.12, .035, .028))]
TW, NTW = nodes('Sinew'); NTW.out(NTW('BsdfPrincipled', {'Base Color': (.09, .035, .022, 1), 'Roughness': .6}).outputs[0]); arrows = []
for i, ((ws, wx), dr, vis) in enumerate(G.WOUNDS):
    p, nn = G.chest_at(ws, wx); d = Vector(dr).normalized(); a = empty(f'Arrow{i+1}', torso); a.location = Vector(p)-Vector(nn)*.002; a.rotation_mode = 'QUATERNION'; a.rotation_quaternion = d.to_track_quat('Z', 'Y')@Quaternion((0, 0, 1), i*1.3+.4); arrows.append((a, a.rotation_quaternion.copy()))
    g = G.arrow(vis); obj(f'Shaft{i+1}', g['shaft'], WO, a); obj(f'Fletching{i+1}', g['vane'], FE[i], a); obj(f'Whipping{i+1}', g['wrap'], TW, a)

# ------------------------------------------------------------ gauntlet
hand = empty('Hand', body); hand.rotation_mode = 'QUATERNION'; l, st = G.hand_base(); obj('GlovePalm', l, LE, hand); obj('GauntletPlates', st, STG, hand); joints = []
for q, (fx, fy, ls, r) in enumerate(G.FING):
    par = hand; js = []
    for i, (le, pl) in enumerate(G.finger(ls, r)):
        e = empty(f'F{q}{i}', par); e.location = (fx, fy, .001) if i == 0 else (0, ls[i-1], 0); obj(f'FL{q}{i}', le, LE, e); obj(f'FP{q}{i}', pl, STG, e); js.append(e); par = e
    joints.append(js)
th = empty('ThumbBase', hand); th.location = (-.044, .048, -.009); th.rotation_mode = 'QUATERNION'; ty = Vector((-.50, .84, -.18)).normalized(); tz = Vector((-.62, -.2, .75)); tz = (tz-ty*tz.dot(ty)).normalized(); th.rotation_quaternion = Matrix((ty.cross(tz), ty, tz)).transposed().to_quaternion()
par = th; tj = []
for i, (le, pl) in enumerate(G.finger((.036, .030, .006)[:2]+(.004,), .0112)[:2]): e = empty(f'T{i}', par); e.location = (0, 0 if i == 0 else .036, 0); obj(f'TL{i}', le, LE, e); obj(f'TP{i}', pl, STG, e); tj.append(e); par = e

# ------------------------------------------------------------ snow he lies in
Rb = np.array([[np.cos(by), -np.sin(by), 0], [np.sin(by), np.cos(by), 0], [0, 0, 1]])
def ground(x, y):
    R = np.hypot(x, y); g = lambda s_, z_, o, k=0: grid(np.atleast_2d(x/s_).astype(float), np.atleast_2d(y/s_).astype(float), z_, o, k).reshape(np.shape(x))
    z = -.8-.33*y-.10*x+.20*np.exp(-(R/2.6)**2)+g(2.3, 1.7, 4)*.16*np.clip(R/2.5, 0, 1)+(g(1.0, 4.2, 4, 1)-.5)*.05*np.clip(R/2, .2, 1)+g(.30, 2.2, 5)*.030
    return z
segs = [(G.HIP(s)*[1, .9, 1], G.KNEE[s]) for s in (-1, 1)]+[(G.KNEE[s], G.ANK[s]) for s in (-1, 1)]+[(np.array([0, .2, -.6]), np.array([0, .5, -.7])), (np.array([.40, .36, -.72]), np.array([.46, .56, -.75]))]
r = np.r_[.0005, .02, np.geomspace(.04, 24, 760)]; a = np.linspace(0, 2*np.pi, 1100, endpoint=False); AA, RR = np.meshgrid(a, r); gx, gy = -.35+RR*np.cos(AA), .55+RR*np.sin(AA); gz = ground(gx, gy); dm = np.full(gx.shape, 9.)
for p0, p1 in segs:
    p0, p1 = (Rb@p0)[:2], (Rb@p1)[:2]; e = p1-p0; t = np.clip(((gx-p0[0])*e[0]+(gy-p0[1])*e[1])/(e@e), 0, 1); dm = np.minimum(dm, np.hypot(gx-p0[0]-t*e[0], gy-p0[1]-t*e[1]))
rough = grid(gx/.07, gy/.07, 8.8, 5, 0); gz += -.085*np.exp(-(dm/.13)**2)+.045*np.exp(-((dm-.235+.10*rough)/.055)**2)*(1+1.3*rough)+rough*.028*np.exp(-(dm/.35)**2)
rng = np.random.default_rng(9); bs = np.zeros(gx.shape)     # drops of blood beside him
for k in range(46):
    c = Rb@np.array([rng.normal(.40, .10), rng.normal(.40, .13), 0]); rad = rng.choice([.0025, .004, .0065, .009], p=[.4, .3, .2, .1]); bs = np.maximum(bs, np.clip(1.6-np.hypot(gx-c[0], gy-c[1])/rad, 0, 1))
bs[:] = 0; dr = []      # each drop is its own small soaked pit
for k in range(60):
    c = Rb@np.array([rng.normal(.40, .10), rng.normal(.42, .13), 0]); rad = rng.choice([.0022, .0035, .0055, .008], p=[.42, .32, .18, .08]); i = np.unravel_index(np.argmin(np.hypot(gx-c[0], gy-c[1])), gx.shape); ph = rng.random()*6
    a_ = np.linspace(0, 2*np.pi, 22, endpoint=False); q_ = np.linspace(0, 1, 5)[::-1]; rr_ = 1+.16*np.sin(2*a_+ph)+.12*np.sin(5*a_+2*ph)
    for m_, (ox, oy) in enumerate([(0, 0)]+[tuple(rng.normal(0, 2.2, 2)) for _ in range(2)]):
        r_ = rad*(1 if m_ == 0 else .28); xx_ = c[0]+ox*rad+np.outer(q_, np.cos(a_)*rr_)*r_; yy_ = c[1]+oy*rad+np.outer(q_, np.sin(a_)*rr_)*r_
        from scipy.interpolate import griddata
        w_ = (slice(max(0, i[0]-6), i[0]+7), slice(max(0, i[1]-6), i[1]+7)); zz_ = griddata((gx[w_].ravel(), gy[w_].ravel()), gz[w_].ravel(), (xx_, yy_), 'linear', fill_value=float(gz[i])); dr.append(G.gridmesh(np.stack([xx_, yy_, zz_+.0011+.0010*(1-q_[:, None]**2)], -1), True))
SB, NSB = nodes('BloodInSnow'); NSB.out(NSB('BsdfPrincipled', {'Base Color': (.115, .005, .005, 1), 'Roughness': .6, 'Specular IOR Level': .2}).outputs[0]); obj('BloodDrops', G.join(dr), SB)
SN = snow_mat(); V, F = G.gridmesh(np.stack([gx, gy, gz], -1), True); obj('SnowBed', (V, F[:, ::-1]), SN, attrs=dict(rad=RR, blood=bs))
crumbs = []
for k in range(520):       # broken crust thrown up around the body
    sg = segs[rng.integers(len(segs))]; p = Rb@(sg[0]+(sg[1]-sg[0])*rng.random()); an = rng.uniform(0, 6.28); d = rng.uniform(.16, .50)*rng.uniform(.8, 1.4); q = np.array([p[0]+np.cos(an)*d, p[1]+np.sin(an)*d]); rs = rng.uniform(.002, .0125)*rng.random()**.6
    e_ = np.linspace(.05, 3.09, 8); b_ = np.linspace(0, 2*np.pi, 10, endpoint=False); sq = rng.uniform(.6, 1.2, 3); z = ground(q[:1], q[1:])[0]+.012+.3*rs; pz = rng.random()*50
    crumbs.append(G.gridmesh(np.array([[np.array([q[0], q[1], z])+rs*sq*np.array([np.sin(i)*np.cos(j), np.sin(i)*np.sin(j), np.cos(i)])*(1+.35*np.sin(3*j+pz)*np.sin(2*i+pz)) for j in b_] for i in e_]), True))
V, F = G.join(crumbs); obj('SnowCrumbs', (V, F), SN, attrs=dict(rad=np.zeros(len(V)), blood=np.zeros(len(V))))

# ------------------------------------------------------------ performance, baked to every frame
def frame_from(y, z): y = y/np.linalg.norm(y); z = z-y*(z@y); z /= np.linalg.norm(z); return Matrix(np.stack([np.cross(y, z), y, z], 1).tolist()).to_quaternion()
def on_chest(s, x, yd, h=.030, back=.052): p, n = G.chest_at(s, x); y = np.array(yd, float); y -= n*(y@n); y /= np.linalg.norm(y); return p+n*h-y*back, frame_from(y, n)
def restp(x, y, h): w = Rb@np.array([x, y, 0]); return np.array([x, y, ground(w[:1], w[1:2])[0]+h])
C1 = on_chest(.200, .066, (-1, .20, -.10)); C2 = on_chest(.190, .056, (-1, .14, -.02)); C3 = on_chest(.225, .098, (-1, .38, -.25)); C4 = on_chest(.255, .140, (-.9, .55, -.45), .034)
KP = [(-1, C1, 0), (1.2, C2, .3), (2.6, C1, 0), (4.2, C2, .5), (5.4, C1, .1), (6.2, C3, .1), (6.9, C4, .35), (7.45, (np.array([.315, .375, -.50]), frame_from(np.array([-.35, .85, -.45]), np.array([.55, .35, .75]))), .8),
      (7.95, (restp(.395, .42, .055), frame_from(np.array([.10, .95, -.28]), np.array([.35, .22, .9]))), 1.), (8.25, (restp(.405, .43, .045), frame_from(np.array([.12, .95, -.30]), np.array([.40, .25, .88]))), .9), (23, (restp(.407, .432, .043), frame_from(np.array([.12, .95, -.31]), np.array([.42, .25, .87]))), 1.)]
from scipy.interpolate import PchipInterpolator
tk = np.array([k[0] for k in KP]); lp = PchipInterpolator(tk, np.array([k[1][0] for k in KP])); gp = PchipInterpolator(tk, np.array([k[2] for k in KP]))
cd = bpy.data.cameras.new('Eyes'); cam = bpy.data.objects.new('Eyes', cd); sc.collection.objects.link(cam); sc.camera = cam; cam.rotation_mode = 'QUATERNION'; cd.clip_start = .01; cd.clip_end = 1000; cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 36; cd.lens = 18/np.tan(np.radians(M.VFOV/2)); cd.dof.use_dof = True; cd.dof.aperture_fstop = 9.
focus = PchipInterpolator([-1, 0, 6, 8.3, 10, 11.5, 13, 23], np.log([.5, .5, .5, .75, 1.6, 6, 40, 200])); prev = None
for fr in range(-1, M.NF+1):
    t = fr/M.FPS; b = float(M.breath(t)); R_, o = M.cam_matrix(t); q = Matrix(R_.tolist()).to_quaternion(); q = q if prev is None or q.dot(prev) > 0 else -q; prev = q
    cam.location = o; cam.rotation_quaternion = q; cam.keyframe_insert('location', frame=fr); cam.keyframe_insert('rotation_quaternion', frame=fr); cd.dof.focus_distance = float(np.exp(focus(t))); cd.dof.keyframe_insert('focus_distance', frame=fr)
    heave = Vector(G.NN)*.0085*b-Vector(G.DN)*.004*b; torso.location = heave; torso.rotation_euler = (.012*b, .002*M.wander(t, 21, 1.), 0); torso.keyframe_insert('location', frame=fr); torso.keyframe_insert('rotation_euler', frame=fr)
    for i, (a, q0) in enumerate(arrows):
        k = .010; a.rotation_quaternion = Quaternion((1, 0, 0), k*b*(1+.3*i)+.0035*M.wander(t, 30+i, 5.)*(t < 9))@Quaternion((0, 0, 1), .003*M.wander(t, 40+i, 4.))@q0; a.keyframe_insert('rotation_quaternion', frame=fr)
    i = int(np.clip(np.searchsorted(tk, t, 'right')-1, 0, len(tk)-2)); u = (t-tk[i])/(tk[i+1]-tk[i]); u = u*u*(3-2*u); qa, qb = KP[i][1][1], KP[i+1][1][1]; hq = qa.slerp(qb, u)
    on = np.interp(t, [0, 6.3, 7.1], [1, 1, 0]); tr = np.interp(t, [0, 5, 6.5, 8, 9, 23], [.8, 1.1, 1.8, .7, .25, .0])
    jit = Vector([M.wander(t, 50+k, 9.)*.0009+M.wander(t, 60+k, 2.)*.0022 for k in range(3)])*tr; hand.location = Vector(lp(t))+heave*on+jit
    hand.rotation_quaternion = hq@Quaternion((1, 0, 0), .020*tr*M.wander(t, 71, 9.))@Quaternion((0, 1, 0), .026*tr*M.wander(t, 72, 8.))@Quaternion((0, 0, 1), .022*tr*M.wander(t, 73, 3.)); hand.keyframe_insert('location', frame=fr); hand.keyframe_insert('rotation_quaternion', frame=fr)
    c = float(gp(t))
    for k, js in enumerate(joints):
        w = M.wander(t, 80+k, 7.)*tr; g1 = 9+16*c+3*k+2.2*w; g2 = 24+22*c+4*k+3.*w; g3 = 16+14*c+2*k
        for e, an, sp in zip(js, (g1, g2, g3), ((1.5-k)*4.5*(1-.5*c), 0, 0)): e.rotation_euler = (-np.radians(an), 0, np.radians(sp)); e.keyframe_insert('rotation_euler', frame=fr)
    for e, an in zip(tj, (8+10*c, 20+14*c)): e.rotation_euler = (-np.radians(an+1.5*M.wander(t, 90, 6.)*tr), 0, 0); e.keyframe_insert('rotation_euler', frame=fr)

# ------------------------------------------------------------ the world: ray-marched sky + rendered landscape as one HDR environment
pl = exr.read(OUT+f'/plate{A.plate}.exr'); pl = np.stack([pl[c] for c in 'RGB'], -1) if 'R' in pl else pl['RGB']
sk = exr.read(OUT+'/sky.exr'); sk = np.stack([sk[c] for c in 'RGB'], -1) if 'R' in sk else sk['RGB']
EW = int(round(pl.shape[1]/(PLATE_YAW[1]-PLATE_YAW[0])*360/2)*2); EH = EW//2; env = cv2.resize(sk.astype(np.float32), (EW, EH), interpolation=cv2.INTER_LINEAR)
x0, x1 = [int(round((q+180)/360*EW)) for q in PLATE_YAW]; y0, y1 = int(round((90-PLATE_EL[1])/180*EH)), int(round((90-PLATE_EL[0])/180*EH)); p = cv2.resize(pl.astype(np.float32), (x1-x0, y1-y0), interpolation=cv2.INTER_AREA if pl.shape[1] > x1-x0 else cv2.INTER_CUBIC)
fw = 40; m = np.zeros(p.shape[:2], np.float32); m[1:-1, 1:-1] = 1; m = np.minimum(1, cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)/fw)[..., None]; env[y0:y1, x0:x1] = p*m+env[y0:y1, x0:x1]*(1-m); env = np.clip(env, 0, 60)
os.makedirs(OUT+'/env', exist_ok=True); ep = OUT+f'/env/env{A.plate}_{os.getpid()}.exr'; exr.write(ep, env); img = bpy.data.images.load(ep); img.colorspace_settings.name = 'Linear Rec.709'
w = bpy.data.worlds.new('Winter'); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear(); tc, mp, et, bg, wo = [nt.nodes.new('ShaderNode'+k) for k in ('TexCoord', 'Mapping', 'TexEnvironment', 'Background', 'OutputWorld')]; mp.inputs['Rotation'].default_value[2] = -np.pi/2; cool = nt.nodes.new('ShaderNodeMixRGB'); et.image = img; et.interpolation = 'Cubic'
for a, b in ((tc.outputs['Generated'], mp.inputs[0]), (mp.outputs[0], et.inputs[0]), (et.outputs[0], cool.inputs[1]), (bg.outputs[0], wo.inputs[0])): nt.links.new(a, b)
# the open shade he lies in is lit by blue sky: cool the light, never the visible picture
cool.blend_type = 'MULTIPLY'; cool.inputs[2].default_value = (.84, .97, 1.13, 1); lp_ = nt.nodes.new('ShaderNodeLightPath'); iv = nt.nodes.new('ShaderNodeMath'); iv.operation = 'SUBTRACT'; iv.inputs[0].default_value = 1; nt.links.new(lp_.outputs['Is Camera Ray'], iv.inputs[1]); nt.links.new(iv.outputs[0], cool.inputs[0]); nt.links.new(cool.outputs[0], bg.inputs[0])
w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024

sc.render.engine = 'CYCLES'; cy = sc.cycles; cy.device = 'CPU'; cy.samples = A.spp; cy.use_adaptive_sampling = True; cy.adaptive_threshold = A.thr; cy.adaptive_min_samples = 8; cy.max_bounces = 5; cy.diffuse_bounces = 2; cy.glossy_bounces = 3; cy.transparent_max_bounces = 8; cy.sample_clamp_indirect = 4; cy.use_denoising = True; cy.denoiser = 'OPENIMAGEDENOISE'; cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; cy.caustics_reflective = cy.caustics_refractive = False
sc.render.use_persistent_data = True; sc.render.use_motion_blur = not (A.fast or A.noblur); sc.render.motion_blur_shutter = .5
if A.still: A.frames = '432'; cd.lens = 18/np.tan(np.radians(46)); cd.dof.use_dof = False
if A.crop: sc.render.use_border = sc.render.use_crop_to_border = True; sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = map(float, A.crop.split(','))
if A.threads: sc.render.threads_mode = 'FIXED'; sc.render.threads = A.threads
sc.render.resolution_x = W; sc.render.resolution_y = H; sc.view_layers[0].use_pass_z = True; s = sc.render.image_settings; s.media_type = 'MULTI_LAYER_IMAGE'; s.file_format = 'OPEN_EXR_MULTILAYER'; s.color_depth = '16'
if A.save: img.pack(); bpy.ops.wm.save_as_mainfile(filepath=OUT+'/three_arrows.blend', compress=True)
print('built', round(time.time()-t0, 1), flush=True); D = f'{OUT}/{A.out}'; os.makedirs(D, exist_ok=True); todo = []
for part in A.frames.split(','):
    a, _, st = part.partition(':'); a, _, b = a.partition('-'); todo += range(int(a), int(b or a)+1, int(st or 1))
for fr in todo:
    fp = f'{D}/{fr:04d}.exr'
    if os.path.exists(fp): continue
    t1 = time.time(); sc.frame_set(fr); sc.render.filepath = fp[:-4]+f'_tmp{os.getpid()}.exr'; bpy.ops.render.render(write_still=True); os.replace(sc.render.filepath, fp); print('frame', fr, round(time.time()-t1, 1), flush=True)
os.remove(ep)
