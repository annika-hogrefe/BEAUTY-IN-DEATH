"""The snow around him. It is untouched until his body presses into it: the solved skeleton carves it frame by frame, the displaced
snow piles up at the edge of every hollow, and clumps fly from each impact."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter
from animation import collapse as C, spray
from animation.body import solve
from character import rigging as R
from scene.layout import snow_height, to_world
from scene.materials import blood_in_snow, litter, near_snow
from utils.geometry import gridmesh, join, tube
from utils.helpers import FPS, FRAME_COUNT, new_object
from utils.noise import grid

CELL, HALF, CENTRE = .006, 2.2, to_world(np.array([0, -.45, 0]))[:2]          # carving grid, metres, world
STAGES = sorted([0.]+[q for _, a, b, *_ in C.STEPS for q in (a+.12, b-.14, b+.02)]+[C.KNEES-.5, C.KNEES-.12, C.KNEES+.02, C.KNEES+.3, 7.58, 7.67, 7.75, 7.82, 7.89, 7.96, 8.03, 8.10, 8.18, 8.5, 12., 12.7, 13.2, 13.65, 14.5])     # snow shapes stored as shape keys

# where and when blood falls: from the wounds as he walks, then steadily below him once he hangs over the snow
def _drops():
    rng = np.random.default_rng(9); o = []
    for t in np.r_[np.sort(rng.uniform(-.3, 6.2, 34)), np.sort(rng.uniform(6.6, 7.5, 6)), np.sort(rng.uniform(8.2, 9.7, 26)), np.sort(rng.uniform(9.7, 13.5, 16)), 15.1, 16.9, 19.0]:
        J = solve(round(max(float(t), -1.), 3)); p = J['chest'][0]+J['chest'][1]@np.array([rng.normal(0, .055), .17 if t < 7 else .20+.12*rng.random(), -.17+rng.normal(0, .04)]); o.append((t+.42 if t < 7 else t+.2, p[0]+rng.normal(0, .015), p[1]+rng.normal(.03, .03)))
    return o



def _capsules(t):
    """His body as rounded bars (p0, p1, radius) in world space, for contact with snow."""
    J = solve(round(t, 6)); o = []; at = lambda n, *v: J[n][0]+J[n][1]@np.array(v)
    add = lambda a, b, r: o.append((*to_world(a), *to_world(b), r))
    for x in (-.075, 0, .075): add(at('chest', x*1.25, -.075, -.06), at('chest', x, -.070, -.33), .118); add(at('pelvis', x, -.02, .06), at('pelvis', x, -.02, -.02), .125)
    for s in 'rl':
        T, S, A = J['thigh_'+s][0], J['shin_'+s][0], J['foot_'+s][0]; add(T, S, .078); add(S, S, .074); add(S, A, .056)
        for x in (-.020, .020): add(at('foot_'+s, x, -.04, -R.ANKLE_HEIGHT+.026), at('foot_'+s, x*.8, .185, -R.ANKLE_HEIGHT+.026), .028)
        E_, W = J['forearm_'+s][0], J['hand_'+s][0]; add(J['upperarm_'+s][0], E_, .060); add(E_, W, .048); add(at('cuff_'+s, 0, -.13, 0), at('cuff_'+s, 0, -.09, 0), .052)
        for x in (-.024, 0, .024): add(at('hand_'+s, x, .0, 0), at('hand_'+s, x, .088, 0), .021)
        for q, (_, _, ls, r) in enumerate(R.FINGERS):
            for i in range(3): add(at(f'f{q}{i}_{s}', 0, 0, 0), at(f'f{q}{i}_{s}', 0, ls[i], 0), r+.003)
    h = J['head']; add(h[0]+h[1]@np.array([0, .01, .09]), h[0]+h[1]@np.array([0, .03, .11]), .105); return np.array(o)


@njit(fastmath=True)
def _carve(H, caps, x0, y0, cell):
    """Lower the height grid to just below every bar."""
    n = H.shape[0]
    for c in caps:
        ax, ay, az, bx, by, bz, r = c; i0 = max(0, int((min(ay, by)-r-y0)/cell)); i1 = min(n-1, int((max(ay, by)+r-y0)/cell)+1); j0 = max(0, int((min(ax, bx)-r-x0)/cell)); j1 = min(n-1, int((max(ax, bx)+r-x0)/cell)+1)
        ex, ey, ez = bx-ax, by-ay, bz-az; q = ex*ex+ey*ey+1e-9
        for i in range(i0, i1+1):
            for j in range(j0, j1+1):
                x, y = x0+j*cell, y0+i*cell; u = min(1., max(0., ((x-ax)*ex+(y-ay)*ey)/q)); d2 = (x-ax-u*ex)**2+(y-ay-u*ey)**2
                if d2 < r*r: H[i, j] = min(H[i, j], az+u*ez-np.sqrt(r*r-d2)-.002)


def _stages():
    """Snow displacement (carved minus original) at each stage, on the regular grid."""
    n = int(2*HALF/CELL); xs = CENTRE[0]-HALF+np.arange(n)*CELL; ys = CENTRE[1]-HALF+np.arange(n)*CELL; X, Y = np.meshgrid(xs, ys); base = snow_height(X, Y).astype(np.float64); H = base.copy(); out = []; t = 0.
    rough = grid(X/.055, Y/.055, 8.8, 5, 0); wide = grid(X/.22, Y/.22, 3.1, 4, 0); clod = grid(X/.028, Y/.028, 5.7, 4, 1)
    for stage in STAGES:
        while t <= stage+1e-6: _carve(H, _capsules(t), xs[0], ys[0], CELL); t += 1/FPS
        cut = base-H; walls = gaussian_filter(minimum_filter(H, 3), 1.1)              # loose snow slumps a little at the edges
        press = np.minimum(walls, H+.004)-base; free = np.clip(1-cut/.012, 0, 1)
        pile = gaussian_filter(cut, 7)*1.05+gaussian_filter(cut, 16)*.55; pile = np.minimum(pile, .085)*np.clip(1+1.5*rough+1.2*wide, .05, 2.6)*free
        # broken crust: ragged lumps close to every hollow
        broken = np.clip(gaussian_filter(cut, 9)*45, 0, 1)*free*np.clip(clod-.42, 0, 1)*.050; out.append((press*(1-free*.0)+pile+broken).astype(np.float32))
    return xs[0], ys[0], out


def build_snow_bed(subsurface=True):
    """Create the snow, key its shapes to the fall, and return a function that places the flying clumps for a given time."""
    x0, y0, D = _stages(); centre = to_world(np.array([0, .30, 0]))[:2]
    r = np.r_[.0005, .02, np.geomspace(.05, 24, 860)]; a = np.linspace(0, 2*np.pi, 1200, endpoint=False); AA, RR = np.meshgrid(a, r); gx, gy = centre[0]+RR*np.cos(AA), centre[1]+RR*np.sin(AA); gz = snow_height(gx, gy)
    at = lambda d, x, y, o=1: map_coordinates(d, [(np.asarray(y)-y0)/CELL, (np.asarray(x)-x0)/CELL], order=o, mode='constant')
    P = np.stack([gx, gy, gz], -1); V, F = gridmesh(P, True); SN = near_snow(subsurface); far = np.hypot(gx, gy)
    ob = new_object('SnowBed', (V, F[:, ::-1]), SN, attrs=dict(rad=far, blood=np.zeros(gx.shape))); ob.shape_key_add(name='Untouched'); blocks = []
    for k, d in enumerate(D):
        s = ob.shape_key_add(name=f'Stage{k}'); W = V.copy(); W[:, 2] += at(d, gx, gy).ravel(); s.data.foreach_set('co', W.astype(np.float32).ravel()); blocks.append(s)
    for fr in range(-1, FRAME_COUNT+1):
        t = fr/FPS; i = int(np.clip(np.searchsorted(STAGES, t, 'right')-1, 0, len(D)-2)); u = float(np.clip((t-STAGES[i])/(STAGES[i+1]-STAGES[i]), 0, 1))
        if t > STAGES[-1]+.1: break
        for k, s in enumerate(blocks): s.value = (1-u) if k == i else (u if k == i+1 else 0.); s.keyframe_insert('value', frame=fr)
    # blood: each drop its own small soaked pit, out of sight until it lands
    rng = np.random.default_rng(9); dr = []; when = []
    for t0, bx, by in _drops():
        c = to_world(np.array([bx, by, 0])); rad = rng.choice([.003, .005, .008, .011, .015], p=[.26, .32, .25, .12, .05]); ph = rng.random()*6; a_ = np.linspace(0, 2*np.pi, 22, endpoint=False); q_ = np.linspace(0, 1, 5); rr = 1+.16*np.sin(3*a_+ph)+.09*np.sin(7*a_+2*ph)
        lay = D[int(np.clip(np.searchsorted(STAGES, t0, 'right')-1, 0, len(D)-1))]
        for m in range(3):
            o = rng.normal(0, 2.2, 2)*rad*(m > 0); r_ = rad*(1 if m == 0 else .28); x, y = c[0]+o[0]+np.outer(q_, np.cos(a_)*rr)*r_, c[1]+o[1]+np.outer(q_, np.sin(a_)*rr)*r_; g = gridmesh(np.stack([x, y, snow_height(x, y)+at(lay, x, y)+.0009+.0010*(1-q_[:, None]**2)], -1), True); dr.append(g); when.append(np.full(len(g[0]), t0))
    blood = new_object('BloodDrops', join(dr), blood_in_snow()); BV = join(dr)[0]; when = np.concatenate(when)
    # wind-blown needles, bark and grit: what a real snowfield near a forest is littered with
    rng = np.random.default_rng(31); lit = []
    for _ in range(420):
        an, d = rng.uniform(0, 6.28), 3.2*rng.random()**.7; x, y = np.array([.3+d*np.cos(an), .5+d*np.sin(an)]); L = rng.choice([.004, .012, .022], p=[.45, .40, .15])*rng.uniform(.6, 1.4); yaw = rng.uniform(0, 6.28); q = np.linspace(-.5, .5, 5); px, py = x+q*L*np.cos(yaw), y+q*L*np.sin(yaw)+q*q*L*.3
        lit.append(tube(np.stack([px, py, snow_height(px, py)+at(D[0], px, py)+.0008], 1), rng.uniform(.0005, .0011), 5))
    new_object('Litter', join(lit), litter())
    # clumps: one mesh, its vertices moved every frame
    rng = np.random.default_rng(3); e_ = np.linspace(.05, 3.09, 8); b_ = np.linspace(0, 2*np.pi, 11, endpoint=False); shapes = []
    for rad in spray.CLUMP_RADIUS:
        sq = rng.uniform(.6, 1.2, 3); pz = rng.random()*50; shapes.append(gridmesh(np.array([[rad*sq*np.array([np.sin(i)*np.cos(j), np.sin(i)*np.sin(j), np.cos(i)])*(1+.35*np.sin(3*j+pz)*np.sin(2*i+pz)) for j in b_] for i in e_]), True))
    CV, CF = join(shapes); n = len(shapes[0][0]); cl = new_object('SnowClumps', (CV, CF), SN, attrs=dict(rad=np.zeros(len(CV)), blood=np.zeros(len(CV)))); shape = CV.reshape(-1, n, 3); end = at(D[-1], spray.clumps(99)[0][:, 0], spray.clumps(99)[0][:, 1])

    def update(t):
        p, on = spray.clumps(t); landed = np.clip((t-spray.CT)/np.maximum(spray.LAND, .02), 0, 1); p = p.copy(); rest = snow_height(p[:, 0], p[:, 1])+end+spray.CLUMP_RADIUS*.35; p[:, 2] = np.where(landed >= 1, rest, np.maximum(p[:, 2], rest))
        v = shape*np.where(on, 1, 0)[:, None, None]+p[:, None]-np.where(on, 0, 50)[:, None, None]*np.array([0, 0, 1]); cl.data.vertices.foreach_set('co', v.astype(np.float32).ravel()); cl.data.update()
        b = BV.copy(); b[:, 2] -= 2.*(when > t); blood.data.vertices.foreach_set('co', b.astype(np.float32).ravel()); blood.data.update()
    return update
