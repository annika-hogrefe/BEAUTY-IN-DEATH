"""Crimson cords and cloth strips. They hang from the armour, swing with his body and drape over steel and snow (position-based chains)."""
import numpy as np
from scipy.interpolate import CubicSpline
from animation.body import _SHAFTS, solve
from character.armour import _chest_tree, chest_at
from scene.layout import BODY_TO_WORLD, GROUND_0, snow_height
from utils.geometry import gridmesh, join
from utils.helpers import FPS, FRAME_COUNT, wander

SUB = 6


class Chain:
    def __init__(self, name, nodes, length, radius, top, bottom=None, tip=1.):
        self.name, self.n, self.rest, self.radius, self.top, self.bottom = name, nodes, length/(nodes-1), radius, top, bottom; self.w = np.ones(nodes); self.w[-3:] /= tip; self.w[0] = 0
        if bottom: self.w[-1] = 0


def _surface(s, x, out): p, n = chest_at(s, x); return 'chest', p+n*out
CHAINS = [Chain('cord', 34, .615, .0040, _surface(.006, -.060, .008), ('tasset_l', np.array([0, .040, -.052]))),
          Chain('stub', 9, .105, .0040, _surface(.006, .036, .008), tip=2.),
          Chain('strip_l', 20, .47, .0030, ('pelvis', np.array([-.020, .124, -.046])), tip=4.), Chain('strip_r', 20, .43, .0030, ('pelvis', np.array([.020, .124, -.046])), tip=4.)]


def _push(p, r, J, cloth):
    """Move points out of the chest, waist, legs, shafts and snow."""
    P, Q = J['chest']; tree, S, N = _chest_tree(); q = (p-P)@Q; d, i = tree.query(q); h = ((q-S[i])*N[i]).sum(1); need = np.where((d < .10) & (h > -.09), np.maximum(r+.0015-h, 0), 0); p = p+(N[i]*need[:, None])@Q.T
    if not cloth:
        for a, u, L in _SHAFTS: v = (p-P)@Q-a; k = np.clip(v@u, 0, L); e = v-k[:, None]*u; l = np.linalg.norm(e, axis=1)+1e-9; p = p+((e/l[:, None])*np.maximum(r+.0052-l, 0)[:, None])@Q.T
    bars = [(J['pelvis'][0]+J['pelvis'][1]@np.array([x, .006, .13]), J['pelvis'][0]+J['pelvis'][1]@np.array([x, .006, -.04]), .112) for x in (-.07, 0, .07)]
    for s in 'rl': T, K, A = J['thigh_'+s][0], J['shin_'+s][0], J['foot_'+s][0]; bars += [(T, K, .096), (K, K+1e-4, .084), (K, A, .070)]
    for a, b, rad in bars:
        e = b-a; k = np.clip(((p-a)@e)/(e@e), 0, 1); v = p-a-k[:, None]*e; l = np.linalg.norm(v, axis=1)+1e-9; p = p+v/l[:, None]*np.maximum(rad+r-l, 0)[:, None]
    w = p@BODY_TO_WORLD.T; g = snow_height(w[:, 0], w[:, 1], False)-GROUND_0-.012+r; p = p.copy(); p[:, 2] = np.maximum(p[:, 2], g); return p


def simulate():
    """Node positions of every chain at every frame, from -1 to the end: {name: (frames, nodes, 3)}."""
    out = {}; key = ('chest', 'pelvis', 'thigh_r', 'thigh_l', 'shin_r', 'shin_l', 'foot_r', 'foot_l', 'tasset_l'); pose = {fr: {k: solve(round(fr/FPS, 6))[k] for k in key} for fr in range(-1, FRAME_COUNT+1)}
    def between(a, b, f): return {k: (a[k][0]*(1-f)+b[k][0]*f, a[k][1] if f < .5 else b[k][1]) for k in key}
    for ci, c in enumerate(CHAINS):
        at = lambda J, a: J[a[0]][0]+J[a[0]][1]@a[1]; J = pose[-1]; a = at(J, c.top); b = at(J, c.bottom) if c.bottom else a+np.array([0, .02, -c.rest*(c.n-1)]); p = np.linspace(a, b, c.n); p[1:-1, 1] += .05; old = p.copy(); hist = []; dt = 1/FPS/SUB; cloth = c.name[:5] == 'strip'
        for fr in range(-40, FRAME_COUNT+1):
            J0, J1 = pose[max(fr-1, -1)], pose[max(fr, -1)]; t = fr/FPS
            for s in range(SUB):
                J = between(J0, J1, (s+1)/SUB); wind = np.array([wander(np.clip(t, 0, 99), 300+ci, .7), wander(np.clip(t, 0, 99), 310+ci, .6), 0])*(.9 if cloth else .25)+np.array([.3, -.2, 0])*(1 if cloth else 0)
                v = (p-old)*(.988 if t > 0 else .93); old = p; p = p+v*(c.w > 0)[:, None]+(np.array([0, 0, -9.81])+wind)*dt*dt*(c.w > 0)[:, None]; p[0] = at(J, c.top)
                if c.bottom: p[-1] = at(J, c.bottom)
                for it in range(14):
                    for o in (0, 1):
                        i = np.arange(o, c.n-1, 2); e = p[i+1]-p[i]; l = np.linalg.norm(e, axis=1); w0, w1 = c.w[i], c.w[i+1]; g = (e/l[:, None])*((l-c.rest)/(w0+w1+1e-9))[:, None]; p[i] += g*w0[:, None]; p[i+1] -= g*w1[:, None]
                    if it % 7 == 6: q = _push(p, c.radius, J, cloth); q = np.where((c.w > 0)[:, None], q, p); touched = np.abs(q-p).sum(1) > 1e-7; p = q; old = np.where(touched[:, None], old+(p-old)*.35, old)       # friction
            if fr >= -1: hist.append(p.copy())
        out[c.name] = np.array(hist)
    return out


def _smooth(nodes, m): k = np.linspace(0, 1, len(nodes)); return CubicSpline(k, nodes)(np.linspace(0, 1, m))


def cord_mesh(nodes, m):
    """Three braided strands."""
    c = _smooth(nodes, m); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); u = np.cross(T, [.12, .25, .96]); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(T, u); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); b = np.arange(7)*2*np.pi/7; o = []
    for k in range(3):
        f = 2*np.pi*(s/.0165+k/3); ce = c+.00215*(np.cos(f)[:, None]*u+np.sin(f)[:, None]*v); o.append(gridmesh(ce[:, None]+.00215*(np.cos(b)[None, :, None]*u[:, None]+np.sin(b)[None, :, None]*v[:, None]), True))
    return join(o)


def strip_mesh(nodes, side, tip=False, width=.0165):
    """Flat cloth strip; `tip` returns only the pointed brass end."""
    m = 64; c = _smooth(nodes, m); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = side-T*(T@side)[:, None]; S /= np.linalg.norm(S, axis=1, keepdims=True); n = np.cross(S, T); k = np.linspace(0, 1, m); g = np.linspace(-1, 1, 9)
    a, b = (int(m*.80), m) if tip else (0, int(m*.84)); hw = width*(np.clip((1-k)/.15, 0, 1)**.8*1.06+.0004 if tip else np.ones(m)); lift = .0016 if tip else 0.
    return gridmesh((c[:, None]+(g[None, :]*hw[:, None])[..., None]*S[:, None]+(lift*(1-g[None, :]**2*.4)+(0 if tip else .0012)*np.sin(g*4+k[:, None]*9))[..., None]*n[:, None])[a:b])


def shapes(sim, fr):
    """All soft parts at a frame, in body coordinates."""
    i = int(np.clip(fr+1, 0, FRAME_COUNT+1)); side = solve(round(np.clip(fr, -1, FRAME_COUNT)/FPS, 6))['pelvis'][1][:, 0]
    return dict(cords=join([cord_mesh(sim['cord'][i], 260), cord_mesh(sim['stub'][i], 60)]), strips=join([strip_mesh(sim[k][i], side) for k in ('strip_l', 'strip_r')]), tips=join([strip_mesh(sim[k][i], side, True) for k in ('strip_l', 'strip_r')]))
