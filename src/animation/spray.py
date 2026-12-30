"""Snow thrown up by his fall: heavy clumps that arc and land, and fine powder that hangs and drifts away.

Both are closed-form functions of time, so any frame can be computed on its own."""
import numpy as np
from animation.collapse import IMPACTS
from animation.weather import carried, TOWARDS
from scene.layout import BODY_TO_WORLD, snow_height, to_world

_rng = np.random.default_rng(77)


def _burst(count, speed, up, spread):
    """Launch state for every particle: time, position, velocity."""
    out = []
    for t0, x, y, g in IMPACTS:
        _rng = np.random.default_rng([count, int(round(t0*1000))])          # its own dice: changing one contact leaves the others alone
        n = int(count*g); a = _rng.uniform(0, 2*np.pi, n); r = spread*(.35+.65*g)*np.sqrt(_rng.random(n)); v = speed*(.45+.55*g)*_rng.lognormal(0, .45, n)
        p = to_world(np.stack([x+r*np.cos(a), y+r*np.sin(a), 0*a], 1)); p[:, 2] = snow_height(p[:, 0], p[:, 1], False)+.01
        vel = np.stack([np.cos(a)*v, np.sin(a)*v, up*(.4+.6*g)*_rng.uniform(.25, 1.1, n)], 1)@BODY_TO_WORLD.T; out.append((t0+_rng.uniform(0, .10, n), p, vel))
    return [np.concatenate(q) for q in zip(*out)]


CT, CP, CV = _burst(330, .85, 2.0, .26)
CLUMP_RADIUS = .0018+.0105*_rng.random(len(CT))**2.6
_a, _b = CV[:, 2]+.33*CV[:, 1]+.10*CV[:, 0], 4.905
LAND = _a/_b                                             # flight time back to the slope
PT, PP, PV = _burst(9000, .95, 1.9, .20)
POWDER_RADIUS = _rng.lognormal(np.log(.00085), .55, len(PT)).clip(.0004, .0045); _life = _rng.uniform(.4, 2.4, len(PT)); _drift = _rng.normal(0, .10, (len(PT), 3))
FT, FP, FV = _burst(70, .8, 1.3, .20); _flife = _rng.uniform(1.0, 3.2, len(FT)); _fsize = _rng.uniform(.035, .08, len(FT))


def _fly(t, t0, p, v, wind, drag, light):
    """Thrown, braked by the air, sinking, and carried off by the wind; `light` is how much of the wind reaches it close to the ground."""
    s = np.maximum(t-t0, 0)[:, None]; blown = np.maximum(carried(t)-carried(t0+.08), 0)[:, None]; return p+v*(1-np.exp(-drag*s))/drag+wind*np.maximum(s-.12, 0)+light*blown*TOWARDS


def powder(ta, tb):
    """Positions at two moments and apparent radius of the grains still in the air; they shrink away as they disperse."""
    w = np.array([0, 0, -.20])+_drift; age = tb-PT; on = (age > 0) & (age < _life); return _fly(ta, PT, PP, PV, w, 4.2, .34)[on], _fly(tb, PT, PP, PV, w, 4.2, .34)[on], (POWDER_RADIUS*np.maximum(1-age/_life, 0)**.6)[on]


def puffs(t):
    """Position, radius and opacity of the soft clouds of finest snow."""
    age = t-FT; on = (age > 0) & (age < _flife); u = age/_flife
    return _fly(t, FT, FP, FV, np.array([0, 0, .02]), 3.0, .26)[on], (_fsize*(1+2.6*np.maximum(age, 0)**.6))[on], (np.minimum(1, age/.05)*np.maximum(1-u, 0)**1.6*.13)[on]


def clumps(t):
    """World positions of the heavy clumps, and a mask of those already in play at time t."""
    s = np.clip(t-CT, 0, np.maximum(LAND, .02))[:, None]; return CP+CV*s-np.array([0, 0, 4.905])*s*s, t > CT
