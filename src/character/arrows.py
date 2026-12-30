"""The three arrows: where they struck, and their geometry."""
import numpy as np
from utils.geometry import gridmesh, join, tube

# (s, x) on the chest, direction of the shaft (right, forward, up) in chest space, length that stands out of the steel.
# Three archers, three distances: one high near the left shoulder, one low on the left ribs, one that snapped off beside the breastbone, where he sees it best.
WOUNDS = [((.104, -.112), (-.66, 1.0, -.34), .172), ((.128, .040), (.26, 1.0, .02), .056), ((.256, -.040), (.07, 1.0, -.16), .168)]
BROKEN = 1


def broken_shaft(vis):
    """The stump of a snapped arrow: the wood tore along its grain and left uneven splinters. Returns weathered outside and raw inside."""
    rng = np.random.default_rng(12); k = 48; a = np.arange(k)*2*np.pi/k; gap = lambda c: (a-c+np.pi) % (2*np.pi)-np.pi
    # the shaft split in steps: one half broke low, the other tore further up, and the edge between them is ragged
    tear = .0065*np.tanh(2.6*np.cos(a-2.3))+.0022*np.sin(5*a+1.1)+rng.uniform(-.0021, .0021, k)+.0050*np.exp(-(gap(1.2)/.22)**2)+.0036*np.exp(-(gap(3.3)/.16)**2)
    z0 = np.linspace(0, 1, 26); r = .0046*np.ones((26, k)); r[-2:] *= np.array([.99, .95])[:, None]; Z = -.05+(vis+.05+tear)[None]*z0[:, None]; wall = np.stack([r*np.cos(a)+.0010*np.sin(Z*9), r*np.sin(a), Z], -1)
    q = np.linspace(1, 0, 9)[:, None]; core = np.stack([.0043*q*np.cos(a), .0043*q*np.sin(a), vis+tear*q**.45+.0022*np.sin(4*a+q*11)*q*(1-q)*4], -1); core[..., 0] += .0010*np.sin(core[..., 2]*9); fibres = []
    def fibre(b, rad, L, out, thick, low=.006): u = np.linspace(0, 1, 9); return tube(np.stack([(rad+out*L*u**1.7)*np.cos(b), (rad+out*L*u**1.7)*np.sin(b), vis-low+L*u*(1-.35*min(out, 1.5)*u)], 1), thick*(1-.88*u**1.6), 6)
    for _ in range(26): fibres.append(fibre(rng.uniform(0, 2*np.pi), .0041*np.sqrt(rng.random()), rng.uniform(.006, .016), rng.uniform(-.1, .5), .00055*rng.uniform(.7, 1.5)))
    fibres += [fibre(5.2, .0036, .021, 1.25, .00125, .010), fibre(5.7, .0036, .015, .85, .0010, .009), fibre(4.6, .0034, .013, 1.0, .0008, .008)]          # a strip that only bent aside when the arrow snapped
    return dict(shaft=gridmesh(wall, True), raw=join([gridmesh(core, True)]+fibres))


def arrow(vis):
    """shaft along +Z, origin at the point of entry; returns dict of parts"""
    z = np.linspace(-.05, vis, 60); r = np.interp(z, [-.05, vis*.5, vis], [.0044, .0047, .0040]); c = np.stack([.0012*np.sin(z*9), .0010*np.cos(z*7), z], 1)
    shaft = tube(c, r, 14); e = c[-1]; nock = tube(e+np.array([[0, 0, -.012], [0, 0, 0], [0, 0, .006]]), [.0046, .0049, .0043], 12)
    slot = [tube(e+np.array([[sx*.0030, 0, .004], [sx*.0032, 0, .013]]), [.0017, .0012], 8) for sx in (-1, 1)]
    L = .100; z1 = vis-.020; vanes = []; rng = np.random.default_rng(int(vis*1e4))
    for k in range(3):
        a = k*2*np.pi/3+.5; m, n = 150, 9; u = np.linspace(0, 1, m); prof = .0175*np.minimum(1, (u/.62)**.75)*np.clip((1-u)/.05, 0, 1)**.5
        rag = np.ones(m)*(1+.05*rng.normal(size=m)); 
        for _ in range(4): i = rng.integers(20, m-12); rag[i:i+rng.integers(2, 4)] *= rng.uniform(.25, .75)
        P = np.zeros((m, n, 3))
        for j in range(n):
            q = j/(n-1); h = .0042+prof*rag*q; tw = a+.16*(u-.5)+.10*q*np.sin(u*9+k)+.05*q*rng.normal()
            P[:, j] = np.stack([h*np.cos(tw), h*np.sin(tw), z1-L+u*L+.0105*q*prof/.0175], 1)
        vanes.append(gridmesh(P))
    wrap = []
    for c0 in (z1-L-.004, z1-.001):
        t = np.linspace(0, 1, 140); wrap.append(tube(np.stack([.0052*np.cos(t*50), .0052*np.sin(t*50), c0+t*.010], 1), .00055, 5))
    return dict(shaft=join([shaft, nock]+slot), vane=join(vanes), wrap=join(wrap))
