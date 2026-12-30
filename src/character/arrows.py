"""The three arrows: where they struck, and their geometry."""
import numpy as np
from utils.geometry import gridmesh, join, tube

# (s, x) on the chest, direction of the shaft (right, forward, up) in chest space, visible length
# They came from different archers a little to his left, so angles and depths differ.
WOUNDS = [((.142, -.092), (-.21, 1.0, -.08), .35), ((.134, .074), (-.04, 1.0, -.15), .34), ((.252, -.034), (-.10, 1.0, -.30), .35)]


def arrow(vis):
    """shaft along +Z, origin at the point of entry; returns dict of parts"""
    z = np.linspace(-.05, vis, 60); r = np.interp(z, [-.05, vis*.5, vis], [.0044, .0047, .0040]); c = np.stack([.0012*np.sin(z*9), .0010*np.cos(z*7), z], 1)
    shaft = tube(c, r, 14); e = c[-1]; nock = tube(e+np.array([[0, 0, -.012], [0, 0, 0], [0, 0, .006]]), [.0046, .0049, .0043], 12)
    slot = [tube(e+np.array([[sx*.0030, 0, .004], [sx*.0032, 0, .013]]), [.0017, .0012], 8) for sx in (-1, 1)]
    L = .115; z1 = vis-.022; vanes = []; rng = np.random.default_rng(int(vis*1e4))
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
