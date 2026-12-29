"""Procedural snow-laden conifer. Unit height 1; returns verts, quads/tris, per-face material (0 needles,1 snow,2 bark)."""
import numpy as np

def conifer(seed, whorls=30, per=7, twigs=7, slim=.17, snow=.62):
    r = np.random.default_rng(seed); V = []; F = []; M = []
    def quad(a, b, c, d, m):
        n = len(V); V.extend((a, b, c, d)); F.append((n, n+1, n+2, n+3)); M.append(m)
    k = 6; ang = np.arange(k)*2*np.pi/k
    for i in range(k):
        a, b = ang[i], ang[(i+1) % k]; w = .012
        quad((np.cos(a)*w, np.sin(a)*w, -.03), (np.cos(b)*w, np.sin(b)*w, -.03), (0.001*np.cos(b), 0.001*np.sin(b), .97), (0.001*np.cos(a), 0.001*np.sin(a), .97), 2)
    up = np.array([0, 0, 1.])
    lean = r.normal(0, .01, 2)
    for w in range(whorls):
        t = (w+r.random()*.6)/whorls; z = .07+.90*t**.93
        L0 = slim*(1-t)**.80*(1 if t > .07 else .8)+.010
        n = max(4, int(per*(1-.35*t)+r.random()))
        ph = r.random()*6.28
        for b in range(n):
            if r.random() < .06: continue
            a = ph+b*6.283/n+r.normal(0, .18); L = L0*r.uniform(.66, 1.18)
            d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-d[1], d[0], 0])
            dr = r.uniform(.30, .62)*(1-.55*t); base = np.array([lean[0]*z, lean[1]*z, z])
            tw = max(3, int(twigs*(.45+.55*L/slim)))
            def P(q): return base+d*L*q+up*(L*(.16*q-dr*q*q))
            hasnow = r.random() < .92
            for q in range(tw):
                q0 = (q+.25)/tw; p = P(q0); tl = L*.46*(1.02-q0)**.7*r.uniform(.7, 1.25)+.003
                for sg in (-1, 1):
                    dd = d*.72+s*sg*r.uniform(.6, 1.0)+up*r.uniform(-.42, -.12); dd /= np.linalg.norm(dd)
                    e = p+dd*tl; hw = tl*.20*r.uniform(.8, 1.2)
                    cr = np.cross(dd, up); cr /= np.linalg.norm(cr)
                    m = (p+e)/2
                    quad(p, m+cr*hw, e, m-cr*hw, 0)
                    quad(p-up*hw*.2, m-up*hw*1.5, e, m+up*hw*.1, 0)
                    if hasnow and r.random() < snow+.25*q0:
                        o = up*(hw*.38+.0006); f = r.uniform(.55, .95)
                        quad(p+o, m+cr*hw*f+o*.7, p+(e-p)*.95+o*.3, m-cr*hw*f+o*.7, 1)
            if hasnow:
                hw = L*.045+.0012; prev = P(0)
                for q in range(1, 5):
                    nx = P(q/4.4); o = up*(.0028+L*.03); quad(prev+o-s*hw, prev+o+s*hw, nx+o+s*hw*.8, nx+o-s*hw*.8, 1); prev = nx
    return np.array(V, np.float32), np.array(F, np.int32), np.array(M, np.int32)
