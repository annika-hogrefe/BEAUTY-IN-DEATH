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


def conifer_close(seed, slim=.16, whorls=50):
    """A pine to be seen from a stone's throw away: open crown, single drooping boughs, twigs with tufts of needles, and snow lying on
    them in rounded lumps. Same output as `conifer`."""
    r = np.random.default_rng(seed); quads, mats = [], []; up = np.array([0, 0, 1.])
    def add(q, m): quads.append(q.reshape(-1, 4, 3)); mats.append(np.full(len(quads[-1]), m))
    nrm = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True)
    def tubes(P, rad, k, m, flat=1.):
        """Tubes along many curves at once. P: (n, points, 3), rad: (n, points)."""
        T = nrm(np.gradient(P, axis=1)); S = nrm(np.cross(T, up)); U = np.cross(S, T); a = np.arange(k)*2*np.pi/k
        ring = P[:, :, None]+rad[:, :, None, None]*(S[:, :, None]*np.cos(a)[:, None]+U[:, :, None]*np.sin(a)[:, None]*flat); nx = np.roll(ring, -1, 2)
        add(np.stack([ring[:, :-1], nx[:, :-1], nx[:, 1:], ring[:, 1:]], -2), m)
    z = np.linspace(-.03, .985, 24); bend = .006*np.sin(z*5+r.uniform(0, 6)); tubes(np.stack([bend, bend[::-1]*.6, z], 1)[None], (.0115*(1-z)**.8+.0009)[None], 9, 2)
    # boughs: uneven lengths, some broken off, lower ones hanging, upper ones reaching up
    t, az = [], []
    for w in range(whorls):
        tw = (w+r.random()*.7)/whorls; n = r.integers(4, 7); ph = r.random()*6.28
        for b in range(n):
            if r.random() > .10: t.append(np.clip(tw+r.normal(0, .006), 0, 1)); az.append(ph+b*6.283/n+r.normal(0, .25))
    t, az = np.array(t), np.array(az); n = len(t); L = (slim*(1-t)**.86+.007)*r.uniform(.55, 1.22, n)*(1+.18*np.sin(az*2+seed)); z0 = .055+.915*t**.94
    d = np.stack([np.cos(az), np.sin(az), 0*az], 1); side = np.stack([-d[:, 1], d[:, 0], 0*az], 1); lift = np.interp(t, [0, .5, .85, 1], [-.02, .10, .35, 1.1]); sag = np.interp(t, [0, .5, .9, 1], [.62, .50, .22, 0])*r.uniform(.7, 1.3, n); sway = r.normal(0, .12, n)
    def bough(q): q = np.asarray(q, float); return np.stack([0*z0, 0*z0, z0], 1)[:, None]+L[:, None, None]*(d[:, None]*q[..., None]*(1-.10*q[..., None]**2)+side[:, None]*(sway[:, None]*q*q)[..., None]+up*((lift[:, None]*q-sag[:, None]*q**1.8+.16*sag[:, None]*q**5))[..., None])
    Q = np.broadcast_to(np.linspace(0, 1, 9), (n, 9)); C = bough(Q); tubes(C, (.0011+.010*L)[:, None]*(1.05-Q)*.55, 5, 2)
    # twigs fan out to both sides and hang a little
    m = 26; q = (np.arange(m)+.5)/m; q = np.clip(.10+.90*q+r.normal(0, .012, (n, m)), .06, 1); root = bough(q); ahead = nrm(bough(np.minimum(q+.03, 1.03))-bough(q-.03)); sg = np.where(np.arange(m) % 2, 1., -1.)*np.ones((n, 1))
    tl = L[:, None]*(.46*np.sin(np.pi*np.clip(q*.80+.13, 0, 1))**.8*(1.08-q*.55))*r.uniform(.6, 1.25, (n, m))*.80+.0022; out = nrm(ahead*.75+side[:, None]*(sg*r.uniform(.6, 1.05, (n, m)))[..., None]-up*r.uniform(.05, .38, (n, m))[..., None])
    root, out, tl = root.reshape(-1, 3), out.reshape(-1, 3), tl.ravel(); keep = r.random(len(tl)) > .08; root, out, tl = root[keep], out[keep], tl[keep]; N = len(tl)
    # needles: a feather of narrow blades around each twig
    k = 13; u = (np.arange(k)+.6)/k; at = root[:, None]+out[:, None]*(tl[:, None]*u)[..., None]-up*(tl[:, None]*.22*u*u)[..., None]; sd = nrm(np.cross(out, up)); vert = np.cross(sd, out); roll = r.uniform(0, 6.28, (N, k)); sgn = np.where(np.arange(k) % 2, 1., -1.)
    nd = nrm(out[:, None]*.85+sd[:, None]*(sgn*r.uniform(.6, 1.1, (N, k)))[..., None]+vert[:, None]*(np.sin(roll)*.55)[..., None]); nl = np.minimum(.0088, .30*tl[:, None]+.0018)*r.uniform(.7, 1.25, (N, k))*(1.1-.45*u); nw = nrm(np.cross(nd, vert[:, None]+.6*sd[:, None]*np.cos(roll)[..., None]))*(nl*.17)[..., None]
    e = at+nd*nl[..., None]-up*(nl*.18)[..., None]; mid = at+nd*(nl*.55)[..., None]; add(np.stack([at, mid+nw, e, mid-nw], -2), 0)
    # snow: long uneven cushions on the boughs, small ones on the twigs
    qs = np.linspace(.16, .97, 15); S = bough(np.broadcast_to(qs, (n, 15))); lump = np.clip(1+.55*np.sin(qs*17+r.uniform(0, 6, (n, 1)))+.4*np.sin(qs*37+r.uniform(0, 6, (n, 1)))+r.normal(0, .15, (n, 15)), .12, 2)*np.sin(np.pi*np.linspace(.03, .97, 15))**.5*(r.random((n, 1)) > .12)
    rad = np.minimum(.030*L[:, None]+.0011, .0052)*lump; tubes(S+up*(rad*.55)[..., None], rad, 7, 1, .62)
    w = r.random(N) < .62; rs, os, ts = root[w], out[w], tl[w]; us = np.linspace(.05, .92, 6); P = rs[:, None]+os[:, None]*(ts[:, None]*us)[..., None]-up*(ts[:, None]*.22*us*us)[..., None]
    rad = np.minimum(.085*ts, .0030)[:, None]*np.array([.25, .9, 1.05, .95, .7, .12])*r.uniform(.55, 1.3, (len(ts), 6)); tubes(P+up*(rad*.6)[..., None], rad, 5, 1, .6)
    V = np.concatenate(quads).reshape(-1, 3); return V, np.arange(len(V)).reshape(-1, 4), np.concatenate(mats)
