"""Plate, mail, cloth and gauntlet geometry, built per bone. Every part lives in its joint's own space (see rigging.py), so
plates ride on the skeleton and joints articulate. Only surfaces his own eyes can reach are modelled: no helmet, face or back.

Chest space: origin at the hollow of the throat, +X right, +Y forward, +Z up. `s` runs down the chest, `x` across, `n` outward."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from character import rigging as R
from character.arrows import WOUNDS
from character.ornament import coords, deco, gild
from utils.geometry import gridmesh, join, tube
from utils.noise import grid

DN, NN, XX = np.array([0, 0, -1.]), np.array([0, 1., 0]), np.array([1., 0, 0])
def body(s, x, n): return np.multiply.outer(s, DN)+np.multiply.outer(x, XX)+np.multiply.outer(n, NN)
def ip(v, *kv): from scipy.interpolate import PchipInterpolator as P; k = np.array(kv); return P(k[:, 0], k[:, 1])(v)
def wid(s): return ip(s, (-.03, .095), (.0, .108), (.05, .150), (.11, .176), (.2, .186), (.3, .166), (.375, .148), (.40, .156), (.425, .176))
def dep(s): return ip(s, (-.03, .070), (.0, .078), (.05, .100), (.13, .128), (.21, .138), (.3, .112), (.375, .070), (.40, .074), (.425, .090))
def chest(s, ph, off=0.):
    a = wid(s)+off; b = dep(s)+off; c = np.cos(ph); x = a*np.sign(np.sin(ph))*np.abs(np.sin(ph))**.92
    n = b*np.sign(c)*np.abs(c)**.80+.014*np.exp(-(ph/.10)**2)*np.clip((s-.02)/.06, 0, 1)
    return x, n-.06
def chest_at(s, x):
    """surface point and normal of the breastplate at torso coordinates"""
    ph = np.arcsin(np.clip(np.abs(x)/wid(s), 0, .999)**(1/.92))*np.sign(x)
    f = lambda s, p: (lambda q: body(np.array(s), np.array(q[0]), np.array(q[1])))(chest(np.array(float(s)), np.array(float(p))))
    p = f(s, ph); a = f(s+.002, ph)-f(s-.002, ph); b = f(s, ph+.01)-f(s, ph-.01); n = np.cross(a, b); n /= np.linalg.norm(n); return p, n*np.sign(n@NN)
def dome(p, n, r, h=.6):
    n = n/np.linalg.norm(n); u = np.cross(n, [.31, .77, .55]); u /= np.linalg.norm(u); v = np.cross(n, u); a = np.arange(12)*np.pi/6; e = np.linspace(0, np.pi/2, 5)
    return gridmesh(np.array([[p+r*np.cos(q)*(np.cos(b)*u+np.sin(b)*v)+n*r*h*np.sin(q) for b in a] for q in e]), True)
def mail(fn, nu, nv, r=.0046, w=.00075):
    """interlinked rings laid over surface fn(u,v)->point; alternate rows lean opposite ways"""
    k, q = 12, 5; a = np.arange(k)*2*np.pi/k; b = np.arange(q)*2*np.pi/q; A, B = np.meshgrid(a, b, indexing='ij')
    R = np.stack([(r+w*np.cos(B))*np.cos(A), (r+w*np.cos(B))*np.sin(A), w*np.sin(B)], -1)
    i = np.arange(k*q).reshape(k, q); j = np.roll(i, -1, 0); f = np.stack([i, j, np.roll(j, -1, 1), np.roll(i, -1, 1)], -1).reshape(-1, 4); out = []
    for iv in range(nv):
        for iu in range(nu):
            u = (iu+.5*(iv % 2))/nu; v = iv/nv; e = 1e-3; p = fn(u, v); du = fn(u+e, v)-p; dv = fn(u, v+e)-p
            du /= np.linalg.norm(du)+1e-12; n = np.cross(du, dv); n /= np.linalg.norm(n)+1e-12; dv = np.cross(n, du)
            c, s = np.cos(.55*(1 if iv % 2 else -1)), np.sin(.55*(1 if iv % 2 else -1)); M = np.stack([du, c*dv+s*n, -s*dv+c*n]); out.append(((R@M+p).reshape(-1, 3), f))
    return join(out)

@lru_cache(maxsize=1)
def _chest_tree():
    s, ph = np.meshgrid(np.linspace(-.005, .425, 260), np.radians(np.linspace(-108, 108, 420)), indexing='ij'); x, n = chest(s, ph); P = body(s, x, n)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True); N *= np.sign((N@NN).mean()); return cKDTree(P.reshape(-1, 3)), P.reshape(-1, 3), N.reshape(-1, 3)


def chest_front(q):
    """Signed free distance from points in chest space to the breastplate: negative means inside it. Capped at 12 cm."""
    tree, P, N = _chest_tree(); d, i = tree.query(q, distance_upper_bound=.12); far = ~np.isfinite(d); i = np.where(far, 0, i); return np.where(far, .12, np.where(d < .09, ((q-P[i])*N[i]).sum(1), d))


def plackart_top(ph):
    """Upper edge of the reinforcing lower plate: a sharp chevron pointing at the throat."""
    return .142+.120*np.abs(np.sin(ph))**.92


def breastplate(nu=900, nv=800):
    s = np.linspace(-.005, .425, nv); ph = np.radians(np.linspace(-108, 108, nu)); PH, SS_ = np.meshgrid(ph, s); x, n = chest(SS_, PH)
    # neck opening scooped, arm openings cut back
    P = body(SS_, x, n); lift = .035*np.clip(1-SS_/.10, 0, 1)**2*np.abs(np.sin(PH))**2; P = P-lift[..., None]*DN
    blood = np.zeros(P.shape[:2]); wound = np.full(P.shape[:2], 9.)
    N_ = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N_ /= np.linalg.norm(N_, axis=-1, keepdims=True); N_ *= np.sign((N_@NN).mean())
    dents = np.zeros(P.shape[:2]); rng = np.random.default_rng(3)
    for (ws, wx), dr, _ in WOUNDS:
        p, nn = chest_at(ws, wx); u = np.array(dr)/np.linalg.norm(dr); slant = u-nn*(u@nn); g_ = P-p; across = g_-(g_@u)[..., None]*u; d = np.linalg.norm(across, axis=-1)+20*np.maximum(np.linalg.norm(g_, axis=-1)-.05, 0); wound = np.minimum(wound, d)          # measured around the shaft itself, so the hole follows its angle
        ang = np.arctan2(SS_-ws, x-wx); rag = 1+.30*np.sin(ang*4+wx*90)+.22*np.sin(ang*7+1); side_ = np.clip((g_@slant)/(d+.004)/(np.linalg.norm(slant)+.05), -1, 1)
        dents -= .0060*np.exp(-(d/.017)**2)*(1+.6*side_); dents += .0030*np.exp(-((d-.0070*rag)/.0017)**2)*(1-.55*side_)
        # blood: soaked ring then narrow runs following gravity down the plate
        nz = grid(x*70, SS_*70, wx*50, 5, 0); blood = np.maximum(blood, np.clip(1.6-d/(.0185*(1+2.2*nz)).clip(.004), 0, 1))
        for q in range(9):      # fine runs that wander, thin out and end in a bead
            x0 = wx+rng.uniform(-.013, .013); L = rng.uniform(.04, .17)*rng.random()**.5+.01; e = SS_-ws; wv = x0+np.sign(wx)*e*rng.uniform(-.05, .22)+.004*grid(SS_*38, SS_*0+q*3.3+wx*70, .5, 4, 0)*np.clip(e/.02, 0, 1)
            wd_ = (.0017*rng.uniform(.5, 1.2))*(1-.55*np.clip(e/L, 0, 1))*(1+.5*grid(SS_*110, SS_*0+q, 1.5, 3, 0))+.0011*np.exp(-((e-L)/.0035)**2)
            blood = np.maximum(blood, np.clip(1.4-np.abs(x-wv)/wd_, 0, 1)*(e > 0)*np.clip((L+.002-e)/.002, 0, 1))
    for _ in range(16):
        a, b, r, h = rng.uniform(.03, .38), rng.uniform(-.15, .15), rng.uniform(.008, .03), rng.uniform(.0005, .0022); dents -= h*np.exp(-(((SS_-a)**2+(x-b)**2)/r**2))
    dents += .0007*grid(x*22, SS_*22, 4.4, 3, 0)
    # plackart: the reinforcing lower plate, its upper edge rising to a point on the midline
    top = plackart_top(PH); e = SS_-top; k = np.clip(e/.0011+.5, 0, 1); dents += .0030*k*k*(3-2*k)+.0016*np.exp(-((e-.0035)/.0022)**2)-.0008*np.exp(-((e-.009)/.0014)**2)
    groove = np.exp(-((SS_-.030-.0)/.0022)**2)+np.exp(-((SS_-.404)/.002)**2); dents -= .0011*groove
    # decoration: brass at the neck, the arms and along the chevron; an engraved field between them
    U, V = coords(P); side = U.max(1, keepdims=True)-np.abs(U); neck = SS_+.005-.035*np.abs(np.sin(PH))**2*0
    trim = np.maximum.reduce([.0075-np.abs(e-.0088), .0085-neck, .0095-side, .0011-np.abs(e-.064)])
    field = np.minimum.reduce([-.0045-e, neck-.0165, side-.0170]); dents += .0011*np.exp(-(field/.0013)**2)+.0010*np.clip((trim+.0004)/.0012, 0, 1)
    k = np.clip((e-.064)/.0011+.5, 0, 1); dents += .0022*k*k*(3-2*k)          # a second overlapping plate below the first
    P = P+dents[..., None]*N_
    v, f, deco_ = deco(gridmesh(P), U, V, trim, field); return (v, f, deco_), blood.ravel(), wound.ravel()

def plackart_rivets():
    o = []
    for g in (-1.25, -.95, -.62, -.30, .30, .62, .95, 1.25):
        s = float(plackart_top(g))+.0088; p, n = chest_at(s, wid(np.array(s))*np.sign(g)*abs(np.sin(g))**.92); o.append(dome(p+n*.0042, n, .0040))
    return gild(join(o))
def lame(C, r, a0, a1, L, U, V, W, flare=0., n=26, m=8, th=.0011, edge=0., engraved=False):
    """curved steel strip: arc from a0..a1 (0 = along V) about axis W through C"""
    a = np.radians(np.linspace(a0, a1, n)); w = np.linspace(0, 1, m); o = []
    for q in (0, th):
        rr = (r+flare*w+q+.0009*np.exp(-((w-1)/.10)**2))[:, None]; o.append(C+(w*L)[:, None, None]*W+rr[..., None]*(np.sin(a)[None, :, None]*U+np.cos(a)[None, :, None]*V))
    P = np.concatenate([o[0], o[1][::-1]]); P = np.concatenate([P, P[:1]])
    if not edge: return gridmesh(P)
    q = np.concatenate([w, w[::-1], w[:1]])[:, None]*L; u, _ = coords(P); side = u.max(1, keepdims=True)-np.abs(u)        # brass along the free edge
    return deco(gridmesh(P), u, q+0*u, np.maximum(edge-(L-q), edge*.8-side), np.minimum(L-q-edge-.0012, side-edge-.002) if engraved else None)

def limb(P0, P1, r0, r1, up, n=22, m=30, bulge=.1, squash=.92, trim=None, orn=None):
    """tapered plate tube between joints with a front crease"""
    P0, P1 = map(np.asarray, (P0, P1)); W = P1-P0; L = np.linalg.norm(W); W = W/L; V = up-W*(up@W); V /= np.linalg.norm(V); U = np.cross(V, W); a = np.linspace(-np.pi, np.pi, 2*m); w = np.linspace(0, 1, n)
    r = (r0+(r1-r0)*w)*(1+bulge*np.sin(np.pi*w)); cre = .05*np.exp(-(a/.22)**2)
    lip = .0022*(np.exp(-(w/.025)**2)+np.exp(-((1-w)/.025)**2))
    P = P0+(w*L)[:, None, None]*W+((r+lip)[:, None]*(1+cre[None]))[..., None]*(np.sin(a)[None, :, None]*U*squash+np.cos(a)[None, :, None]*V)
    if trim is None: return gridmesh(P)
    q, g = np.meshgrid(w*L, a, indexing='ij'); return deco(gridmesh(P), *coords(P), trim(q, L-q, g), orn(q, L-q, g) if orn else None)      # distances from both ends, angle around


def torso_soft():
    s = np.linspace(-.10, .42, 90); ph = np.linspace(-np.pi, np.pi, 100, endpoint=False); PH, S_ = np.meshgrid(ph, s)
    a = np.interp(S_, [-.10, -.05, .0, .06, .2, .37, .45, .60], [.070, .078, .115, .160, .172, .140, .165, .165]); b = np.interp(S_, [-.10, -.05, .0, .06, .2, .37, .45, .6], [.070, .072, .078, .088, .112, .055, .070, .070])
    fold = .004*grid(PH*4, S_*26, 1.1, 4, 0); return gridmesh(body(S_, (a+fold)*np.sin(PH), (b+fold)*np.cos(PH)-.062-.12*np.clip(S_-.4, 0, 1)), True)
def collar():
    """mail standard around the throat"""
    def fn(u, v):
        a = (u-.5)*np.radians(250); s = -.080+.082*v-.02*np.sin(a)**2; q = v; return body(np.array(s), np.array((.074+.058*q**1.3)*np.sin(a)), np.array((.070+.040*q)*np.cos(a)-.052+.006*np.sin(a*5+1)*q))
    return mail(fn, 88, 19)

# ------------------------------------------------------------------------------------------- limbs, one bone at a time
X, Y, Z = np.eye(3)
def _strap(z, r, side, squash=.92):
    a = np.linspace(-np.pi, np.pi, 60); o = [tube(np.stack([(r+.002)*np.sin(a)*squash, (r+.002)*np.cos(a), 0*a+z+k], 1), .0042, 8, False) for k in (-.006, 0, .006)]
    b = side*.55; c = np.array([(r+.0065)*np.sin(b)*squash, (r+.0065)*np.cos(b), z]); t = np.array([np.cos(b), -np.sin(b), 0])
    return join(o), tube(np.array([c+t*i*.012+Z*j*.0145 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))]), .0016, 8)


def scales(at, rows, per_row, size, overlap=.62):
    """Overlapping leather feathers. `at(u, v)` gives a point and the outward normal; u runs around, v downwards."""
    a, b = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 11)); hw = size*.60*np.clip(1-b**3.2, 0, 1)**.62*(.80+.35*b); rng = np.random.default_rng(int(size*1e5)+rows); o = []
    for r in range(rows)[::-1]:
        for c in range(per_row):
            u, v = (c+.5*(r % 2)+rng.normal(0, .05))/per_row, r/rows; p, n = at(u, v); d = at(u, v+1e-3)[0]-p; d /= np.linalg.norm(d); t = np.cross(n, d); L = size*1.75*rng.uniform(.92, 1.08); tw = rng.normal(0, .07); t, d = t*np.cos(tw)+d*np.sin(tw), d*np.cos(tw)-t*np.sin(tw)
            h = .0022+.0065*b**1.5*rng.uniform(.6, 1.3)-.0050*a**2+.0014*np.exp(-(a/.10)**2)-.0006*np.abs(np.sin(b*16+np.abs(a)*5))
            o.append(gridmesh(p+(a*hw)[..., None]*t+(b*L)[..., None]*d+h[..., None]*n))
    return join(o)


def gorget():
    """Two standing plates around the throat above the breastplate."""
    o = []
    for k, (s0, s1, r0, r1, lift) in enumerate(((-.060, -.012, .078, .098, .0), (-.030, .016, .096, .113, .003))):
        a, q = np.meshgrid(np.radians(np.linspace(-118, 118, 130)), np.linspace(0, 1, 26)); r = r0+(r1-r0)*q**1.3+lift; sag = .016*np.cos(a/1.3)**4*q
        P = body(s0+(s1-s0)*q+sag, r*np.sin(a), r*.86*np.cos(a)-.052+.010*q); U, V = coords(P); o.append(deco(gridmesh(P), U, V, np.maximum(.0045-V, .0050-(V.max(0)-V)), np.minimum(V-.0065, V.max(0)-V-.0070) if k else None))
        o.append(gild(tube(P[0], .0021, 8)))
    return join(o)


def fauld(i):
    """One of four waist lames, relative to the spine pivot; each dips to a point at the front and is edged in brass."""
    s0 = .392+i*.030; a = .160+i*.0085; b = .092+i*.006; ph = np.radians(np.linspace(-100, 100, 160)); P = []; dip = .020*np.exp(-np.abs(ph)/.45)
    for q in np.linspace(0, 1, 16): P.append(body(s0+q*(.042+dip), (a+.006*q)*np.sin(ph), (b+.007*q+.0016*(q > .93))*np.sign(np.cos(ph))*np.abs(np.cos(ph))**.8-.056+.006*np.exp(-(ph/.10)**2)))
    P = np.array(P)+R.NOTCH; U, V = coords(P); o = [deco(gridmesh(P), U, V, .0060-(V.max(0)-V))]
    for g in (-60, -38, 38, 60): j = int((g+100)/200*159); o.append(gild(dome(P[14, j], np.cross(P[14, j+1]-P[14, j], P[15, j]-P[13, j]), .0030)))
    return join(o)


def mail_skirt():
    def fn(u, v): a = (u-.5)*np.radians(200); return np.array([(.168+.016*v)*np.sin(a), (.098+.012*v)*np.sign(np.cos(a))*np.abs(np.cos(a))**.8-.004+.006*np.sin(a*11)*v, .022-.125*v])
    return mail(fn, 84, 18, .0050, .0008)


def hip_scales(side):
    def at(u, v): a = side*np.radians(48+72*u); n = np.array([np.sin(a), np.cos(a), .12]); return np.array([(.182+.020*v)*np.sin(a), (.112+.014*v)*np.cos(a)-.004, .020-.120*v]), n/np.linalg.norm(n)
    return scales(at, 4, 6, .026)


def clasp():
    """Brass clasp at the waist, from which two crimson strips hang."""
    a, q = np.meshgrid(np.linspace(0, 2*np.pi, 60, endpoint=False), np.linspace(0, 1, 14)); r = q*(1/(np.abs(np.cos(a))/.030+np.abs(np.sin(a))/.040)); h = .118+.010*(1-q**2)+.004*np.exp(-((q-.86)/.05)**2)
    m = gridmesh(np.stack([r*np.cos(a), h, r*np.sin(a)-.022], -1), True); return m[0], m[1], np.concatenate([np.ones((len(m[0]), 1)), (.005*(.80-q)).reshape(-1, 1)*4, m[0][:, [0]], m[0][:, [2]]], 1)


def pelvis_cloth():
    a = np.linspace(0, 2*np.pi, 60, endpoint=False); return gridmesh(np.array([[[r*np.cos(q), .62*r*np.sin(q)-.012, z] for q in a] for z, r in ((.15, .135), (.08, .148), (0, .160), (-.07, .150), (-.10, .10), (-.105, .001))]), True)


def tasset(side):
    """Thigh plate hanging from the waist: engraved brass head with a point, burnished field, rolled brass rim."""
    g = np.linspace(-1, 1, 90); rows = np.linspace(0, 1, 90); P = []; HW = []
    for q in rows:
        hw = .078*(1-.58*np.clip((q-.55)/.45, 0, 1)**2.0)*(1-.08*q); HW.append(hw); P.append(np.stack([g*hw+side*.006*q, .012*np.sin(np.pi*q)-.030*g**2+.008*np.exp(-(g/.05)**2)+.0025*(np.abs(g) > .95), 0*g-.225*q], 1))
    P = np.array(P); q, G_ = np.meshgrid(rows, np.abs(g), indexing='ij'); edge = np.minimum.reduce([(1-G_)*np.array(HW)[:, None], (1-q)*.225, q*.225+.004]); head = (.27+.20*(1-G_)**1.5-.05*np.sin(np.pi*G_)-q)*.225
    P[..., 1] += .0016*np.clip(head/.0015, 0, 1); ring = np.linspace(0, 2*np.pi, 26)
    return join([deco(gridmesh(P), *coords(P), np.maximum(.0050-edge, head), np.minimum(head-.0040, edge-.0085))]+[gild(tube(c, .0025, 8)) for c in (P[:, 0], P[:, -1], P[-1])]+[gild(dome(P[7, k], Y, .0036)) for k in (14, 74)]
                +[tube(np.stack([.0095*np.cos(ring), 0*ring+P[30, 45, 1]+.006, P[30, 45, 2]-.006+.0095*np.sin(ring)], 1), .0018, 8)])


def thigh(side):
    L = R.THIGH; steel = [limb(-Z*L*.17, -Z*L*.87, .088, .066, Y, 90, 70, .07, trim=lambda p, q, a: np.maximum(.0070-q+.020*np.exp(-np.abs(a)/.35), .0060-p), orn=None)]; a, b = _strap(-.62*L, .0805, side)
    for k in np.linspace(-1.1, 1.1, 7): steel.append(gild(dome(np.array([.0675*.92*np.sin(k), .0675*np.cos(k), -.862*L]), np.array([np.sin(k), np.cos(k), 0]), .0030)))
    return dict(limb=join(steel+[gild(b)]), leather=a, cloth=tube(np.array([[0, 0, .04], [0, 0, -.1], [0, .002, -L*.5], [0, 0, -L-.01]]), [.074, .077, .066, .054], 40))


def knee(side):
    """Poleyn: engraved cop under a pointed brass brow, a fan-shaped side wing, and edged lames above and below."""
    e = np.linspace(.02, 1.66, 70); a = np.linspace(0, 2*np.pi, 110, endpoint=False); q, b = np.meshgrid(e, a, indexing='ij'); x, z = .067*np.sin(q)*np.cos(b), .073*np.sin(q)*np.sin(b)
    y = -.004+.078*np.cos(q)+.008*np.exp(-np.abs(x)/.007)*np.cos(q); rim = (1.66-q)*.068; brow = z-(.022+.030*np.exp(-np.abs(x)/.020)*0+.45*np.abs(x)-.016*np.exp(-(x/.018)**2)); y = y+.0018*np.clip(brow/.0015, 0, 1)
    P = np.stack([x, y, z], -1); m = gridmesh(P, True); cop = deco(m, x, z, np.maximum(.0060-rim, .0075-np.abs(brow-.0075)), np.minimum(rim-.0085, -brow-.0030))
    w = np.linspace(0, 2*np.pi, 90, endpoint=False); r, t = np.meshgrid(np.linspace(.02, 1, 24), w, indexing='ij'); W = np.stack([side*(.0650+.013*np.sin(np.pi*r)), .004+r*.050*np.cos(t)-.016*r, r*(.054-.016*np.cos(2*t))*np.sin(t)*(1+.05*np.cos(9*t)*r)], -1); wing = deco(gridmesh(W, True), W[..., 1], W[..., 2], .0055-(1-r)*.050, (1-r)*.050-.0080)
    o = [cop, wing, gild(dome(np.array([side*.0690, -.002, 0]), side*X, .0066))]+[lame(sg*Z*.030, .0705, -112, 112, .042, sg*X, Y, sg*Z, -.004, 80, 14, edge=.0050) for sg in (1, -1)]
    return dict(limb=join(o), cloth=tube(np.array([[0, -.004, .05], [0, -.004, 0], [0, -.004, -.05]]), [.058, .057, .056], 30))


def shin(side):
    """Greave with a brass-framed shield below the knee, engraved inside."""
    L = R.SHIN; shield = lambda p, q, a: (.052+.085*np.clip(1-np.abs(a)/1.15, 0, 1)-p)*(np.abs(a) < 2)-.2*(np.abs(a) >= 2)
    o = [limb(-Z*L*.13, -Z*L*.96, .058, .042, Y, 110, 70, .17, trim=lambda p, q, a: np.maximum.reduce([.0045-np.abs(shield(p, q, a)-.0045), .0045-p, .0085-q]), orn=lambda p, q, a: np.minimum(shield(p, q, a)-.0120, p-.0070))]; a, b = _strap(-.62*L, .0600, side); o.append(gild(b))
    return dict(limb=join(o), leather=a, cloth=tube(np.array([[0, 0, .01], [0, -.012, -L*.35], [0, 0, -L]]), [.052, .054, .036], 30))


def foot(side):
    """Sabaton: engraved lames between a brass ankle band and a pointed brass toe. Origin at the ankle."""
    o = []; h = R.ANKLE_HEIGHT; ys = np.linspace(-.012, .150, 8); k = np.linspace(-1, 1, 70)
    for i, y in enumerate(ys):
        P = []
        for q in np.linspace(0, 1, 12):
            v = np.clip((y+q*.030+.012)/.20, 0, 1); hw = .043+.007*np.sin(np.pi*min(1, v*1.1))-.014*v**4; top = .010-.062*v**.8+.0018*(q > .9); P.append(np.stack([hw*np.sin(k*np.pi/2), 0*k+y+q*.030+.006*np.exp(-np.abs(k)/.2)*q, -h+.012+(top+h-.012)*np.cos(k*np.pi/2)**.75+.005*np.exp(-np.abs(k)/.06)], 1))
        P = np.array(P); U, V = coords(P); end = V.max(0)-V; m = gridmesh(P); o.append(gild(m) if i == 0 else deco(m, U, V, .0032-end, np.minimum(end-.0050, V-.001)))
        for s_ in (-1, 1): p = P[8][35+s_*22]; o.append(gild(dome(p, np.array([s_*.7, 0, .7]), .0026)))
    e = np.linspace(0, np.pi/2, 20); o.append(gild(gridmesh(np.array([[[(.040*np.cos(q)**.8+1e-4)*np.sin(u*np.pi/2)*(1-.35*np.sin(q)), .176+.052*np.sin(q), -h+.012+(.030+.006*np.exp(-abs(u)/.08))*np.cos(q)**.7*max(np.cos(u*np.pi/2), 0)**.75] for u in k] for q in e]))))
    sole = tube(np.array([[0, -.060, -h+.024], [0, 0, -h+.030], [0, .10, -h+.024], [0, .195, -h+.018]]), [.030, .034, .036, .018], 24)
    return dict(limb=join(o), leather=sole, cloth=tube(np.array([[0, 0, .03], [0, -.004, -.02], [0, -.01, -.055]]), [.040, .040, .036], 24))


def shoulder(side):
    """Pauldron: engraved cop with a brass crest band and a rolled, flared brass rim. Shares the motion of chest and arm."""
    e = np.linspace(.05, 1.70, 90); a = np.linspace(0, 2*np.pi, 170, endpoint=False); q, b = np.meshgrid(e, a, indexing='ij'); ax = R.unit([side*.55, .22, .80]); u = R.unit(np.cross(ax, Y)); v = np.cross(ax, u); rim = (1.70-q)*.077; band = np.sin(q)*np.cos(b)*.077
    r = .077+.0055*np.exp(-(rim/.010)**2)+.0016*np.clip((.0070-np.abs(band))/.0012, 0, 1)+.0010*np.exp(-((rim-.0135)/.0012)**2)
    P = r[..., None]*(np.sin(q)[..., None]*(np.cos(b)[..., None]*u+np.sin(b)[..., None]*v)+np.cos(q)[..., None]*ax); o = [deco(gridmesh(P, True), band, np.sin(q)*np.sin(b)*.077, np.maximum(.0110-rim, .0070-np.abs(band)), np.minimum(rim-.0145, np.abs(band)-.0085)), gild(tube(np.concatenate([P[-1], P[-1][:2]]), .0026, 8))]
    for k in (22, 40, 58, 70):
        for c in (42, 127): p = P[k, c]; o.append(gild(dome(p, p, .0034)))
    return join(o)


def upper_arm(side):
    """Engraved lames, then leather feathers down to the elbow."""
    L = R.UPPER_ARM; V = R.unit([side*.7, .7, 0]); U = np.cross(V, -Z); o = [lame(-Z*(.018+.030*i), .0775-.0050*i, -128, 128, .042, U, V, -Z, .0025, 110, 16, edge=.0052, engraved=True) for i in range(1, 4)]
    def at(u, v): a = 2*np.pi*u; n = np.array([np.sin(a), np.cos(a), 0]); return n*(.0565-.006*v)+np.array([0, 0, -.118-.140*v]), n
    return dict(limb=join(o), scale=scales(at, 6, 11, .024), cloth=tube(np.array([[0, 0, .02], [0, 0, -L*.5], [0, 0, -L]]), [.056, .050, .044], 30))


def elbow(side):
    """Couter: Y points into the bend, so the cop sits at -Y, ridged and engraved with a brass rim."""
    e = np.linspace(.03, 1.62, 50); a = np.linspace(0, 2*np.pi, 90, endpoint=False); q, b = np.meshgrid(e, a, indexing='ij'); x, z = .053*np.sin(q)*np.cos(b), .058*np.sin(q)*np.sin(b); rim = (1.62-q)*.054
    P = np.stack([x, .002-.064*np.cos(q)-.006*np.exp(-np.abs(z)/.006)*np.cos(q), z], -1); cop = deco(gridmesh(P, True), x, z, .0070-rim, rim-.0095)
    return dict(limb=join([cop]+[lame(sg*Z*.022, .0545, -105, 105, .034, sg*-X, -Y, sg*Z, -.003, 60, 12, edge=.0040) for sg in (1, -1)]), cloth=tube(np.array([[0, 0, .045], [0, 0, 0], [0, 0, -.045]]), [.046, .046, .044], 24))


def forearm(side):
    """Vambrace. Y runs from elbow to wrist, Z is the back of the arm: flared engraved collar, brass borders, a spearhead of brass down the back."""
    L = R.FOREARM; collar = lambda p, a: .030+.040*np.clip(1-np.abs(a)/.55, 0, 1)-p
    o = [limb(Y*L*.12, Y*L*.80, .049, .035, Z, 100, 70, .07, trim=lambda p, q, a: np.maximum.reduce([.0060-p, .0032-np.abs(collar(p, a)), .0065-q]), orn=lambda p, q, a: np.minimum(p-.0085, collar(p, a)-.0055)), gild(tube(np.array([[.0505*.92*np.sin(q), L*.12, .0505*np.cos(q)] for q in np.linspace(-np.pi, np.pi, 60)]), .0024, 8, False))]; a = np.linspace(-np.pi, np.pi, 60)
    st = join([tube(np.stack([.0465*np.sin(a)*.92, 0*a+L*.34+k, .0465*np.cos(a)], 1), .0026, 8, False) for k in (-.004, 0, .004)])
    return dict(limb=join(o), leather=st, cloth=tube(np.array([[0, -.01, 0], [0, L*.5, 0], [0, L, 0]]), [.043, .038, .028], 24))


def mirror(mesh):
    """Left-hand copy of a right-hand part."""
    return (mesh[0]*[-1, 1, 1], mesh[1][:, ::-1])+tuple(mesh[2:])


# --- gauntlet, right hand. wrist at origin, fingers +Y, back of hand +Z, thumb -X
def finger(ls, r):
    """per joint: (leather, steel) in the joint's own space, +Y along the bone"""
    X, Z, Y = np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, 1., 0]); out = []
    for i, L in enumerate(ls):
        k = 1-.09*i; rr = r*k; c = np.stack([np.zeros(7), np.linspace(-.002, L+(.003 if i == 2 else .002), 7), np.zeros(7)], 1); rad = rr*np.array([.88, .97, 1, .97, .98, .98, .80 if i < 2 else .55]); lea = tube(c, rad, 18); st = []
        n = 3 if i == 0 else 2
        for j in range(n): st.append(lame(np.array([0, L*(j/n)-.001, .0004]), rr+.0011+.0007*(n-j)/n, -98, 98, L/n+.0055, X, Z, Y, -.0005, 24, 6, .0009, edge=.0010 if j == n-1 else 0.))
        st.append(gild(dome(np.array([0, L*.5, rr+.0026]), Z, .0016)))
        if i < 2: # knuckle cop
            e = np.linspace(.05, 1.5, 9); a = np.linspace(0, 2*np.pi, 18, endpoint=False); st.append(gridmesh(np.array([[np.array([0, L, .0004])+(rr+.0028)*np.array([np.sin(q)*np.cos(b), np.sin(q)*np.sin(b)*.72, np.cos(q)*1.06]) for b in a] for q in e]), True))
        if i == 2: e = np.linspace(.05, 1.25, 9); a = np.linspace(0, 2*np.pi, 18, endpoint=False); st.append(gridmesh(np.array([[np.array([0, L*.62, -.0004])+np.array([(rr+.0016)*np.sin(q)*np.cos(b), .012*np.sin(q)*np.sin(b), (rr+.0018)*np.cos(q)]) for b in a] for q in e]), True))
        out.append((lea, join(st)))
    return out
def hand_base():
    X, Y, Z = np.eye(3); steel, lea = [], []
    e = np.linspace(-np.pi/2, np.pi/2, 26); a = np.linspace(0, 2*np.pi, 48, endpoint=False); sp = lambda v, p: np.sign(v)*np.abs(v)**p
    lea.append(gridmesh(np.array([[np.array([.041*sp(np.cos(q), .45)*sp(np.cos(b), .7)*(1-.10*(q < 0)), .050+.054*sp(np.sin(q), .6), -.001+.0165*sp(np.cos(q), .5)*sp(np.sin(b), .8)]) for b in a] for q in e]), True))
    lea.append(tube(np.array([[-.022, .012, -.006], [-.036, .034, -.008], [-.046, .052, -.010]]), [.017, .0165, .012], 18))
    lea.append(tube(np.array([[0, .02, 0], [0, -.015, 0], [0, -.05, 0]]), [.027, .028, .027], 24))
    n = 5
    for i in range(n):       # metacarpal lames, arched across the back of the hand
        g = np.linspace(-1, 1, 44); y0 = .004+i*.0165; hw = .0405+.0016*i; prof = [(0, 0), (.25, .0007), (.5, .0014), (.75, .0021), (.90, .0028), (.96, .0036), (1., .0034), (1.015, .0024), (.99, .0006)]
        P = np.array([[np.array([(hw+dz*.6)*q, y0+k*.0235+.0035*(1-q*q), .0208+dz-.0150*np.abs(q)**2.6]) for q in g] for k, dz in prof]); U, V = coords(P); steel.append(deco(gridmesh(P), U, V, V-.0205, np.minimum(.0185-V, V-.004) if i in (1, 3) else None)); steel += [gild(dome(P[2, 4], [-1, 0, 1.0], .0024)), gild(dome(P[2, -5], [1, 0, 1.0], .0024))]
    g = np.linspace(-1, 1, 120); prof = [(0, 0, .2), (.2, .0004, .6), (.4, .0008, .9), (.6, .0010, 1.), (.8, .0008, .85), (.93, .0014, .5), (1., .0012, .35), (1.02, -.0004, .2)]      # knuckle plate, embossed gadlings
    steel.append(gridmesh(np.array([[np.array([.0450*q, .0865+k*.0175+.0045*(1-q*q), .0205+dz+.0088*e*np.abs(np.cos(q*np.pi*2-0))**2.0*(np.abs(q) < .97)-.0150*np.abs(q)**2.8-.0035*k]) for q in g] for k, dz, e in prof])))
    return join(lea), join(steel)


def cuff():
    """Flared gauntlet cuff, in the frame that shares the bend of the wrist."""
    steel = []
    y = np.linspace(.012, -.135, 40); r = np.interp(y, [-.135, -.06, -.012, .012], [.058, .044, .0335, .0335]); a = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    P = np.array([[np.array([rr*1.04*np.sin(b), yy-.010*np.exp(-(b/.35)**2)*(yy < -.06), rr*.86*np.cos(b)*(1+.05*np.exp(-(b/.15)**2))]) for b in a] for yy, rr in zip(y, r)]); U, V = coords(P); end = V.max(0)-V
    steel.append(deco(gridmesh(P, True), U, V, np.maximum(.0240-end, .0030-np.abs(V-.024)), np.minimum(end-.0045, .0200-end)))      # broad engraved brass band at the flare
    ring = lambda i, t: gild(tube(np.concatenate([P[i], P[i][:2]]), t, 8)); steel += [ring(-1, .0030)]
    for b in range(6, 72, 12): steel.append(gild(dome(P[30, b], P[30, b]-[0, P[30, b][1], 0], .0028)))
    return join(steel)
