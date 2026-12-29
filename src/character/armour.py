"""Plate, mail, cloth and gauntlet geometry, built per bone. Every part lives in its joint's own space (see rigging.py), so
plates ride on the skeleton and joints articulate. Only surfaces his own eyes can reach are modelled: no helmet, face or back.

Chest space: origin at the hollow of the throat, +X right, +Y forward, +Z up. `s` runs down the chest, `x` across, `n` outward."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from character import rigging as R
from character.arrows import WOUNDS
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
    """Signed free distance from points in chest space to the breastplate: negative means inside it."""
    tree, P, N = _chest_tree(); d, i = tree.query(q); return np.where(d < .09, ((q-P[i])*N[i]).sum(1), d)


def breastplate(nu=900, nv=800):
    s = np.linspace(-.005, .425, nv); ph = np.radians(np.linspace(-108, 108, nu)); PH, SS_ = np.meshgrid(ph, s); x, n = chest(SS_, PH)
    # neck opening scooped, arm openings cut back
    P = body(SS_, x, n); lift = .035*np.clip(1-SS_/.10, 0, 1)**2*np.abs(np.sin(PH))**2; P = P-lift[..., None]*DN
    blood = np.zeros(P.shape[:2]); wound = np.full(P.shape[:2], 9.)
    N_ = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N_ /= np.linalg.norm(N_, axis=-1, keepdims=True); N_ *= np.sign((N_@NN).mean())
    dents = np.zeros(P.shape[:2]); rng = np.random.default_rng(3)
    for (ws, wx), _, _ in WOUNDS:
        p, nn = chest_at(ws, wx); d = np.linalg.norm(P-p, axis=-1); wound = np.minimum(wound, d)
        ang = np.arctan2(SS_-ws, x-wx); rag = 1+.35*np.sin(ang*3+wx*90)+.2*np.sin(ang*7+1)
        dents -= .0085*np.exp(-(d/.019)**2); dents += .0034*np.exp(-((d-.0075*rag)/.0022)**2)
        # blood: soaked ring then narrow runs following gravity down the plate
        nz = grid(x*70, SS_*70, wx*50, 5, 0); blood = np.maximum(blood, np.clip(1.6-d/(.0135*(1+2.2*nz)).clip(.004), 0, 1))
        for q in range(9):      # fine runs that wander, thin out and end in a bead
            x0 = wx+rng.uniform(-.013, .013); L = rng.uniform(.02, .13)*rng.random()**.5+.01; e = SS_-ws; wv = x0+np.sign(wx)*e*rng.uniform(-.05, .22)+.004*grid(SS_*38, SS_*0+q*3.3+wx*70, .5, 4, 0)*np.clip(e/.02, 0, 1)
            wd_ = (.0017*rng.uniform(.5, 1.2))*(1-.55*np.clip(e/L, 0, 1))*(1+.5*grid(SS_*110, SS_*0+q, 1.5, 3, 0))+.0011*np.exp(-((e-L)/.0035)**2)
            blood = np.maximum(blood, np.clip(1.4-np.abs(x-wv)/wd_, 0, 1)*(e > 0)*np.clip((L+.002-e)/.002, 0, 1))
    for _ in range(16):
        a, b, r, h = rng.uniform(.03, .38), rng.uniform(-.15, .15), rng.uniform(.008, .03), rng.uniform(.0005, .0022); dents -= h*np.exp(-(((SS_-a)**2+(x-b)**2)/r**2))
    dents += .0007*grid(x*22, SS_*22, 4.4, 3, 0)
    # plackart: the reinforcing lower plate, its upper edge rising to a point on the midline
    top = .150+.105*np.abs(np.sin(PH))**.75; e = SS_-top; k = np.clip(e/.0011+.5, 0, 1); dents += .0030*k*k*(3-2*k)+.0016*np.exp(-((e-.0035)/.0022)**2)-.0008*np.exp(-((e-.009)/.0014)**2)
    groove = np.exp(-((SS_-.030-.0)/.0022)**2)+np.exp(-((SS_-.404)/.002)**2); dents -= .0011*groove
    P = P+dents[..., None]*N_
    v, f = gridmesh(P); return v, f, blood.ravel(), wound.ravel()

def plackart_rivets():
    o = []
    for g in (-1.25, -.95, -.62, -.30, .30, .62, .95, 1.25):
        s = .150+.105*abs(np.sin(g))**.75+.019; p, n = chest_at(s, wid(np.array(s))*np.sign(g)*abs(np.sin(g))**.92); o.append(dome(p+n*.0026, n, .0042))
    return join(o)
def lame(C, r, a0, a1, L, U, V, W, flare=0., n=26, m=8, th=.0011):
    """curved steel strip: arc from a0..a1 (0 = along V) about axis W through C"""
    a = np.radians(np.linspace(a0, a1, n)); w = np.linspace(0, 1, m); o = []
    for q in (0, th):
        rr = (r+flare*w+q+.0009*np.exp(-((w-1)/.10)**2))[:, None]; o.append(C+(w*L)[:, None, None]*W+rr[..., None]*(np.sin(a)[None, :, None]*U+np.cos(a)[None, :, None]*V))
    P = np.concatenate([o[0], o[1][::-1]]); P = np.concatenate([P, P[:1]]); return gridmesh(P)

def limb(P0, P1, r0, r1, up, n=22, m=30, bulge=.1, squash=.92):
    """tapered plate tube between joints with a front crease"""
    P0, P1 = map(np.asarray, (P0, P1)); W = P1-P0; L = np.linalg.norm(W); W = W/L; V = up-W*(up@W); V /= np.linalg.norm(V); U = np.cross(V, W); a = np.linspace(-np.pi, np.pi, 2*m); w = np.linspace(0, 1, n)
    r = (r0+(r1-r0)*w)*(1+bulge*np.sin(np.pi*w)); cre = .05*np.exp(-(a/.22)**2)
    lip = .0022*(np.exp(-(w/.025)**2)+np.exp(-((1-w)/.025)**2))
    return gridmesh(P0+(w*L)[:, None, None]*W+((r+lip)[:, None]*(1+cre[None]))[..., None]*(np.sin(a)[None, :, None]*U*squash+np.cos(a)[None, :, None]*V))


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


def fauld(i):
    """One of four waist lames, relative to the spine pivot."""
    s0 = .392+i*.030; a = .160+i*.0085; b = .092+i*.006; ph = np.radians(np.linspace(-100, 100, 120)); P = []
    for q in np.linspace(0, 1, 12): P.append(body(s0+q*.042+0*ph, (a+.006*q)*np.sin(ph), (b+.007*q+.0016*(q > .93))*np.sign(np.cos(ph))*np.abs(np.cos(ph))**.8-.056))
    P = np.array(P)+R.NOTCH; o = [gridmesh(P)]
    for g in (-60, -38, 38, 60): j = int((g+100)/200*119); o.append(dome(P[8, j], np.cross(P[8, j+1]-P[8, j], P[9, j]-P[7, j]), .0034))
    return join(o)


def mail_skirt():
    def fn(u, v): a = (u-.5)*np.radians(200); return np.array([(.168+.016*v)*np.sin(a), (.098+.012*v)*np.sign(np.cos(a))*np.abs(np.cos(a))**.8-.004+.006*np.sin(a*11)*v, .022-.125*v])
    return mail(fn, 84, 18, .0050, .0008)


def pelvis_cloth():
    a = np.linspace(0, 2*np.pi, 60, endpoint=False); return gridmesh(np.array([[[r*np.cos(q), .62*r*np.sin(q)-.012, z] for q in a] for z, r in ((.15, .135), (.08, .148), (0, .160), (-.07, .150), (-.10, .10), (-.105, .001))]), True)


def tasset(side):
    """Thigh plate hanging from the last waist lame: ridged, rounded at the foot, with rolled edges."""
    g = np.linspace(-1, 1, 60); P = []
    for q in np.linspace(0, 1, 60):
        hw = .076*(1-.52*np.clip((q-.60)/.40, 0, 1)**2.2)*(1-.08*q); P.append(np.stack([g*hw+side*.006*q, .012*np.sin(np.pi*q)-.030*g**2+.006*np.exp(-(g/.06)**2)+.0025*(np.abs(g) > .95)-.0016*np.exp(-((q-.10)/.012)**2), 0*g-.215*q], 1))
    P = np.array(P); return join([gridmesh(P)]+[tube(c, .0024, 8) for c in (P[:, 0], P[:, -1], P[-1])]+[dome(P[5, k], Y, .0036) for k in (8, 30, 51)])


def thigh(side):
    L = R.THIGH; steel = [limb(-Z*L*.17, -Z*L*.87, .088, .066, Y, 40, 48, .07)]; st = []
    for z, r in ((-.60*L, .0815), (-.79*L, .0735)): a, b = _strap(z, r, side); st.append(a); steel.append(b)
    for k in np.linspace(-1.1, 1.1, 7): steel.append(dome(np.array([.0665*.92*np.sin(k), .0665*np.cos(k), -.855*L]), np.array([np.sin(k), np.cos(k), 0]), .0030))
    return dict(limb=join(steel), leather=join(st), cloth=tube(np.array([[0, 0, .04], [0, 0, -.1], [0, .002, -L*.5], [0, 0, -L-.01]]), [.074, .077, .066, .054], 40))


def knee(side):
    """Poleyn: domed cop with a side wing and a lame above and below. Y points out of the kneecap."""
    e = np.linspace(.02, 1.62, 44); a = np.linspace(0, 2*np.pi, 80, endpoint=False)
    dome_ = gridmesh(np.array([[[.066*np.sin(q)*np.cos(b), -.004+.074*np.cos(q)+.0045*np.exp(-(np.cos(b)*np.sin(q)/.10)**2)*np.cos(q), .070*np.sin(q)*np.sin(b)] for b in a] for q in e]), True)
    w = np.linspace(0, 2*np.pi, 60, endpoint=False); wing = gridmesh(np.array([[[side*(.0640+.011*np.sin(np.pi*r)), .004+r*.044*np.cos(q)-.016*r, r*(.050-.012*np.cos(2*q))*np.sin(q)] for q in w] for r in np.linspace(.02, 1, 12)]), True)
    o = [dome_, wing, dome(np.array([side*.0665, -.002, 0]), side*X, .0060)]+[lame(sg*Z*.030, .0705, -112, 112, .042, sg*X, Y, sg*Z, -.004, 56, 10) for sg in (1, -1)]
    return dict(limb=join(o), cloth=tube(np.array([[0, -.004, .05], [0, -.004, 0], [0, -.004, -.05]]), [.058, .057, .056], 30))


def shin(side):
    L = R.SHIN; o = [limb(-Z*L*.13, -Z*L*.96, .058, .042, Y, 44, 48, .17)]; a, b = _strap(-.40*L, .0665, side); o.append(b)
    return dict(limb=join(o), leather=a, cloth=tube(np.array([[0, 0, .01], [0, -.012, -L*.35], [0, 0, -L]]), [.054, .056, .038], 30))


def foot(side):
    """Sabaton: overlapping lames to a rounded toe over a leather shoe. Origin at the ankle."""
    o = []; h = R.ANKLE_HEIGHT; ys = np.linspace(-.012, .150, 8); k = np.linspace(-1, 1, 44)
    for i, y in enumerate(ys):
        P = []
        for q in np.linspace(0, 1, 7):
            v = np.clip((y+q*.030+.012)/.20, 0, 1); hw = .043+.007*np.sin(np.pi*min(1, v*1.1))-.014*v**4; top = .010-.062*v**.8+.0018*(q > .9)-.0012*i*0; P.append(np.stack([hw*np.sin(k*np.pi/2), 0*k+y+q*.030, -h+.012+(top+h-.012)*np.cos(k*np.pi/2)**.75+.003*np.exp(-(k/.08)**2)], 1))
        o.append(gridmesh(np.array(P)))
        for s_ in (-1, 1): p = P[4][22+s_*14]; o.append(dome(p, np.array([s_*.7, 0, .7]), .0026))
    e = np.linspace(0, np.pi/2, 16); o.append(gridmesh(np.array([[[(.040*np.cos(q)**.8+1e-4)*np.sin(u*np.pi/2), .176+.034*np.sin(q), -h+.012+.030*np.cos(q)**.7*max(np.cos(u*np.pi/2), 0)**.75] for u in k] for q in e])))
    sole = tube(np.array([[0, -.060, -h+.024], [0, 0, -h+.030], [0, .10, -h+.024], [0, .195, -h+.018]]), [.030, .034, .036, .018], 24)
    return dict(limb=join(o), leather=sole, cloth=tube(np.array([[0, 0, .03], [0, -.004, -.02], [0, -.01, -.055]]), [.040, .040, .036], 24))


def shoulder(side):
    """Pauldron: shoulder cop with lames running down the upper arm. Shares the motion of chest and arm."""
    e = np.linspace(.05, 1.72, 34); a = np.linspace(0, 2*np.pi, 72, endpoint=False); ax = R.unit([side*.55, .22, .80]); u = R.unit(np.cross(ax, Y)); v = np.cross(ax, u)
    return join([gridmesh(np.array([[.077*(np.sin(q)*(np.cos(b)*u+np.sin(b)*v)+np.cos(q)*ax) for b in a] for q in e]), True)])


def upper_arm(side):
    L = R.UPPER_ARM; o = [lame(-Z*(.018+.030*i), .0765-.0052*i, -128, 128, .042, -X, R.unit([side*.7, .7, 0]), -Z, .001, 60, 9) for i in range(4)]+[limb(-Z*L*.42, -Z*L*.90, .056, .050, Y, 30, 44, .05)]
    o = [o[0]]+[lame(-Z*(.018+.030*i), .0765-.0052*i, -128, 128, .042, np.cross(R.unit([side*.7, .7, 0]), -Z), R.unit([side*.7, .7, 0]), -Z, .001, 60, 9) for i in range(1, 4)]+[o[-1]]
    return dict(limb=join(o[1:]), cloth=tube(np.array([[0, 0, .02], [0, 0, -L*.5], [0, 0, -L]]), [.058, .052, .046], 30))


def elbow(side):
    """Couter: Y points into the bend, so the cop sits at -Y with a small fan at the side."""
    e = np.linspace(.03, 1.60, 34); a = np.linspace(0, 2*np.pi, 64, endpoint=False)
    cop = gridmesh(np.array([[[.052*np.sin(q)*np.cos(b), .002-.062*np.cos(q), .056*np.sin(q)*np.sin(b)] for b in a] for q in e]), True)
    return dict(limb=join([cop]+[lame(sg*Z*.022, .0545, -105, 105, .034, sg*-X, -Y, sg*Z, -.003, 48, 8) for sg in (1, -1)]), cloth=tube(np.array([[0, 0, .045], [0, 0, 0], [0, 0, -.045]]), [.046, .046, .044], 24))


def forearm(side):
    """Vambrace. Y runs from elbow to wrist, Z is the back of the arm."""
    L = R.FOREARM; o = [limb(Y*L*.14, Y*L*.80, .047, .035, Z, 34, 48, .07)]; a = np.linspace(-np.pi, np.pi, 60)
    st = join([tube(np.stack([.0475*np.sin(a)*.92, 0*a+L*.52+k, .0475*np.cos(a)], 1), .0036, 8, False) for k in (-.005, 0, .005)])
    return dict(limb=join(o), leather=st, cloth=tube(np.array([[0, -.01, 0], [0, L*.5, 0], [0, L, 0]]), [.043, .038, .028], 24))


def mirror(mesh):
    """Left-hand copy of a right-hand part."""
    v, f = mesh; return v*[-1, 1, 1], f[:, ::-1]


# --- gauntlet, right hand. wrist at origin, fingers +Y, back of hand +Z, thumb -X
def finger(ls, r):
    """per joint: (leather, steel) in the joint's own space, +Y along the bone"""
    X, Z, Y = np.array([1., 0, 0]), np.array([0, 0, 1.]), np.array([0, 1., 0]); out = []
    for i, L in enumerate(ls):
        k = 1-.09*i; rr = r*k; c = np.stack([np.zeros(7), np.linspace(-.002, L+(.003 if i == 2 else .002), 7), np.zeros(7)], 1); rad = rr*np.array([.88, .97, 1, .97, .98, .98, .80 if i < 2 else .55]); lea = tube(c, rad, 18); st = []
        n = 3 if i == 0 else 2
        for j in range(n): st.append(lame(np.array([0, L*(j/n)-.001, .0004]), rr+.0011+.0007*(n-j)/n, -98, 98, L/n+.0055, X, Z, Y, -.0005, 24, 6, .0009))
        st.append(dome(np.array([0, L*.5, rr+.0026]), Z, .0015))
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
        P = np.array([[np.array([(hw+dz*.6)*q, y0+k*.0235+.0035*(1-q*q), .0208+dz-.0150*np.abs(q)**2.6]) for q in g] for k, dz in prof]); steel.append(gridmesh(P)); steel += [dome(P[2, 4], [-1, 0, 1.0], .0022), dome(P[2, -5], [1, 0, 1.0], .0022)]
    g = np.linspace(-1, 1, 120); prof = [(0, 0, .2), (.2, .0004, .6), (.4, .0008, .9), (.6, .0010, 1.), (.8, .0008, .85), (.93, .0014, .5), (1., .0012, .35), (1.02, -.0004, .2)]      # knuckle plate, embossed gadlings
    steel.append(gridmesh(np.array([[np.array([.0450*q, .0865+k*.0175+.0045*(1-q*q), .0205+dz+.0062*e*np.abs(np.cos(q*np.pi*2-0))**1.1*(np.abs(q) < .97)-.0150*np.abs(q)**2.8-.0035*k]) for q in g] for k, dz, e in prof])))
    return join(lea), join(steel)


def cuff():
    """Flared gauntlet cuff, in the frame that shares the bend of the wrist."""
    steel = []
    y = np.linspace(.012, -.135, 40); r = np.interp(y, [-.135, -.06, -.012, .012], [.058, .044, .0335, .0335]); a = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    P = np.array([[np.array([rr*1.04*np.sin(b), yy, rr*.86*np.cos(b)*(1+.05*np.exp(-(b/.15)**2))]) for b in a] for yy, rr in zip(y, r)]); steel.append(gridmesh(P, True))
    ring = lambda i, t: tube(np.concatenate([P[i], P[i][:2]]), t, 8); steel += [ring(-1, .0032), ring(12, .0012), ring(14, .0012)]
    for b in range(6, 72, 12): steel.append(dome(P[33, b], P[33, b]-[0, P[33, b][1], 0], .0030))
    return join(steel)
