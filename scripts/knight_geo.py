"""Armour, arrows, gauntlet and snow as parametric geometry. Body frame: eye at origin, +Y forward, +X right, +Z up."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from noise import grid, fbm
TH = np.radians(40)
S0 = np.array([0, -.055, -.262]); DN = np.array([0, np.cos(TH), -np.sin(TH)]); NN = np.array([0, np.sin(TH), np.cos(TH)]); XX = np.array([1., 0, 0])
def body(s, x, n): return S0+np.multiply.outer(s, DN)+np.multiply.outer(x, XX)+np.multiply.outer(n, NN)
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
def gridmesh(P, close=False):
    """(m,n,3) -> verts, quads"""
    m, n = P.shape[:2]; i = np.arange(m*n).reshape(m, n)
    if close: i = np.concatenate([i, i[:, :1]], 1)
    return P.reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
def frames(C):
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); u = np.cross(T[0], [.3, .2, .93]); u /= np.linalg.norm(u); U = []
    for t in T: u = u-t*(u@t); u /= np.linalg.norm(u); U.append(u)
    U = np.array(U); return T, U, np.cross(T, U)
def tube(C, r, k=12, caps=True):
    C = np.asarray(C, float); r = np.broadcast_to(r, len(C)).astype(float)
    if caps: C = np.concatenate([C[:1], C, C[-1:]]); r = np.r_[1e-5, r, 1e-5]
    D = C.copy(); D[0] = C[0]+(C[1]-C[2])*1e-3 if caps else C[0]; D[-1] = C[-1]+(C[-2]-C[-3])*1e-3 if caps else C[-1]
    T, U, V = frames(D); a = np.arange(k)*2*np.pi/k
    return gridmesh(C[:, None]+r[:, None, None]*(np.cos(a)[None, :, None]*U[:, None]+np.sin(a)[None, :, None]*V[:, None]), True)
def join(parts):
    V = []; F = []; n = 0
    for v, f in parts: V.append(v); F.append(f+n); n += len(v)
    return np.concatenate(V), np.concatenate(F)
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

# --- three wounds: torso coordinates (s, x), direction of the shaft (x, forward, up), visible length
WOUNDS = [((.130, -.088), (-.17, 1.0, .26), .43), ((.082, .040), (.10, 1.0, .42), .42), ((.205, -.018), (-.05, 1.0, .10), .46)]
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

HIP = lambda s: body(np.array(.52), np.array(.088*s), np.array(-.085))
KNEE = {-1: np.array([-.225, .700, -.445]), 1: np.array([.170, .760, -.575])}
ANK = {-1: np.array([-.150, 1.075, -.745]), 1: np.array([.265, 1.190, -.775])}
def lower_body():
    steel, cloth, edge, straps = [], [], [], []
    for i in range(4):      # fauld lames
        s0 = .405+i*.030; a = .172+i*.0085; b = .088+i*.006; ph = np.radians(np.linspace(-100, 100, 90)); w = np.linspace(0, 1, 9); P = []
        for q in w: k = q*.040; P.append(body(s0+k+0*ph, (a+.006*q)*np.sin(ph), (b+.007*q+.0014*(q > .93))*np.sign(np.cos(ph))*np.abs(np.cos(ph))**.8-.062-.10*(s0+k-.40)))
        P = np.array(P); steel.append(gridmesh(P))
        for g in (-60, -38, 38, 60): j = int((g+100)/200*89); steel.append(dome(P[6, j], np.cross(P[6, j+1]-P[6, j], P[7, j]-P[5, j]), .0034))
    for s in (-1, 1):
        H_, Kn, A = HIP(s), KNEE[s], ANK[s]; up = np.array([s*.10, -.15, 1.])
        cloth += [tube(np.array([H_, (H_+Kn)/2, Kn]), [.086, .076, .058], 40), tube(np.array([Kn, (Kn+A)/2+[0, -.012, 0], A]), [.060, .058, .044], 32)]
        ax = Kn-H_; steel.append(limb(H_+ax*.22, H_+ax*.86, .088, .068, up)); V = up-ax*(up@ax)/(ax@ax); V /= np.linalg.norm(V)
        axn = ax/np.linalg.norm(ax); Uq = np.cross(V, axn); Pn = np.linspace(-np.pi, np.pi, 60)
        for g, rr in ((.60, .0855), (.80, .0775)):      # leather straps with a buckle
            for k in (-.006, 0, .006): straps.append(tube(np.array([H_+ax*g+axn*k+(rr+.002)*(np.sin(b)*Uq*.92+np.cos(b)*V) for b in Pn]), .0042, 8, False))
            b0 = s*.55; c = H_+ax*g+(rr+.0065)*(np.sin(b0)*Uq*.92+np.cos(b0)*V); t = np.cos(b0)*Uq-np.sin(b0)*V; sq = np.array([c+t*i*.012+axn*j*.0145 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))]); steel.append(tube(sq, .0016, 8))
        # tasset plate hinged from the last lame
        t0 = body(np.array(.525), np.array(s*.092), np.array(.034)); t1 = H_+ax*.46+V*.112; W = t1-t0; L = np.linalg.norm(W); W /= L; Vt = V-W*(V@W); Vt /= np.linalg.norm(Vt); U = np.cross(Vt, W); g = np.linspace(-1, 1, 40); w = np.linspace(0, 1, 40); P = np.zeros((40, 40, 3))
        for i, q in enumerate(w): hw = .073*(1-.55*np.clip((q-.62)/.38, 0, 1)**2.2); P[i] = t0+W*q*L+np.outer(g*hw, U)+np.outer(-.024*g**2+.012*np.sin(np.pi*q)+.006*np.exp(-(g/.07)**2)+.0025*(np.abs(g) > .95), Vt)
        steel.append(gridmesh(P)); edge += [tube(P[:, 0], .0024, 8), tube(P[:, -1], .0024, 8), tube(P[-1], .0024, 8)]
        # poleyn: knee dome with side wing, then lames above and below
        kd = np.array([s*.03, .42, .9]); kd /= np.linalg.norm(kd); u = np.cross(kd, [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(kd, u); e = np.linspace(.02, 1.75, 34); a = np.linspace(0, 2*np.pi, 64, endpoint=False)
        steel.append(gridmesh(np.array([[Kn-kd*.012+.074*(np.sin(q)*(np.cos(b)*u*1.02+np.sin(b)*v*1.06)+(np.cos(q)*1.04+.05*np.exp(-(np.cos(b)*np.sin(q)/.12)**2))*kd) for b in a] for q in e]), True))
        for b_, sgn in ((-ax/np.linalg.norm(ax), 1), ((A-Kn)/np.linalg.norm(A-Kn), 1)):
            Vk = kd-b_*(kd@b_); Vk /= np.linalg.norm(Vk); steel.append(lame(Kn+b_*.035-Vk*.002, .078, -110, 110, .040, np.cross(Vk, b_), Vk, b_, -.004, 44))
        sh = A-Kn; steel.append(limb(Kn+sh*.14, Kn+sh*.95, .066, .047, np.array([0, .8, .6]), bulge=.16))
        # sabaton lames running out to the toe
        foot = np.array([s*.20, .93, .10+.05*s]); foot /= np.linalg.norm(foot); Vf = np.array([0, -.1, 1.])-foot*(np.array([0, -.1, 1.])@foot); Vf /= np.linalg.norm(Vf); Uf = np.cross(Vf, foot)
        cloth.append(tube(np.array([A-foot*.05, A+foot*.06, A+foot*.15, A+foot*.20])-Vf*.012, [.040, .043, .038, .018], 24))
        for i in range(7): q = i/6; steel.append(lame(A+foot*(-.01+.030*i)-Vf*.014, .050-.012*q**2, -100, 100, .038, Uf, Vf, foot, -.003, 30))
    return dict(steel=join(steel), cloth=join(cloth), edge=join(edge), straps=join(straps))

def torso_soft():
    s = np.linspace(-.10, .60, 90); ph = np.linspace(-np.pi, np.pi, 100, endpoint=False); PH, S_ = np.meshgrid(ph, s)
    a = np.interp(S_, [-.10, -.05, .0, .06, .2, .37, .45, .60], [.070, .078, .115, .160, .172, .140, .165, .165]); b = np.interp(S_, [-.10, -.05, .0, .06, .2, .37, .45, .6], [.070, .072, .078, .088, .112, .055, .070, .070])
    fold = .004*grid(PH*4, S_*26, 1.1, 4, 0); return gridmesh(body(S_, (a+fold)*np.sin(PH), (b+fold)*np.cos(PH)-.062-.12*np.clip(S_-.4, 0, 1)), True)
def collar():
    """mail standard around the throat"""
    def fn(u, v):
        a = (u-.5)*np.radians(250); s = -.080+.082*v-.02*np.sin(a)**2; q = v; return body(np.array(s), np.array((.074+.058*q**1.3)*np.sin(a)), np.array((.070+.040*q)*np.cos(a)-.052+.006*np.sin(a*5+1)*q))
    return mail(fn, 88, 19)
def shoulders():
    steel, cloth = [], []
    for s in (-1, 1):
        c = body(np.array(.055), np.array(s*.190), np.array(-.055)); e = np.array([s*.335, .135, -.52]) if s < 0 else np.array([.345, .10, -.50]); ax = (e-c)/np.linalg.norm(e-c); V = np.array([s*.55, .55, .65]); V -= ax*(V@ax); V /= np.linalg.norm(V); U = np.cross(V, ax)
        el = np.linspace(.05, 1.6, 26); a = np.linspace(0, 2*np.pi, 56, endpoint=False); ax2 = (V-ax*.75); ax2 /= np.linalg.norm(ax2); u2 = np.cross(ax2, [0, 0, 1.]); u2 /= np.linalg.norm(u2); v2 = np.cross(ax2, u2)
        steel.append(gridmesh(np.array([[c+.083*(np.sin(q)*(np.cos(b)*u2+np.sin(b)*v2)+np.cos(q)*ax2) for b in a] for q in el]), True))
        for i in range(4): steel.append(lame(c+ax*(.030+.030*i), .083-.006*i, -118, 118, .042, U, V, ax, .001, 44))
        cloth.append(tube(np.array([c, (c+e)/2, e]), [.068, .060, .052], 30)); steel.append(limb(c+(e-c)*.45, c+(e-c)*.93, .064, .057, V))
    return dict(steel=join(steel), cloth=join(cloth))

# --- gauntlet, right hand. wrist at origin, fingers +Y, back of hand +Z, thumb -X
FING = [(-.0315, .090, (.044, .027, .021), .0100), (-.0105, .096, (.048, .031, .022), .0104), (.0110, .092, (.044, .029, .021), .0100), (.0310, .083, (.035, .022, .019), .0090)]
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
    lea.append(tube(np.array([[0, .02, 0], [0, -.05, 0], [0, -.16, 0]]), [.027, .029, .034], 24))
    n = 5
    for i in range(n):       # metacarpal lames, arched across the back of the hand
        g = np.linspace(-1, 1, 44); y0 = .004+i*.0165; hw = .0405+.0016*i; prof = [(0, 0), (.25, .0007), (.5, .0014), (.75, .0021), (.90, .0028), (.96, .0036), (1., .0034), (1.015, .0024), (.99, .0006)]
        P = np.array([[np.array([(hw+dz*.6)*q, y0+k*.0235+.0035*(1-q*q), .0208+dz-.0150*np.abs(q)**2.6]) for q in g] for k, dz in prof]); steel.append(gridmesh(P)); steel += [dome(P[2, 4], [-1, 0, 1.0], .0022), dome(P[2, -5], [1, 0, 1.0], .0022)]
    g = np.linspace(-1, 1, 120); prof = [(0, 0, .2), (.2, .0004, .6), (.4, .0008, .9), (.6, .0010, 1.), (.8, .0008, .85), (.93, .0014, .5), (1., .0012, .35), (1.02, -.0004, .2)]      # knuckle plate, embossed gadlings
    steel.append(gridmesh(np.array([[np.array([.0450*q, .0865+k*.0175+.0045*(1-q*q), .0205+dz+.0062*e*np.abs(np.cos(q*np.pi*2-0))**1.1*(np.abs(q) < .97)-.0150*np.abs(q)**2.8-.0035*k]) for q in g] for k, dz, e in prof])))
    y = np.linspace(.012, -.135, 40); r = np.interp(y, [-.135, -.06, -.012, .012], [.058, .044, .0335, .0335]); a = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    P = np.array([[np.array([rr*1.04*np.sin(b), yy, rr*.86*np.cos(b)*(1+.05*np.exp(-(b/.15)**2))]) for b in a] for yy, rr in zip(y, r)]); steel.append(gridmesh(P, True))
    ring = lambda i, t: tube(np.concatenate([P[i], P[i][:2]]), t, 8); steel += [ring(-1, .0032), ring(12, .0012), ring(14, .0012)]
    for b in range(6, 72, 12): steel.append(dome(P[33, b], P[33, b]-[0, P[33, b][1], 0], .0030))
    vam = limb(np.array([0, -.105, 0]), np.array([0, -.285, 0]), .037, .046, Z, bulge=.05); steel.append(vam)
    return join(lea), join(steel)
