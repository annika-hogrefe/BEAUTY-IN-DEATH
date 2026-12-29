"""The snow the knight lies in: drifts, the hollow pressed by his body, broken crust and drops of blood."""
import numpy as np
from scipy.interpolate import griddata
from character import armour as G
from scene.materials import blood_in_snow, near_snow
from utils.geometry import gridmesh, join
from utils.helpers import new_object
from utils.noise import grid


def ground(x, y):
    R = np.hypot(x, y); g = lambda s_, z_, o, k=0: grid(np.atleast_2d(x/s_).astype(float), np.atleast_2d(y/s_).astype(float), z_, o, k).reshape(np.shape(x))
    z = -.8-.33*y-.10*x+.20*np.exp(-(R/2.6)**2)+g(2.3, 1.7, 4)*.16*np.clip(R/2.5, 0, 1)+(g(1.0, 4.2, 4, 1)-.5)*.05*np.clip(R/2, .2, 1)+g(.30, 2.2, 5)*.030
    return z


def build_snow_bed(Rb, subsurface=True):
    """`Rb` is the body-to-world rotation matrix."""
    segs = [(G.HIP(s)*[1, .9, 1], G.KNEE[s]) for s in (-1, 1)]+[(G.KNEE[s], G.ANK[s]) for s in (-1, 1)]+[(np.array([0, .2, -.6]), np.array([0, .5, -.7])), (np.array([.40, .36, -.72]), np.array([.46, .56, -.75]))]
    r = np.r_[.0005, .02, np.geomspace(.04, 24, 760)]; a = np.linspace(0, 2*np.pi, 1100, endpoint=False); AA, RR = np.meshgrid(a, r); gx, gy = -.35+RR*np.cos(AA), .55+RR*np.sin(AA); gz = ground(gx, gy); dm = np.full(gx.shape, 9.)
    for p0, p1 in segs:
        p0, p1 = (Rb@p0)[:2], (Rb@p1)[:2]; e = p1-p0; t = np.clip(((gx-p0[0])*e[0]+(gy-p0[1])*e[1])/(e@e), 0, 1); dm = np.minimum(dm, np.hypot(gx-p0[0]-t*e[0], gy-p0[1]-t*e[1]))
    rough = grid(gx/.07, gy/.07, 8.8, 5, 0); gz += -.085*np.exp(-(dm/.13)**2)+.045*np.exp(-((dm-.235+.10*rough)/.055)**2)*(1+1.3*rough)+rough*.028*np.exp(-(dm/.35)**2)
    rng = np.random.default_rng(9); bs = np.zeros(gx.shape)     # drops of blood beside him
    for k in range(46):
        c = Rb@np.array([rng.normal(.40, .10), rng.normal(.40, .13), 0]); rad = rng.choice([.0025, .004, .0065, .009], p=[.4, .3, .2, .1]); bs = np.maximum(bs, np.clip(1.6-np.hypot(gx-c[0], gy-c[1])/rad, 0, 1))
    bs[:] = 0; dr = []      # each drop is its own small soaked pit
    for k in range(60):
        c = Rb@np.array([rng.normal(.40, .10), rng.normal(.42, .13), 0]); rad = rng.choice([.0022, .0035, .0055, .008], p=[.42, .32, .18, .08]); i = np.unravel_index(np.argmin(np.hypot(gx-c[0], gy-c[1])), gx.shape); ph = rng.random()*6
        a_ = np.linspace(0, 2*np.pi, 22, endpoint=False); q_ = np.linspace(0, 1, 5)[::-1]; rr_ = 1+.16*np.sin(2*a_+ph)+.12*np.sin(5*a_+2*ph)
        for m_, (ox, oy) in enumerate([(0, 0)]+[tuple(rng.normal(0, 2.2, 2)) for _ in range(2)]):
            r_ = rad*(1 if m_ == 0 else .28); xx_ = c[0]+ox*rad+np.outer(q_, np.cos(a_)*rr_)*r_; yy_ = c[1]+oy*rad+np.outer(q_, np.sin(a_)*rr_)*r_
            w_ = (slice(max(0, i[0]-6), i[0]+7), slice(max(0, i[1]-6), i[1]+7)); zz_ = griddata((gx[w_].ravel(), gy[w_].ravel()), gz[w_].ravel(), (xx_, yy_), 'linear', fill_value=float(gz[i])); dr.append(gridmesh(np.stack([xx_, yy_, zz_+.0011+.0010*(1-q_[:, None]**2)], -1), True))
    new_object('BloodDrops', join(dr), blood_in_snow())
    SN = near_snow(subsurface); V, F = gridmesh(np.stack([gx, gy, gz], -1), True); new_object('SnowBed', (V, F[:, ::-1]), SN, attrs=dict(rad=RR, blood=bs))
    crumbs = []
    for k in range(520):       # broken crust thrown up around the body
        sg = segs[rng.integers(len(segs))]; p = Rb@(sg[0]+(sg[1]-sg[0])*rng.random()); an = rng.uniform(0, 6.28); d = rng.uniform(.16, .50)*rng.uniform(.8, 1.4); q = np.array([p[0]+np.cos(an)*d, p[1]+np.sin(an)*d]); rs = rng.uniform(.002, .0125)*rng.random()**.6
        e_ = np.linspace(.05, 3.09, 8); b_ = np.linspace(0, 2*np.pi, 10, endpoint=False); sq = rng.uniform(.6, 1.2, 3); z = ground(q[:1], q[1:])[0]+.012+.3*rs; pz = rng.random()*50
        crumbs.append(gridmesh(np.array([[np.array([q[0], q[1], z])+rs*sq*np.array([np.sin(i)*np.cos(j), np.sin(i)*np.sin(j), np.cos(i)])*(1+.35*np.sin(3*j+pz)*np.sin(2*i+pz)) for j in b_] for i in e_]), True))
    V, F = join(crumbs); new_object('SnowCrumbs', (V, F), SN, attrs=dict(rad=np.zeros(len(V)), blood=np.zeros(len(V))))
