"""Ray-marches valley mist, cloud banks and aerial haze through the rendered landscape panorama."""
import cv2
import numpy as np
from numba import njit, prange
from scene.layout import EYE_Z, PLATE_EL, PLATE_YAW, SUN, SUN_COL
from utils.helpers import DURATION, cache_path, read_exr, read_rgb, write_exr
from utils.noise import fbm, pn


def _rgba(d):
    p = [q for q in d if q.endswith('.R') or q == 'R'][0][:-1]; return np.stack([d[p+c] for c in 'RGB'], -1), d.get(p+'A')


@njit(fastmath=True)
def mist(x, y, z, t):
    """km coordinates and seconds -> extinction per km. The mist drifts and slowly changes shape."""
    w = t*.011; x = x+t*.0055
    # the air over the frozen lake slowly clears, until the ice mirrors the mountains
    a = min(1.0, max(0.0, (y-.15)/.7)); b_ = min(1.0, max(0.0, (y-6.2)/1.4)); clear = 1-(.45+.52*min(1.0, t/(.8*DURATION)))*np.exp(-((x-.15)/1.7)**4)*a*a*(3-2*a)*(1-b_*b_*(3-2*b_))
    r = np.sqrt(x*x+y*y); d = .048*np.exp(-z/1.8)*(.15+.85*clear)+.085*np.exp(-z/.30)*min(1.0, max(0.0, y-1.0))*clear
    # fog lying on his own slope and between the nearest trees, in drifting banks
    if r < 1.6:
        up = z-(EYE_Z/1000-.0008-.33*y-.10*x)
        if up < .12: d += 17.*np.exp(-max(up, 0.0)/.017)*max(0.0, min(1.0, fbm(x/.10-t*.012, y/.075, 1.7+w, 4)*2.2+.55))*min(1.0, r/.05)*np.exp(-(r/(.62-.27*min(1.0, t/DURATION)))**2)
    f = min(1.0, max(0.0, (r-1.7)/2.0))
    if z < 2.6 and f > 0:
        top = .44+.60*fbm(x/2.1, y/2.1, .3, 3)+.055*r
        b = max(0.0, min(1.0, (top-z)*3.2+1.0*fbm(x/.62, y/.62, z/.30+4+w, 5)))
        d += clear*b*b*f*1.35*max(0.0, min(1.0, fbm(x/2.7+5, y/2.7, 2.2, 3)*2.4+.55))
        # a torn band of cloud hanging across the high faces
        c = (z-1.75-.35*pn(x/3.1, y/3.1, 6.6))/.20
        if abs(c) < 3:
            q = max(0.0, fbm(x/.95+9, y/.95, z/.33+w, 6)*2.4+.02)
            d += .75*np.exp(-c*c)*q*min(1.0, max(0.0, (r-5.0)/2.0))
    return d

@njit(parallel=True, fastmath=True)
def march(dist, al, az, el, S, SC, time):
    """Light scattered towards the eye (rgb) and what survives of the view behind it (4th channel)."""
    H, W = dist.shape; out = np.zeros((H, W, 4), np.float32); ux, uy = -S[1], S[0]; q = np.sqrt(ux*ux+uy*uy); ux /= q; uy /= q
    beam = min(1.0, max(0.0, (time/DURATION-.30)/.60))          # they appear as the low sun finds its way through
    vx, vy, vz = S[1]*0-S[2]*uy, S[2]*ux-S[0]*0, S[0]*uy-S[1]*ux
    for i in prange(H):
        for j in range(W):
            D = dist[i, j]; a = al[i, j]
            if a < .02 and el[i] > .02:            # open sky: only the thin haze near the horizon, already in the sky
                D = 14.0
            if a < .02 and el[i] <= .02: D = 14.0
            ce = np.cos(el[i]); dx = np.sin(az[j])*ce; dy = np.cos(az[j])*ce; dz = np.sin(el[i])
            c = dx*S[0]+dy*S[1]+dz*S[2]; ph = .55+.55*max(0.0, c+.25)**2
            n = 72; jt = (((i*7919+j*104729) ^ (i*j)) & 255)/256.0
            tr = 1.0; r = g = b = 0.0; p0 = 0.0
            for k in range(n):
                p1 = D*((k+1)/n)**1.9; dt = p1-p0; t = p0+dt*jt; p0 = p1
                x = dx*t; y = dy*t; z = EYE_Z/1000+dz*t
                e = mist(x, y, z, time); r_ = np.sqrt(x*x+y*y)
                if a < .02: e *= .45*np.exp(-max(0.0, el[i])*7)
                q = 1-np.exp(-e*dt)
                lit = min(1.0, max(0.0, (z-.55)/1.0))             # low mist sits in mountain shadow
                # shafts: gaps in the cloud let light through in sheets that run along the sun's direction
                a1 = x*ux+y*uy; a2 = x*vx+y*vy+z*vz; sh = max(0.0, min(1.0, fbm(a1/.95+3, a2/.34, .4+time*.004, 4)*4.2+.36)); lit *= .20+(1.6+2.4*min(1.0, time/(.75*DURATION)))*sh*sh
                # a few of those gaps are clean enough to draw beams across the valley, from the ridge on the right down to the lake
                if r_ > 1.2 and z < 2.3 and beam > 0:
                    s2 = max(0.0, fbm(a1/2.6+7, a2/.21, 1.9+time*.006, 3)*2.8-.28); s2 = beam*min(1.0, s2)*dt*(.17 if a >= .02 else .05)*min(1.0, (r_-1.2)/1.2)*min(1.0, max(0.0, (2.3-z)/.5)); r += tr*s2*SC[0]*1.5; g += tr*s2*SC[1]*1.9; b += tr*s2*SC[2]*2.4
                r += tr*q*(.42+.50*lit*ph*SC[0]); g += tr*q*(.458+.50*lit*ph*SC[1]); b += tr*q*(.518+.47*lit*ph*SC[2])
                tr *= 1-q
                if tr < .01: break
            out[i, j, 0] = r; out[i, j, 1] = g; out[i, j, 2] = b; out[i, j, 3] = tr
    return out


MIST_TIMES = (0., DURATION/2, DURATION)       # the finishing stage blends between these states


def sample_sky(sky, az, el):
    h, w = sky.shape[:2]; mx, my = np.meshgrid((az/(2*np.pi)+.5)*w-.5, (.5-el/np.pi)*h-.5)
    return cv2.remap(sky, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC)


def add_atmosphere(quality):
    """Fill the panorama with mist and store the finished far view."""
    land, _ = _rgba(read_exr(cache_path('landscape.exr', quality))); dd, al = _rgba(read_exr(cache_path('distance.exr', quality)))
    dist = np.where(al > .02, dd[..., 0]/np.maximum(al, .02), 0).astype(np.float32)
    H, W = dist.shape
    az = np.radians(PLATE_YAW[0]+(np.arange(W)+.5)/W*(PLATE_YAW[1]-PLATE_YAW[0])); el = np.radians(PLATE_EL[1]-(np.arange(H)+.5)/H*(PLATE_EL[1]-PLATE_EL[0]))
    al = al.astype(np.float32); m = [march(dist, al, az, el, SUN, SUN_COL, t) for t in MIST_TIMES]
    write_exr(cache_path('mist.exr', quality), np.concatenate(m, 0))
    sky = sample_sky(read_rgb(cache_path('sky.exr', quality)).astype(np.float32), az, el)
    write_exr(cache_path('panorama.exr', quality), (land+sky*(1-al[..., None]))*m[0][..., 3:]+m[0][..., :3])
