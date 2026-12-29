"""Ray-marches valley mist, cloud banks and aerial haze through the rendered landscape; writes the 360 environment the knight sees."""
import numpy as np, sys, os, cv2
from numba import njit, prange
sys.path.insert(0, os.path.dirname(__file__))
from common import *; from noise import fbm, pn; import exr
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
def rgb(d): p = [q for q in d if q.endswith('.R') or q == 'R'][0][:-1]; return np.stack([d[p+c] for c in 'RGB'], -1), d.get(p+'A')
land, _ = rgb(exr.read(OUT+f'/land{TAG}.exr')); dd, al = rgb(exr.read(OUT+f'/dist{TAG}.exr'))
dist = np.where(al > .02, dd[..., 0]/np.maximum(al, .02), 0).astype(np.float32)
H, W = dist.shape
az = np.radians(PLATE_YAW[0]+(np.arange(W)+.5)/W*(PLATE_YAW[1]-PLATE_YAW[0])); el = np.radians(PLATE_EL[1]-(np.arange(H)+.5)/H*(PLATE_EL[1]-PLATE_EL[0]))

@njit(fastmath=True)
def mist(x, y, z):
    """km coordinates -> extinction per km"""
    d = .030*np.exp(-z/1.6)+.05*np.exp(-z/.28)*min(1.0, max(0.0, y-1.0))
    r = np.sqrt(x*x+y*y)
    f = min(1.0, max(0.0, (r-1.7)/2.0))
    if z < 2.6 and f > 0:
        top = .30+.55*fbm(x/2.1, y/2.1, .3, 3)+.055*r
        b = max(0.0, min(1.0, (top-z)*3.2+1.0*fbm(x/.62, y/.62, z/.30+4, 5)))
        d += b*b*f*.50*max(0.0, min(1.0, fbm(x/2.7+5, y/2.7, 2.2, 3)*2.6+.42))
        # a torn band of cloud hanging across the high faces
        c = (z-1.75-.35*pn(x/3.1, y/3.1, 6.6))/.20
        if abs(c) < 3:
            q = max(0.0, fbm(x/.95+9, y/.95, z/.33, 6)*2.4+.02)
            d += .75*np.exp(-c*c)*q*min(1.0, max(0.0, (r-5.0)/2.0))
    return d

@njit(parallel=True, fastmath=True)
def go(land, dist, al, az, el, S, SC):
    H, W = dist.shape; out = land.copy()
    for i in prange(H):
        for j in range(W):
            D = dist[i, j]; a = al[i, j]
            if a < .02 and el[i] > .02:            # open sky: only the thin haze near the horizon, already in the sky
                D = 14.0
            if a < .02 and el[i] <= .02: D = 14.0
            ce = np.cos(el[i]); dx = np.sin(az[j])*ce; dy = np.cos(az[j])*ce; dz = np.sin(el[i])
            c = dx*S[0]+dy*S[1]+dz*S[2]; ph = .55+.55*max(0.0, c+.25)**2
            n = 56; jt = (((i*7919+j*104729) ^ (i*j)) & 255)/256.0
            tr = 1.0; r = g = b = 0.0; p0 = 0.0
            for k in range(n):
                p1 = D*((k+1)/n)**1.5; dt = p1-p0; t = p0+dt*jt; p0 = p1
                x = dx*t; y = dy*t; z = EYE_Z/1000+dz*t
                e = mist(x, y, z)
                if a < .02: e *= .45*np.exp(-max(0.0, el[i])*7)
                q = 1-np.exp(-e*dt)
                lit = min(1.0, max(0.0, (z-.75)/1.1))             # low mist sits in mountain shadow
                r += tr*q*(.42+.50*lit*ph*SC[0]); g += tr*q*(.458+.50*lit*ph*SC[1]); b += tr*q*(.518+.47*lit*ph*SC[2])
                tr *= 1-q
                if tr < .01: break
            out[i, j, 0] = land[i, j, 0]*tr+r; out[i, j, 1] = land[i, j, 1]*tr+g; out[i, j, 2] = land[i, j, 2]*tr+b
    return out
o = go(land.astype(np.float32), dist, al.astype(np.float32), az, el, SUN, SUN_COL)
exr.write(OUT+f'/plate{TAG}.exr', o)
cv2.imwrite(OUT+f'/plate{TAG}.jpg', np.clip(1-np.exp(-o[..., ::-1]*1.25), 0, 1)**(1/2.2)*255)
# flat 9:16 crop as the eye will finally see it
def view(pitch, yaw, w=540, h=960, vf=75):
    f = h/2/np.tan(np.radians(vf/2)); u, v = np.meshgrid(np.arange(w)-w/2+.5, h/2-np.arange(h)-.5); p = np.radians(pitch); q = np.radians(yaw)
    d = np.stack([u, f*np.cos(p)-v*np.sin(p), f*np.sin(p)+v*np.cos(p)], -1); d /= np.linalg.norm(d, axis=-1, keepdims=True)
    a = np.degrees(np.arctan2(d[..., 0], d[..., 1]))+yaw; e = np.degrees(np.arcsin(d[..., 2]))
    mx = (a-PLATE_YAW[0])/(PLATE_YAW[1]-PLATE_YAW[0])*W-.5; my = (PLATE_EL[1]-e)/(PLATE_EL[1]-PLATE_EL[0])*H-.5
    return cv2.remap(o, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC)
v = view(4, 0); cv2.imwrite(OUT+f'/final_view{TAG}.jpg', np.clip(1-np.exp(-v[..., ::-1]*1.25), 0, 1)**(1/2.2)*255)
