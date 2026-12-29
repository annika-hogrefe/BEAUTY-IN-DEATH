"""Ray-marched volumetric winter clouds -> equirect HDR (8192x4096, +Y at image centre)."""
import numpy as np, os, sys, time
import cv2
from numba import njit, prange
sys.path.insert(0, os.path.dirname(__file__))
from noise import fbm, pn
from common import *
import exr
Q = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
B, T = 2700., 5400.

@njit(fastmath=True)
def dens(x, y, z, det):
    k = (z-B)/(T-B)
    if k <= 0 or k >= 1: return 0.0
    cov = fbm(x/9500+3.1, y/9500+1.7, .5, 3)*1.5
    # heavier bank to the right and behind the peaks, open sky high on the left
    cov += .05 + .10*np.tanh((x+2000)/9000) + .13*np.tanh((y-14000)/9000)
    hg = min(1.0, k*6)*(1-k)**.6
    s = fbm(x/2300, y/2300, z/1500, 3)*1.15 + cov - .30*(1-hg) 
    if s < -.12: return 0.0
    if det > 0:
        s += .42*fbm(x/620+4, y/620, z/520, det) 
    s = s*hg
    return max(0.0, min(1.0, s*3.4))

@njit(fastmath=True)
def hg(c, g): return (1-g*g)/(4*np.pi*(1+g*g-2*g*c)**1.5)

@njit(parallel=True, fastmath=True)
def march(az, el, S, SC, steps):
    H, W = len(el), len(az); out = np.zeros((H, W, 3), np.float32)
    for i in prange(H):
        ce, se = np.cos(el[i]), np.sin(el[i])
        for j in range(W):
            dx, dy, dz = np.sin(az[j])*ce, np.cos(az[j])*ce, se
            c = dx*S[0]+dy*S[1]+dz*S[2]
            e = max(0.0, dz)
            hz = np.exp(-e*4.6); hz2 = np.exp(-e*13)
            glow = max(0.0, c)**5; halo = max(0.0, c)**40
            r = .042+.27*hz+.24*hz2*(.35+glow)+.42*glow*hz+.9*halo*hz
            g = .105+.27*hz+.11*hz2*(.35+glow)+.24*glow*hz+.46*halo*hz
            b = .215+.30*hz+.03*hz2+.12*glow*hz+.22*halo*hz
            if dz > .012:
                # cirrus veil
                t = 8800/dz; x = dx*t; y = dy*t
                w = fbm(x/16000+.3*pn(x/5000, y/5000, 3), y/5200, 7.7, 6)
                ci = max(0.0, min(1.0, (w+.02)*2.2))*.55*min(1.0, dz*7)
                ir, ig, ib = .62+.55*glow, .47+.24*glow, .50+.08*glow
                r += (ir-r)*ci; g += (ig-g)*ci; b += (ib-b)*ci
                t0 = B/dz; t1 = min(T/dz, 60000.0)
                if t1 > t0:
                    dt = (t1-t0)/steps
                    jit = pn(i*.731+.5, j*.917+.3, .37)*.5+.5
                    tr = 1.0; cr = cg = cb = 0.0; dist = 0.0; ww = 0.0
                    ph = .7*hg(c, .55)+.3*hg(c, -.15)
                    ph2 = .5*hg(c, .2)+.5/(4*np.pi)
                    for k in range(steps):
                        t = t0+(k+jit)*dt
                        px, py, pz = dx*t, dy*t, dz*t
                        d = dens(px, py, pz, 5)
                        if d <= .002: continue
                        od = 0.0; l = 90.0; q = 0.0
                        for m in range(6):
                            q += l
                            od += dens(px+S[0]*q, py+S[1]*q, pz+S[2]*q*1.6, 2)*l; l *= 1.75
                        od *= .0042
                        kz = (pz-B)/(T-B)
                        sun = 27*(np.exp(-od)*ph+.45*np.exp(-od*.28)*ph2+.16*np.exp(-od*.08)/(4*np.pi))
                        pw = 1-.6*np.exp(-d*6)
                        amb = .55+.45*kz
                        sr = SC[0]*sun*pw+.165*amb+.045*(1-kz)
                        sg = SC[1]*sun*pw+.215*amb+.02*(1-kz)
                        sb = SC[2]*sun*pw+.315*amb+.025*(1-kz)
                        a = 1-np.exp(-d*.0050*dt)
                        cr += tr*a*sr; cg += tr*a*sg; cb += tr*a*sb
                        ww += tr*a; dist += tr*a*t
                        tr *= 1-a
                        if tr < .01: break
                    if ww > 0:
                        # aerial perspective dissolves far cloud into the horizon colour
                        ap = 1-np.exp(-max(0.0, dist/ww-6000)/26000)
                        cr += (r*ww-cr)*ap; cg += (g*ww-cg)*ap; cb += (b*ww-cb)*ap
                    r = r*tr+cr; g = g*tr+cg; b = b*tr+cb
            out[i, j, 0] = r; out[i, j, 1] = g; out[i, j, 2] = b
    return out

def run(w, h, a0, a1, e0, e1, steps):
    az = np.radians(a0+(np.arange(w)+.5)/w*(a1-a0)); el = np.radians(e1-(np.arange(h)+.5)/h*(e1-e0))
    return march(az, el, SUN, SUN_COL, steps)

t = time.time()
a0, a1, e0, e1 = -67.5, 45., -2.8125, 61.875
D = 8192/360*Q
hi = run(int((a1-a0)*D), int((e1-e0)*D), a0, a1, e0, e1, int(90*max(Q, .5)))
if Q < 1:
    v = 1-np.exp(-hi*1.25); v = np.clip(v, 0, 1)**(1/2.2)
    cv2.imwrite(OUT+'/sky.jpg', v[..., ::-1]*255)
else:
    lo = run(1024, 512, -180, 180, -90, 90, 40)
    lo[lo.shape[0]//2+4:] = np.array([.30, .36, .46])*.75       # snow bounce below the horizon
    full = cv2.resize(lo, (8192, 4096), interpolation=cv2.INTER_LINEAR)
    x0 = int(round((a0+180)/360*8192)); y0 = int(round((90-e1)/180*4096)); H, W = hi.shape[:2]
    m = np.ones((H, W), np.float32); m[0] = 0; m[:, 0] = 0; m[:, -1] = 0
    m = np.minimum(1, cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)/90)
    m[H//2:] = m[H//2]; m = m[..., None]
    full[y0:y0+H, x0:x0+W] = hi*m+full[y0:y0+H, x0:x0+W]*(1-m)
    exr.write(OUT+'/sky.exr', full)
print('sky', hi.shape, time.time()-t)
