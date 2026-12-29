"""Alpine heightfield: tectonic uplift versus stream-power erosion around a glacial lake."""
import numpy as np, sys, os
from numba import njit
from scipy.ndimage import gaussian_filter, zoom, map_coordinates
sys.path.insert(0, os.path.dirname(__file__))
from noise import grid
OUT = os.path.join(os.path.dirname(__file__), '..', 'build')
N = 900; X0, X1, Y0, Y1 = -8000., 8000., -1000., 15000.
dx = (X1-X0)/(N-1)
x = np.linspace(X0, X1, N); y = np.linspace(Y0, Y1, N)
X, Y = np.meshgrid(x, y)

def ss(a, b, v):
    t = np.clip((v-a)/(b-a), 0, 1); return t*t*(3-2*t)

def lake_sdf(X, Y):
    """approximate signed distance (m) to the lake shore, negative on the ice"""
    cx = 60+380*np.sin((Y-1900)/1500.) + 90*np.sin(Y/420.)
    w = 1150*ss(900, 2300, Y)*(1-.55*ss(3800, 5600, Y))*(1-ss(6200, 7600, Y)) + 1e-3
    w = w*(1+.20*np.sin(Y/610.+1)+.1*np.sin(Y/260.))
    n = grid(X/420., Y/420., 3.3, 5, 0)*230
    d = np.abs(X-cx)-w + n
    return np.maximum(d, np.maximum(1180-Y, Y-7300)+n*.6)

@njit
def erode(h, U, fixed, dx, K, tal, m, dt, iters):
    ny, nx = h.shape; n = nx*ny
    rec = np.empty(n, np.int64); dist = np.empty(n)
    for it in range(iters):
        f = h.ravel(); order_h = np.argsort(f)
        A = np.full(n, dx*dx)
        for p in range(n):
            i = p//nx; j = p % nx; rec[p] = p; dist[p] = dx; best = 0.0
            if fixed.flat[p]: continue
            for a in range(-1, 2):
                for b in range(-1, 2):
                    ii = i+a; jj = j+b
                    if (a == 0 and b == 0) or ii < 0 or jj < 0 or ii >= ny or jj >= nx: continue
                    d = dx*(1.41421356 if a*b != 0 else 1.0)
                    s = (f[p]-f[ii*nx+jj])/d
                    if s > best: best = s; rec[p] = ii*nx+jj; dist[p] = d
        for k in range(n-1, -1, -1):
            p = order_h[k]
            if rec[p] != p: A[rec[p]] += A[p]
        for k in range(n):
            p = order_h[k]
            if fixed.flat[p]: continue
            v = f[p]+U.flat[p]*dt
            if rec[p] != p:
                c = K.flat[p]*A[p]**m*dt/dist[p]
                v = (v+c*f[rec[p]])/(1+c)
                lim = f[rec[p]]+tal.flat[p]*dist[p]    # rock-strength slope limit
                if v > lim: v = lim
            f[p] = v
        h = f.reshape(ny, nx)
    return h

sd = lake_sdf(X, Y)
fixed = sd < 0
fixed[0] = fixed[-1] = True; fixed[:, 0] = fixed[:, -1] = True
warp = grid(X/2600, Y/2600, 9.1, 4, 0)
rise = ss(250, 3000, sd+warp*1100)
def peak(x0, y0, r, a): return a*np.exp(-(((X-x0)**2+(Y-y0)**2)/r**2))
hero = peak(520, 10300, 1500, 2.5)+peak(-750, 10900, 1100, 1.0)+peak(-2900, 8700, 1300, 1.25)+peak(2900, 8900, 1200, 1.15)+peak(-3300, 5200, 1300, .75)+peak(3300, 5000, 1200, .7)
U = 1.7*(.10+rise*(.27+.45*warp)+hero*rise)*(.13+.87*ss(1400, 5200, np.hypot(X, Y)))
U = np.clip(U, .05, None)*(1+.5*grid(X/900, Y/900, 2.2, 4, 0))
h = np.clip(sd, 0, None)*.05 + 40*np.random.default_rng(4).random(X.shape)
h[fixed] = 0
K = float(os.environ.get('K', .0065)); DIFF = float(os.environ.get('DIFF', .6)); TAG = os.environ.get('TAG', '')
h = h.astype(np.float64)
Kf = K*np.exp(2.2*grid(X/520, Y/520, 5.5, 5, 0)).astype(np.float64)
tal = (1.25+1.5*grid(X/380, Y/380, 8.8, 5, 0)).clip(.7, 2.0).astype(np.float64)
for _ in range(28):                       # alternate fluvial incision with hillslope creep
    h = erode(h, U.astype(np.float64), fixed, dx, Kf, tal, .45, 25.0, 5)
    h = gaussian_filter(h, DIFF); h[fixed] = 0
h = erode(h, U.astype(np.float64), fixed, dx, Kf, tal, .45, 25.0, 1)
print('raw max', h.max())
h *= 3900/h[(Y > 6500) & (Y < 12500) & (abs(X) < 4000)].max()
# upsample and add rock-scale structure on steep ground only
F = 3000
far = ss(5500, 8500, Y)                    # let one summit dominate and the skyline fall away from it
h *= 1+far*(.30*np.exp(-((X-520)/1050)**2)-.24*np.exp(-((X+1500)/900)**2)-.20*np.exp(-((X-2150)/800)**2)-.03)
xf = np.linspace(X0, X1, F); yf = np.linspace(Y0, Y1, F); XF, YF = np.meshgrid(xf, yf); d2 = (X1-X0)/(F-1)
# resample through a warp so no ridge or gully keeps the simulation grid's direction
wx = grid(XF/420, YF/420, 11.1, 5, 0)*150; wy = grid(XF/420, YF/420, 31.7, 5, 0)*150
h2 = map_coordinates(h, [(YF+wy-Y0)/dx, (XF+wx-X0)/dx], order=3, mode='nearest').astype(np.float32)
h2 = gaussian_filter(h2, 1.3)
gy, gx = np.gradient(h2, d2); sl = np.hypot(gx, gy)
steep = ss(.55, 1.2, sl)
w1 = grid(XF/300, YF/300, 1.2, 3, 0)*60
rk = grid((XF+w1)/210, (YF-w1)/210, 7.7, 7, 1)-.55
h2 += rk*steep*55 + grid(XF/90, YF/90, 4.4, 5, 0)*(2.5+9*steep)
sdf = lake_sdf(XF, YF)
h2 *= ss(-5, 60, sdf); h2[sdf < 0] = 0
# the shoulder the knight lies on: eye at 450 m, slope ~18 deg then a steeper fall to the valley
R = np.hypot(XF, YF)
sh = 449.2-.33*np.maximum(YF, -400) - .000105*np.maximum(YF-60, 0)**2 + .10*np.abs(XF)*np.sign(XF)*-1
sh += grid(XF/130, YF/130, 6.1, 5, 0)*16*ss(15, 160, R)
b = ss(500, 1150, R)
h2 = np.where(YF < 1300, np.maximum(sh, 6)*(1-b)+h2*b, h2)
h2[sdf < 0] = 0
np.savez(OUT+'/terrain%s.npz' % TAG, h=h2.astype(np.float32), sdf=sdf.astype(np.float32), ext=np.array([X0, X1, Y0, Y1]))
# fast check: ray-marched horizon view
import cv2
gy, gx = np.gradient(h2, d2); nz = 1/np.sqrt(1+gx*gx+gy*gy); cv2.imwrite(OUT+'/height%s.png' % TAG, cv2.resize((h2[::-1]/h2.max()*255).astype(np.uint8), (500, 500))); L = np.array([.85, .3, .42]); L /= np.linalg.norm(L)
sh = np.clip((-gx*L[0]-gy*L[1]+L[2])*nz, 0, 1)
cv2.imwrite(OUT+'/hill%s.png' % TAG, cv2.resize((sh[::-1]*255).astype(np.uint8), (900, 900), interpolation=cv2.INTER_AREA))
print('max', h2.max())
