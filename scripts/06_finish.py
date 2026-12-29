"""Finishing: camera motion blur, simulated snowfall and breath vapour in true 3D, colour grade, lens, grain, encode.
usage: 06_finish.py <frames dir> <out.mp4> <WxH> [--still build/still.exr --cut 360]"""
import numpy as np, sys, os, cv2, subprocess, argparse
from numba import njit
sys.path.insert(0, os.path.dirname(__file__))
from common import *; import motion as M, exr
from noise import grid
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('out'); ap.add_argument('size'); ap.add_argument('--still'); ap.add_argument('--cut', type=int, default=9999); ap.add_argument('--only'); ap.add_argument('--png'); ap.add_argument('--range')
A = ap.parse_args(); W, H = map(int, A.size.split('x')); F = H/2/np.tan(np.radians(M.VFOV/2))
def load(p):
    d = exr.read(p); k = [q for q in d if q.endswith('Combined.R')][0][:-1]; z = [q for q in d if 'Depth' in q][0]
    return np.stack([d[k+c] for c in 'RGB'], -1).astype(np.float32), np.minimum(d[z].astype(np.float32), 1e4)
Kmat = lambda f, w, h: np.array([[f, 0, -(w/2-.5)], [0, -f, -(h/2-.5)], [0, 0, -1.]])      # camera space (looks -Z, Y up) -> pixels

# ---- snowfall: a drifting volume of flakes around his head, wrapped so it never runs out
rng = np.random.default_rng(21); NFL = 14000; BOX = np.array([9., 12., 8.]); P0 = rng.random((NFL, 3))*BOX; RAD = rng.lognormal(np.log(.0024), .40, NFL).clip(.0011, .0062); FALL = .36+.26*rng.random(NFL); PH = rng.random((NFL, 3))*6.28; FQ = .5+rng.random((NFL, 2))*1.1; AM = .05+.10*rng.random(NFL)
def flakes(t):
    g = .22*np.sin(t*.35)+.10*np.sin(t*.9+1); gi = -.10*np.cos(t*.35)/.35*0  # gust phase kept analytic below
    x = P0[:, 0]+.24*t+.30*np.sin(t*.35)+AM*np.sin(FQ[:, 0]*t*2+PH[:, 0]); y = P0[:, 1]-.16*t+AM*np.sin(FQ[:, 1]*t*2+PH[:, 1]); z = P0[:, 2]-FALL*t+.03*np.sin(3*t+PH[:, 2])
    p = np.stack([x, y, z], 1) % BOX; return p-np.array([BOX[0]/2, 1.0, 3.6])
@njit(fastmath=True)
def splat(img, z, X0, Y0, X1, Y1, D, R, FD, aper, foc, col, gain):
    H, W = z.shape
    for k in range(len(D)):
        d = D[k]
        if d < .30: continue
        r = R[k]/d*foc; coc = aper*foc*abs(1/d-1/FD); rr = np.sqrt(r*r+coc*coc)+.45; L = np.hypot(X1[k]-X0[k], Y1[k]-Y0[k])
        if rr > 70: continue
        cover = min(1.0, np.pi*r*r/(np.pi*rr*rr))*(2*rr/(2*rr+L)); fade = min(1.0, (d-.30)/.7)*np.exp(-d*.26)*1.3
        a = gain*cover*fade
        if a < .004: continue
        e = rr*1.35+1; xa = int(max(0, min(X0[k], X1[k])-e)); xb = int(min(W-1, max(X0[k], X1[k])+e)); ya = int(max(0, min(Y0[k], Y1[k])-e)); yb = int(min(H-1, max(Y0[k], Y1[k])+e)); dx, dy = X1[k]-X0[k], Y1[k]-Y0[k]; q = dx*dx+dy*dy+1e-9
        for i in range(ya, yb+1):
            for j in range(xa, xb+1):
                if z[i, j] < d: continue
                u = ((j-X0[k])*dx+(i-Y0[k])*dy)/q; u = 0. if u < 0 else (1. if u > 1 else u); s = np.hypot(j-X0[k]-u*dx, i-Y0[k]-u*dy)/rr
                if s > 1.35: continue
                th = np.arctan2(i-Y0[k]-u*dy, j-X0[k]-u*dx); s *= 1+.16*np.sin(3*th+k)+.12*np.sin(5*th+2.3*k)      # ragged clumps, not discs
                w = np.exp(-2.6*s*s)*max(0., 1-s/1.35)**.5; b = min(.62, a*w*1.5)
                for c in range(3): img[i, j, c] += (col[c]-img[i, j, c])*b
from scipy.interpolate import PchipInterpolator
fd = PchipInterpolator([-1, 0, 6, 8.3, 10, 11.5, 13, 23], np.log([.5, .5, .5, .75, 1.6, 6, 40, 200]))
def project(p, R, o): c = (p-o)@R; d = -c[:, 2]; k = F/np.maximum(d, 1e-3); return W/2-.5+c[:, 0]*k, H/2-.5-c[:, 1]*k, d

# ---- breath: vapour leaves the visor low in frame, rises, spreads and is taken by the wind
hw, hh = W//6, H//6; GX, GY = np.meshgrid((np.arange(hw)+.5)/hw-.5, (np.arange(hh)+.5)/hh); GY = GY*H/W
def vapour(t):
    a = np.zeros((hh, hw), np.float32)
    for k, (s, i, e, d) in enumerate(M.BREATHS):
        for j in range(7):
            b = s+i+e*(j+.3)/8; age = t-b
            if age <= 0 or age > 2.6: continue
            st = np.sin(np.pi*((j+.6)/8)**.6); cx = .03+.11*age+.05*np.sin(k*2.1+j); cy = H/W*(1.04-.30*(1-np.exp(-age*1.5))-.055*age); r = .13+.21*age**.7
            a += st*d**1.3*np.exp(-(((GX-cx)/r)**2+((GY-cy)/(r*.85))**2)*1.6)*np.exp(-age*1.35)*min(1, age/.12)
    n = grid(GX/.20-t*.5, GY/.20+t*1.1, t*.55, 5, 0); return cv2.resize((a*np.clip(.55+1.5*n, 0, 1.4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)*.19

def smooth(a, b, x): x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)
yy, xx = np.mgrid[0:H, 0:W]; vr = np.hypot((xx-W/2)/(W/2)*.72, (yy-H/2)/(H/2)); VIG = (1-.30*smooth(.55, 1.35, vr))[..., None].astype(np.float32)
def grade(a, t):
    a = a*VIG*1.0
    k = max(1, W//270); s = cv2.GaussianBlur(cv2.resize(np.maximum(a-.85, 0), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), W/4/38); a = a+cv2.resize(s, (W, H))*.30      # halation around the bright cloud
    a = a*np.interp(t, [0, 9, 14, 21], [1.62, 1.52, 1.34, 1.34]).astype(np.float32)
    a = 1-np.exp(-a*1.18*(1+.12*a)); a = np.clip(a, 0, 1)**(1/2.2)
    a = np.clip(a+.24*(a-.5)*(1-np.abs(2*a-1)**1.5)*1.25, 0, 1)-.012                                # contrast curve
    L = (a@np.array([.25, .65, .10], np.float32))[..., None]; sat = a-L
    warm = np.clip((a[..., :1]-a[..., 2:])*6-.25, 0, 1)*smooth(.42, .72, L)                         # sunlit peach stays; everything else leans to ice
    cool = np.array([-.036, .002, .036], np.float32)*(1-warm)*(1-.55*smooth(.75, 1., L))*np.minimum(1, L*3.2)
    a = L+sat*(.66+.60*warm)+cool+np.array([.012, .002, -.012], np.float32)*warm
    return np.clip(a, 0, 1)
still = load(A.still) if A.still else None; SFOV = 92.0
def from_still(R):
    im, z = still; h, w = im.shape[:2]; f = h/2/np.tan(np.radians(SFOV/2)); Rs = M.cam_matrix(STILL_T)[0]
    Hm = Kmat(f, w, h)@Rs.T@R@np.linalg.inv(Kmat(F, W, H)); return cv2.warpPerspective(im, Hm, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP), cv2.warpPerspective(z, Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
STILL_T = 18.0
have = sorted(int(f[:4]) for f in os.listdir(A.dir) if f[4:] == '.exr'); step = have[1]-have[0] if len(have) > 1 else 1
frames = list(range(0, M.NF, step)) if not A.only else [int(q) for q in A.only.split(',')]
if A.range: a, b = map(int, A.range.split('-')); frames = [f for f in frames if a <= f <= b]
if not A.png: ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(M.FPS/step), '-i', '-']+(['-i', OUT+'/sound.wav', '-c:a', 'aac', '-b:a', '256k'] if not A.range else [])+['-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-movflags', '+faststart', '-shortest', A.out], stdin=subprocess.PIPE)
SC = np.array([.62, .69, .78], np.float32)
for fr in frames:
    t = fr/M.FPS; R, o = M.cam_matrix(t); mix = np.clip((fr-A.cut)/14, 0, 1) if still else 0
    if mix < 1:
        im, z = load(f'{A.dir}/{fr:04d}.exr')
        if im.shape[1] != W:
            up = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4); im = np.maximum(up+.35*(up-cv2.GaussianBlur(up, (0, 0), 1.6*W/im.shape[1])), 0); z = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
    if mix > 0: i2, z2 = from_still(R); im, z = (i2, z2) if mix >= 1 else (im*(1-mix)+i2*mix, z2)
    # rotational motion blur, 180 degree shutter
    sh = [M.cam_matrix(t+s/M.FPS)[0] for s in (-.25, .25)]; mv = np.degrees(np.arccos(np.clip((np.trace(sh[0].T@sh[1])-1)/2, -1, 1)))*np.pi/180*F
    if mv > 1.2:
        n = int(min(15, 3+mv/1.5)); acc = np.zeros_like(im); K_ = Kmat(F, W, H); Ki = np.linalg.inv(K_)
        for s in np.linspace(-.25, .25, n): Rs = M.cam_matrix(t+s/M.FPS)[0]; acc += cv2.warpPerspective(im, K_@R.T@Rs@Ki, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        im = acc/n
    im = im.astype(np.float32).copy(); ta, tb = t-.11/M.FPS, t+.11/M.FPS; (Ra, oa), (Rb, ob) = M.cam_matrix(ta), M.cam_matrix(tb); pa, pb = flakes(ta), flakes(tb)
    xa, ya, da = project(pa, Ra, oa); xb, yb, db = project(pb, Rb, ob); ok = (da > .2) & (db > .2) & (np.abs(pa-pb).max(1) < 1) & (np.maximum(xa, xb) > -80) & (np.minimum(xa, xb) < W+80) & (np.maximum(ya, yb) > -80) & (np.minimum(ya, yb) < H+80); od = np.argsort(-da[ok])
    splat(im, z, *[q[ok][od].astype(np.float64) for q in (xa, ya, xb, yb, da, RAD)], float(np.exp(fd(t))), .0016, F, SC, .95)
    v = vapour(t)[..., None]; im = im+(np.array([.56, .585, .635], np.float32)-im)*np.clip(v, 0, .55)
    a = grade(im, t); g = np.random.default_rng(fr); gr = cv2.GaussianBlur(g.normal(0, 1, (H, W, 3)).astype(np.float32), (0, 0), .55*max(1, W/1080)); L = a.mean(-1, keepdims=True); a = a+gr*(.021*(1-.55*L))*np.array([1, .9, 1.1], np.float32)*min(1, W/720)
    out = np.clip(a[..., ::-1]*255+.5, 0, 255).astype(np.uint8)
    if A.png: cv2.imwrite(f'{A.png}{fr:04d}.png', out)
    else: ff.stdin.write(out.tobytes())
if not A.png: ff.stdin.close(); ff.wait()
print('done', len(frames))
