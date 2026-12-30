"""Finishing: adds the moving far view, fog, smoke, snowfall and breath to the rendered frames, then hands each scene-linear picture
to the Film Look compositor (film_look.py) and encodes the result."""
import os, subprocess
import cv2
import numpy as np
from numba import njit
from animation.breathing import BREATHS
from animation.collapse import LIGHT_ARRIVES
from animation import spray, vision, weather
from animation.camera import HOLD_CUT, HOLD_FRAME, HOLD_VFOV, VFOV, cam_matrix, focus_log, shutter
from rendering.film_look import Grader
from scene.layout import PLATE_EL, PLATE_YAW, snow_height
from utils.helpers import CONFIG, DURATION, FIRST_FRAME, FPS, FRAME_COUNT, cache_path, project_path, read_exr, read_rgb
from utils.noise import grid


LAKE_LIGHT = .36          # the ice gains this much light at the end. Without it the dark lake reads as a shadow along the bottom edge


def over_the_lake(az, el, km, t):
    """0 to 1: the valley floor with the frozen lake, as the haze above it parts."""
    climb = np.clip(km*np.tan(np.clip(el, -1.2, 1.2)), -.6, 4); return float(smooth(10.5, 15.5, t))*np.exp(-((az-.03)/.34)**4)*smooth(.05, .30, -climb)*smooth(.6, 1.3, km)


class FarView:
    """The landscape panorama with drifting clouds and slowly changing mist, seen through any camera."""
    def __init__(self, quality):
        d = read_exr(cache_path('landscape.exr', quality)); self.land = _rgba(d); self.sky = read_rgb(cache_path('sky.exr', quality)).astype(np.float32)
        m = read_exr(cache_path('mist.exr', quality)); m = m['RGBA'] if 'RGBA' in m else np.stack([m[c] for c in 'RGBA'], -1); self.mist = m.astype(np.float32).reshape(3, -1, *m.shape[1:])
        d = read_exr(cache_path('distance.exr', quality)); d = _rgba(d); self.km = np.sqrt(np.maximum(d[..., 0]/np.maximum(d[..., 3], .05), 0)); h, w = self.sky.shape[:2]; low = self.sky[int(h*(.5-14/180)):int(h*(.5-1/180))].mean(0, keepdims=True); self.horizon = cv2.GaussianBlur(np.concatenate([low]*3, 1), (0, 0), w*.05, sigmaY=.1)[:, w:2*w]

    def view(self, R, f, w, h, t):
        x, y = np.meshgrid((np.arange(w)-w/2+.5)/f, -(np.arange(h)-h/2+.5)/f); v = np.stack([x, y, -np.ones_like(x)], -1)@R.T; az = np.arctan2(v[..., 0], v[..., 1]); el = np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1]))
        H, W = self.land.shape[:2]; (a0, a1), (e0, e1) = np.radians(PLATE_YAW), np.radians(PLATE_EL)
        px = ((az-a0)/(a1-a0)*W-.5).astype(np.float32), ((e1-el)/(e1-e0)*H-.5).astype(np.float32); get = lambda im: cv2.remap(im, *px, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        land = np.maximum(get(self.land), 0); u = np.clip(t/DURATION, 0, 1)*2; i = min(int(u), 1); u -= i; u = u*u*(3-2*u); mist = get(self.mist[i])*(1-u)+get(self.mist[i+1])*u
        h_, w_ = self.sky.shape[:2]; sky = cv2.remap(self.sky, (((az-.0011*t)/(2*np.pi)+.5)*w_-.5).astype(np.float32), ((.5-el/np.pi)*h_-.5).astype(np.float32), cv2.INTER_CUBIC)
        solid = np.clip(land[..., 3:], 0, 1); km = np.maximum(get(self.km), 0)**2; near, far_, airy = self.air(az, el, km, t, w, h)
        land = land[..., :3]*(1-near)+airy*near*solid; sky = sky*(1-far_)+airy*far_
        lit = 1+LAKE_LIGHT*cv2.GaussianBlur(over_the_lake(az, el, km, t).astype(np.float32), (0, 0), h*.004)[..., None]*solid
        return ((land+sky*(1-solid))*mist[..., 3:]+mist[..., :3]*(1-near*solid*.6))*lit

    def air(self, az, el, km, t, w, h):
        """Haze between him and the mountains, denser low down and in drifting banks between the ridges. Returns how much of the land and of
        the sky it hides, and its colour: cold, with some of the evening light from the horizon behind it."""
        k = amount('aerial_haze')*weather.haze(t); q = 8; small = lambda a: cv2.resize(a.astype(np.float32), (w//q, h//q), interpolation=cv2.INTER_AREA); up = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); A, E = small(az), small(el); u = weather.carried(t)*.010+t*.004
        climb = np.clip(km*np.tan(np.clip(el, -1.2, 1.2)), -.6, 4); s = climb/.55; lay = np.where(np.abs(s) < 1e-3, 1, (1-np.exp(-s))/np.where(np.abs(s) < 1e-3, 1, s)).clip(0, 2.6)          # mean density on the way up to that height
        # every stretch of distance has its own banks; they melt into each other, so no edge shows on the valley floor, only at real ridges
        deep = np.clip(km*.55, 0, 3.999); bank = 0
        for i in range(5): each = up(np.clip(.70+2.6*grid(A*2.6-u*2.2+i*3.7, E*13+u, t*.030, 4, 0), .12, 2.2)); g = np.clip(1-np.abs(deep-i), 0, 1); bank = bank+each*g*g*(3-2*g)
        wisp = up(np.clip(.9+1.2*grid(A*8-u*6, E*34, t*.07, 4, 0), .3, 1.7)); dens = np.maximum(.27*lay*bank*wisp, 0)
        dens = dens*(1-.85*over_the_lake(az, el, km, t))          # it parts over the frozen lake, and the ice mirrors the mountains
        hide = 1-np.exp(-k*dens*np.minimum(km, 7)-.55*(k > 1.3)*(k-1.3)*np.minimum(km*3, 1)); sky = np.clip(k*.42*np.exp(-np.maximum(el, 0)/.105)*np.maximum(bank, 0)+.30*max(0, k-1.3), 0, .93)
        W_ = self.horizon.shape[1]; glow = cv2.remap(self.horizon, (((az-.0011*t)/(2*np.pi)+.5)*W_-.5).astype(np.float32), np.zeros_like(az, np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return hide.clip(0, .97)[..., None].astype(np.float32), sky[..., None].astype(np.float32), (.55*np.array([.40, .455, .545], np.float32)+.45*glow).astype(np.float32)


def _rgba(d):
    k = [q for q in d if q == 'R' or q.endswith('Combined.R')][0][:-1]; return np.stack([d[k+c] for c in 'RGBA'], -1).astype(np.float32)


def load(p):
    d = read_exr(p); k = [q for q in d if q.endswith('Combined.R')][0][:-1]; z = [q for q in d if 'Depth' in q][0]
    return np.stack([d[k+c] for c in 'RGBA'], -1).astype(np.float32), np.minimum(d[z].astype(np.float32), 1e4)


def Kmat(f, w, h):
    """Camera space (looks along -Z, Y up) to pixels."""
    return np.array([[f, 0, -(w/2-.5)], [0, -f, -(h/2-.5)], [0, 0, -1.]])


# ---- snowfall: a drifting volume of flakes around his head, wrapped so it never runs out
rng = np.random.default_rng(21); NFL = 14000; BOX = np.array([9., 12., 8.]); P0 = rng.random((NFL, 3))*BOX; RAD = rng.lognormal(np.log(.0024), .40, NFL).clip(.0011, .0062); FALL = .36+.26*rng.random(NFL); PH = rng.random((NFL, 3))*6.28; FQ = .5+rng.random((NFL, 2))*1.1; AM = .05+.10*rng.random(NFL)
def flakes(t):
    s = weather.carried(t); x = P0[:, 0]+weather.TOWARDS[0]*s+.12*np.sin(t*.35)+AM*np.sin(FQ[:, 0]*t*2+PH[:, 0]); y = P0[:, 1]+weather.TOWARDS[1]*s+AM*np.sin(FQ[:, 1]*t*2+PH[:, 1]); z = P0[:, 2]-FALL*t+.03*np.sin(3*t+PH[:, 2])
    p = np.stack([x, y, z], 1) % BOX; return p-np.array([BOX[0]/2, 1.0, 3.6])
@njit(fastmath=True)
def splat(img, z, X0, Y0, X1, Y1, D, R, FD, aper, foc, col, gain, close=.30):
    H, W = z.shape
    for k in range(len(D)):
        d = D[k]
        if d < close: continue
        r = R[k]/d*foc; coc = aper*foc*abs(1/d-1/FD); rr = np.sqrt(r*r+coc*coc)+.45; L = np.hypot(X1[k]-X0[k], Y1[k]-Y0[k])
        if rr > .16*H: continue
        cover = min(1.0, np.pi*r*r/(np.pi*rr*rr))*(2*rr/(2*rr+L)); fade = min(1.0, (d-close)/(2.3*close))*np.exp(-d*.26)*1.3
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


# ---- the flurry: a second, denser volume that only shows while the wind is up, and a few large flakes right in front of his eyes
NST = 26000; P1 = rng.random((NST, 3))*BOX; RAD1 = rng.lognormal(np.log(.0044), .50, NST).clip(.0016, .0130); FALL1 = .2+.5*rng.random(NST); PH1 = rng.random((NST, 3))*6.28; SP1 = rng.uniform(.75, 1.3, NST)
NCL = 70; BOXC = np.array([1.6, 1.5, 1.4]); P2 = rng.random((NCL, 3))*BOXC; RAD2 = rng.uniform(.0028, .0062, NCL); FALL2 = .3+.3*rng.random(NCL); PH2 = rng.random((NCL, 3))*6.28
def driven(t):
    s = weather.carried(t); p = P1+weather.TOWARDS*(s*SP1)[:, None]+.10*np.sin(1.7*t*SP1[:, None]+PH1)+.05*np.sin(4.1*t+PH1[:, ::-1]); p[:, 2] -= FALL1*t; return p % BOX-np.array([BOX[0]/2, 1.0, 3.6])
def close_by(t, o):
    p = P2+weather.TOWARDS*weather.carried(t)*.5+.04*np.sin(2.3*t+PH2); p[:, 2] -= FALL2*t; return (p-o) % BOXC-BOXC/2+o


def smooth(a, b, x): x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)


EXPOSURE = [1.75, 1.70, 1.42, 1.42]          # the eye adapts as he looks from the snow to the bright sky (0, 6.4, 9.2 and 14.5 s)


def amount(name): k = CONFIG['atmosphere'][name]; return k['amount']*k['enabled']


def finish(quality, frames_dir, out, size, hold=None, sound=None, only=None, png_dir=None):
    """Turn rendered EXR frames into the film. `hold` is the wide still for the final view; `only`+`png_dir` export single frames."""
    W, H = size; F = H/2/np.tan(np.radians(VFOV/2))
    far = FarView(quality)
    def project(p, R, o): c = (p-o)@R; d = -c[:, 2]; k = F/np.maximum(d, 1e-3); return W/2-.5+c[:, 0]*k, H/2-.5-c[:, 1]*k, d
    # ---- breath: vapour leaves the visor low in frame, rises, spreads and is taken by the wind
    hw, hh = W//6, H//6; S = min(W, H); GX, GY = np.meshgrid(((np.arange(hw)+.5)/hw-.5)*W/S, (np.arange(hh)+.5)/hh*H/S)
    def vapour(t):
        a = np.zeros((hh, hw), np.float32)
        for k, (s, i, e, d) in enumerate(BREATHS):
            for j in range(7):
                b = s+i+e*(j+.3)/8; age = t-b
                if age <= 0 or age > 2.6: continue
                st = np.sin(np.pi*((j+.6)/8)**.6); cx = .03+.11*age+.05*np.sin(k*2.1+j); cy = H/S*(1.04-.30*(1-np.exp(-age*1.5))-.055*age); r = .13+.21*age**.7
                a += st*d**1.3*np.exp(-(((GX-cx)/r)**2+((GY-cy)/(r*.85))**2)*1.6)*np.exp(-age*1.35)*min(1, age/.12)
        n = grid(GX/.20-t*.5, GY/.20+t*1.1, t*.55, 5, 0); return cv2.resize((a*np.clip(.55+1.5*n, 0, 1.4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)*.08
    sx_, sy_ = np.meshgrid(np.arange(0, W, 6)+2.5, np.arange(0, H, 6)+2.5)
    def near_fog(im, z, alpha, R, o, t):
        """Ground fog drifting over the snow around him: thicker with distance and close to the ground."""
        zz = cv2.resize(np.where(alpha > .5, z, 16.), (sx_.shape[1], sx_.shape[0]), interpolation=cv2.INTER_NEAREST).clip(0, 16)
        v = np.stack([(sx_-W/2)/F, -(sy_-H/2)/F, -np.ones_like(sx_)], -1)@R.T; depth = np.zeros(sx_.shape); n = 7
        for k in range(n):
            s = zz*((k+.5)/n)**1.4; ds = zz*(((k+1)/n)**1.4-(k/n)**1.4); p = o+v*s[..., None]; up = p[..., 2]-(-.8-.33*p[..., 1]-.10*p[..., 0])
            bank = np.clip(.42+1.7*grid(p[..., 0]/2.6-t*.10, p[..., 1]/2.2+t*.05, t*.06, 4, 0), 0, 1); depth += ds*np.exp(-np.maximum(up, 0)/.55)*bank*np.clip((s-.7)/2., 0, 1)
        smoke = amount('battle_smoke')*float(np.interp(t, [0, 7., 9.6, 13], [1, 1, .5, .12]))
        if smoke:          # thin smoke from a fight out of sight, drifting across in torn sheets; the wind has cleared most of it by the end
            q = zz[..., None].clip(0, 9); p = o+v*q*.62; w1 = grid(p[..., 0]/1.9+t*.34, p[..., 1]/3.1-t*.10, t*.10, 5, 0); w2 = grid(p[..., 0]/.55+t*.62+w1, p[..., 1]/.8, t*.21, 4, 0)
            veil = (np.clip(.10+1.5*w1, 0, 1)*np.clip(.75+.9*w2, 0, 1.3)*(1-np.exp(-q[..., 0]*.16))*.30*smoke).astype(np.float32); veil = cv2.resize(cv2.GaussianBlur(veil, (0, 0), 1.5), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]; im = im*(1-veil)+veil*np.array([.225, .218, .212], np.float32)
        gust = float(weather.flurry(t)); light = float(np.interp(t, LIGHT_ARRIVES, [0, 1])); pale = np.array([.46, .505, .575], np.float32)+light*np.array([.10, .05, 0], np.float32); s_ = weather.carried(t); grow = lambda a, b_=1.2: cv2.resize(cv2.GaussianBlur(a.astype(np.float32), (0, 0), b_), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
        p = o+v*zz[..., None]; along, across = p@weather.TOWARDS, p[..., 0]*.54+p[..., 1]*.84
        if amount('drifting_snow'):          # loose snow snaking over the ground, in thin streams with the wind
            up = np.maximum(p[..., 2]-snow_height(p[..., 0], p[..., 1], False), 0); stream = grid(along*.55-s_*.9, across*2.6+.5*grid(along*.5-s_*.5, across*.7, t*.2, 3, 0), t*.35, 4, 0); stream = np.clip((stream-.02)*3.2, 0, 1)*np.exp(-up/.10)*(zz < 15)*np.clip((zz-.5)/1.2, 0, 1)
            m = grow((.10+.62*min(1, gust+.10*float(weather.wind(t))))*amount('drifting_snow')*stream*np.clip(zz/5, .35, 1), .8); im = im*(1-np.clip(m, 0, .7))+np.clip(m, 0, .7)*pale*1.05
        if gust > .01:          # powder in the air: sheets that sweep past at the speed of the wind and swallow what is far away
            sheet = 0
            for d_, wgt in ((1.1, .22), (2.8, .33), (6.5, .45)): p = o+v*d_; sheet = sheet+wgt*(zz > d_*.7)*np.clip(.55+1.8*grid((p@weather.TOWARDS)/(1.1*d_)-s_/(1.1*d_), p[..., 2]/(.5*d_)+(p[..., 0]*.54+p[..., 1]*.84)/(1.2*d_)+t*.25, d_+t*.3, 5, 0), 0, 1.7)
            m = np.clip(grow((1-np.exp(-(.035*zz.clip(0, 5)+.10*zz.clip(0, 16)*sheet)*1.15*gust))), 0, .80); im = im*(1-m)+m*pale
        if not amount('ground_fog'): return im
        f = (1-np.exp(-depth*.115*amount('ground_fog'))).astype(np.float32); f = cv2.resize(cv2.GaussianBlur(f, (0, 0), 1.2), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
        glow = float(np.interp(t, LIGHT_ARRIVES, [0, 1])); return im*(1-f)+f*(np.array([.50, .555, .64], np.float32)+glow*np.array([.17, .06, -.02], np.float32))
    away = np.hypot((np.arange(W)-W/2+.5)/(W/2), ((np.arange(H)-H/2+.5)/(H/2))[:, None]*.86).astype(np.float32); rim = smooth(.42, 1.22, away).astype(np.float32)
    frame_ = smooth(.45, 1.2, ((np.abs(np.arange(W)-W/2+.5)/(W/2))**3+(np.abs(np.arange(H)-H/2+.5)/(H/2))[:, None]**3)**(1/3)).astype(np.float32)          # same shape as the vignette
    def through_his_eyes(im, t):
        """Defocus that grows towards the edge of sight, a drifting focus, and for a moment after a jolt two images that do not meet."""
        im = im.astype(np.float32); dx, dy, share = vision.double_image(t)
        if share > .01: im = im*(1-share)+share*cv2.warpAffine(im, np.float32([[1, 0, dx*H], [0, 1, dy*H]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        want = np.hypot(vision.lost_focus(t), vision.edge_blur(t)*rim)*H; top = float(want.max())
        if top > .25:          # pick between a few blurred copies, pixel by pixel
            steps = [0.]+[s_ for s_ in (.6, 1.2, 2.4, 4.8, 9.6, 19.) if s_ < top*2]; stack = [im]+[cv2.GaussianBlur(im, (0, 0), s_) for s_ in steps[1:]]; out = np.zeros_like(im)
            pos = np.interp(want, steps, np.arange(len(steps))).astype(np.float32)
            for i_, a_ in enumerate(stack): out += a_*np.clip(1-np.abs(pos-i_), 0, 1)[..., None]
            im = out
        return im*(1-vision.dimmed_edges(t)*frame_)[..., None]
    grade = Grader(size, CONFIG['film_look'], project_path('cache', quality, f'film_look_{os.getpid()}'))
    still = load(hold) if hold else None
    def from_still(R):
        im, z = still; h, w = im.shape[:2]; f = h/2/np.tan(np.radians(HOLD_VFOV/2)); Rs = cam_matrix(HOLD_FRAME/FPS)[0]
        Hm = Kmat(f, w, h)@Rs.T@R@np.linalg.inv(Kmat(F, W, H)); return cv2.warpPerspective(im, Hm, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP), cv2.warpPerspective(z, Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    have = sorted(int(f[:4]) for f in os.listdir(frames_dir) if f[4:] == '.exr'); step = have[1]-have[0] if len(have) > 1 else 1
    frames = only or list(range(FIRST_FRAME, FRAME_COUNT, step))
    if png_dir:
        os.makedirs(png_dir, exist_ok=True)
    else:
        ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS/step), '-i', '-']+(['-ss', str(FIRST_FRAME/FPS), '-i', sound, '-c:a', 'aac', '-b:a', '256k'] if sound else [])
                              +['-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-movflags', '+faststart', '-shortest', out], stdin=subprocess.PIPE)
    SC, SHADE = np.array([.62, .69, .78], np.float32), np.array([.40, .375, .41], np.float32)          # airborne snow in the light, and in the shade he falls in
    for fr in frames:
        t = fr/FPS; R, o = cam_matrix(t); mix = np.clip((fr-HOLD_CUT)/14, 0, 1) if still else 0
        if mix < 1:
            im, z = load(os.path.join(frames_dir, f'{fr:04d}.exr')); im = im.copy(); im[..., 3] = cv2.GaussianBlur(np.clip(im[..., 3], 0, 1), (0, 0), .85)       # Cycles denoises colour but not coverage: speckled edges
            if im.shape[1] != W:
                up = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4); im = np.maximum(up+.35*(up-cv2.GaussianBlur(up, (0, 0), 1.6*W/im.shape[1])), 0); im[..., 3] = np.clip(up[..., 3], 0, 1); z = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
        if mix > 0: i2, z2 = from_still(R); im, z = (i2, z2) if mix >= 1 else (im*(1-mix)+i2*mix, z2)
        seam = cv2.resize(grid(sx_/S*3.1, sy_/S*9., 4.4, 4, 0), (W, H), interpolation=cv2.INTER_LINEAR)        # near snow melts into the far view by distance
        ze = cv2.erode(z, np.ones((5, 5), np.uint8)); keep = (1-smooth(9., 17., ze+3*seam))[..., None]; im = im*keep       # edges of near things follow the near thing
        bg = far.view(R, F, W, H, t); fd = float(np.exp(focus_log(t))); soft = .0012*F/fd*.55
        if soft > .4: bg = cv2.GaussianBlur(bg, (0, 0), soft)
        # the far view turns with his head during the exposure; everything near him was blurred by the renderer
        half = shutter(t)/2; sh = [cam_matrix(t+s_/FPS)[0] for s_ in (-half, half)]; mv = np.arccos(np.clip((np.trace(sh[0].T@sh[1])-1)/2, -1, 1))*F
        if mv > .8:
            n = int(min(41, 3+mv/1.5)); acc = np.zeros_like(bg); K_ = Kmat(F, W, H); Ki = np.linalg.inv(K_)
            for s_ in np.linspace(-half, half, n): acc += cv2.warpPerspective(bg, K_@R.T@cam_matrix(t+s_/FPS)[0]@Ki, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            bg = acc/n
        near_alpha = im[..., 3]; im = im[..., :3]+bg*(1-np.clip(im[..., 3:], 0, 1))
        if any(amount(k_) for k_ in ('ground_fog', 'battle_smoke', 'drifting_snow', 'snowstorm')): im = near_fog(im, z, np.clip(near_alpha, 0, 1), R, o, t)
        im = im.astype(np.float32).copy(); ta, tb = t-half/FPS, t+half/FPS; (Ra, oa), (Rb, ob) = cam_matrix(ta), cam_matrix(tb); pa, pb = flakes(ta), flakes(tb)
        xa, ya, da = project(pa, Ra, oa); xb, yb, db = project(pb, Rb, ob); ok = (da > .2) & (db > .2) & (np.abs(pa-pb).max(1) < 1) & (np.maximum(xa, xb) > -80) & (np.minimum(xa, xb) < W+80) & (np.maximum(ya, yb) > -80) & (np.minimum(ya, yb) < H+80); od = np.argsort(-da[ok])
        splat(im, z, *[q[ok][od].astype(np.float64) for q in (xa, ya, xb, yb, da, RAD)], float(np.exp(focus_log(t))), .0016, F, SC, .95*amount('snowfall'))
        gust = float(weather.flurry(t))
        if gust > .01:
            for (qa, qb, rad_, g_, cl) in ((driven(ta), driven(tb), RAD1, min(1, 1.25*gust), .26), (close_by(ta, o), close_by(tb, o), RAD2, .55*min(1, 1.3*gust), .11)):
                xa, ya, da = project(qa, Ra, oa); xb, yb, db = project(qb, Rb, ob); ok_ = (da > cl) & (db > cl) & (np.abs(qa-qb).max(1) < .5) & (np.maximum(xa, xb) > -80) & (np.minimum(xa, xb) < W+80) & (np.maximum(ya, yb) > -80) & (np.minimum(ya, yb) < H+80); od_ = np.argsort(-da[ok_]); splat(im, z, *[q[ok_][od_].astype(np.float64) for q in (xa, ya, xb, yb, da, rad_)], fd, .0016, F, SC*1.3, .95*g_, cl)
            xa, ya, da = project(flakes(ta), Ra, oa); xb, yb, db = project(flakes(tb), Rb, ob)
        if amount('ash'):          # a few flecks of ash among the snow: every 90th flake, darker, smaller, slower
            m_a = np.zeros(NFL, bool); m_a[::90] = True; e_ = np.nonzero(ok & m_a)[0]; splat(im, z, *[q[e_].astype(np.float64) for q in (xa+W*.07, ya, xb+W*.07, yb, da, RAD*.75)], fd, .0016, F, np.array([.05, .046, .042], np.float32), .8*amount('ash')*float(np.interp(t, [8, 13], [1, .2])))
        pa, pb, pr = spray.powder(ta, tb); dust = SHADE+(SC-SHADE)*float(np.interp(t, LIGHT_ARRIVES, [0, 1]))
        if len(pr):          # powder from the fall, streaked by its own motion and his
            x0_, y0_, d0_ = project(pa, Ra, oa); x1_, y1_, _ = project(pb, Rb, ob); ok = d0_ > .12; od = np.argsort(-d0_[ok]); splat(im, z, *[q[ok][od].astype(np.float64) for q in (x0_, y0_, x1_, y1_, d0_, pr*1.4)], fd, .0016, F, dust*1.05, .8)
        fp, fr_, fo = spray.puffs(t)
        if len(fp):
            q = 6; sw, sh_ = W//q, H//q; sz = cv2.resize(z, (sw, sh_), interpolation=cv2.INTER_AREA); x0_, y0_, d0_ = project(fp, R, o); ok = (d0_ > .15); clear = np.ones((sh_, sw), np.float32); gx, gy = np.meshgrid(np.arange(sw), np.arange(sh_))
            for a_, b_, d_, r_, o_ in zip(x0_[ok]/q, y0_[ok]/q, d0_[ok], fr_[ok], fo[ok]): clear *= 1-o_*min(1, d_/.5)*np.exp(-((gx-a_)**2+(gy-b_)**2)/(r_/d_*F/q)**2)*np.clip((sz-d_)/r_+.6, 0, 1)
            tex = np.clip(.95+1.3*grid(gx/sw*5-t*.8, gy/sw*5+t*.5, t*.9, 5, 0), .3, 1.5); m_ = cv2.resize(np.clip((1-clear)*tex, 0, .42).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]; im = im*(1-m_)+dust*.95*m_
        v = vapour(t)[..., None]; im = im+(np.array([.56, .585, .635], np.float32)-im)*np.clip(v*amount('breath_vapour'), 0, .55)
        im = through_his_eyes(im, t)
        out = grade(np.maximum(im, 0)*float(np.interp(t, [0, 6.4, 9.2, 14.5], EXPOSURE)), fr)
        if png_dir: cv2.imwrite(os.path.join(png_dir, f'{fr:04d}.png'), out)
        else: ff.stdin.write(out.tobytes())
    for e in ('.exr', '.png'):
        if os.path.exists(grade.path+e): os.remove(grade.path+e)
    if not png_dir:
        ff.stdin.close()
        if ff.wait(): raise RuntimeError('ffmpeg failed')
