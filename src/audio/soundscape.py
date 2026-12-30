"""Sound, fully synthesised, as he hears it himself: breath inside a helmet, wool and mail shifting, soft snow, a little wind.
Nothing announces the fall. Wind rises with the flurry and lets go again. His knees strike the ground under the snow with a dull, dry thud;
the rest of his weight arrives as pressure and friction, heavy, soft and muffled.
Breath timing comes from animation/breathing.py, so picture and sound share one performance."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt
from animation import weather
from animation.breathing import BREATHS
from animation.collapse import FAIL, HEAVY, FOLD_L, FOLD_R, HAND_L, HAND_R, HEAD, HIP, KNEE_DOWN_L, KNEE_DOWN_R, SHOULDER, STEPS, TOPPLE
from utils.helpers import DURATION, FIRST_FRAME, FPS, wander


def build_soundscape(path):
    """Synthesise the whole track and write it as a 48 kHz stereo WAV."""
    SR = 48000; N = int(SR*DURATION); t = np.arange(N)/SR; rng = np.random.default_rng(5)
    noise = lambda n=N: rng.normal(size=n)
    def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'band', fs=SR, output='sos'), x)
    def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
    def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x)
    def slow(rate, seed, lo=0., hi=1.): w = wander(t, seed, rate); return lo+(hi-lo)*np.clip(.5+.5*w, 0, 1)
    norm = lambda x: x/np.max(np.abs(x))
    def pan(x, p): return np.stack([x*np.cos((p+1)*np.pi/4), x*np.sin((p+1)*np.pi/4)], 1)*1.2

    # ---- wind: broad body, a hollow moan that drifts in pitch, thin air across the ridge
    def wind(seed):
        r = np.random.default_rng(seed); n = r.normal(size=N); g = .35+.65*slow(.5, seed, 0, 1)*slow(.23, seed+1, .3, 1.); body = lp(n, 380)*3.2*g
        moan = np.zeros(N)
        for k, f0 in enumerate((210, 322, 470)):       # resonances with moving centre, by crossfading fixed bands
            c = slow(.33, seed+5+k); moan += (bp(n, f0*.93, f0*1.05)*c+bp(n, f0*1.08, f0*1.22)*(1-c))*(1.6/(k+1))*slow(.4, seed+9+k, .1, 1)
        return body+moan*.9+bp(n, 1500, 5200)*.10*g*g
    W = np.stack([wind(100), wind(200)], 1); W /= np.abs(W).max(); W = W+.35*W[:, ::-1]
    T_ = np.arange(0, DURATION+.1, .05); gust = np.interp(t, T_, [float(weather.flurry(q)) for q in T_]); calm = np.interp(t, [0, 4, 8.5, 11, 14.5, DURATION], [.17, .16, .20, .19, .14, .08])
    sift = bp(noise(), 2600, 7800, 1)*(.4+.6*slow(5., 61, 0, 1))*gust**1.3*.030          # fine snow driven against steel
    W = W*(calm+.24*gust)[:, None]+np.stack([sift, np.roll(sift, 1331)], 1)          # wind and picture follow the same gust

    # ---- snowfall: minute ticks and a soft hush
    S = np.zeros((N, 2)); hush = hp(noise(), 6000)*.004; S += np.stack([hush, np.roll(hush, 977)], 1)
    for _ in range(900):
        i = rng.integers(0, N-2000); L = rng.integers(120, 700); g = hp(noise(L+200), rng.uniform(3000, 8000))[200:]*np.exp(-np.arange(L)/(L*.18))*rng.uniform(.002, .014); S[i:i+L] += pan(g, rng.uniform(-1, 1))
    S *= np.interp(t, [0, 8, 11, DURATION], [.6, .6, 1.2, 1.45])[:, None]

    # ---- breath: turbulent noise through throat formants, muffled by steel and wool
    B = np.zeros(N)
    def formants(x, F): return sum(g*bp(x, f*(1-q), f*(1+q), 1) for f, q, g in F)
    for k, (s, i, e, d) in enumerate(BREATHS):
        weak = np.clip(1.15-d, 0, 1)
        for kind, st, L in (('in', s, i), ('ex', s+i+.04, e)):
            n = int(L*1.12*SR); u = np.linspace(0, 1, n); x = noise(n)
            if kind == 'in': env = np.sin(np.pi*u**.75)**1.3; y = formants(x, [(780, .30, .8), (1750, .25, .9), (3100, .3, .55)])*.72
            else: env = np.sin(np.pi*np.minimum(u/.32, 1)/2)**1.3*(1-u)**1.3*1.55; y = formants(x, [(430, .38, 1.5), (980, .32, 1.0), (2100, .3, .35)])
            rag = 1+(.55*(1-weak)+.15)*np.interp(np.arange(n), np.linspace(0, n, int(L*24)+2), rng.normal(0, .5, int(L*24)+2)); y = y*env*np.clip(rag, .15, 2)
            if kind == 'ex' and d > .45:        # only a trace of voice and wetness under the exhales
                f = 88-14*u+3*np.interp(u, np.linspace(0, 1, 14), rng.normal(size=14)); ph = 2*np.pi*np.cumsum(f)/SR; v = sum(np.sin(h*ph+h)/h**1.25 for h in range(1, 14)); v = formants(v, [(420, .35, 1.), (900, .25, .5)])
                y = y/np.abs(y).max()+v/np.abs(v).max()*.09*np.clip(np.sin(np.pi*np.minimum(1, u*1.7)), 0, 1)*(d-.45)
                cr = np.zeros(n); q = rng.integers(0, n, int(L*46)); cr[q] = rng.normal(size=len(q)); y += bp(cr, 500, 1900)*1.3*max(d-.5, 0)*env
            y = y/np.abs(y).max()*env.max(); j = int(st*SR); a, b = max(j, 0), min(j+n, N)
            if b > a: B[a:b] += y[a-j:b-j]*d*(.66 if kind == 'in' else .9)
    inside = lp(B, 1500, 2)*1.25+B*.16; ir = np.exp(-np.arange(int(.05*SR))/(.009*SR))*noise(int(.05*SR)); ir[0] = 6; ir /= np.sqrt((ir**2).sum()); inside = fftconvolve(inside, ir)[:N]
    B = norm(inside)*.62

    # ---- armour: struck-plate modes, mail rustle, leather creak
    A = np.zeros((N, 2))
    def plate_hit(at, g, f0, p, dec=.10):
        n = int(.6*SR); u = np.arange(n)/SR; x = np.zeros(n)
        for k in range(11): f = f0*(1+k*.62+rng.uniform(-.12, .12)); x += np.sin(2*np.pi*f*u+rng.uniform(0, 6))*np.exp(-u/(dec/(1+.35*k)))*rng.uniform(.3, 1)/(1+k*.22)
        x += bp(noise(n), 1500, 7000)*np.exp(-u/.007)*1.2; x *= np.minimum(1, u/.0012); j = int(at*SR)
        if 0 <= j < N-n: A[j:j+n] += pan(x*g*.10, p)
    low = np.zeros((N, 2)); own = np.random.default_rng(66)
    def dull(at, g, p, f0, dec):          # weight stopped by frozen ground under soft snow: short, dark, no ring and no tail
        n = int(.45*SR); u = np.arange(n)/SR; x = np.sin(2*np.pi*f0*(u+.012*(1-np.exp(-u/.018))*1.6))*np.exp(-u/dec)+.75*norm(bp(own.normal(size=n), 85, 330))*np.exp(-u/(dec*.62))
        x = lp(x*np.minimum(1, u/.006), 420); j = int(at*SR); low[j:j+n] += pan(x*g, p*.5)
    def rustle(at, L, g, p):
        n = int(L*SR); u = np.linspace(0, 1, n); x = np.zeros(n); q = rng.integers(0, n, int(L*330)); x[q] = rng.exponential(1, len(q))*rng.choice([-1, 1], len(q)); x = bp(x, 3200, 9500, 1)*np.sin(np.pi*u)**1.2; j = int(at*SR); b = min(j+n, N); a = max(j, 0); A[a:b] += pan(x*g, p)[a-j:b-j]
    def creak(at, L, g, p):
        n = int(L*SR); u = np.linspace(0, 1, n); r = np.cumsum(38+70*u+12*np.sin(u*9))/SR; x = np.diff(np.floor(r), prepend=0.); x = bp(x, 350, 1900, 1)*np.sin(np.pi*u); j = int(at*SR); A[j:j+n] += pan(x*g*3, p)
    def press(at, L, g, p, soft=1.):       # a body settling into deep snow: air and crystals being squeezed, slow in, slow out
        n = int(L*SR); u = np.linspace(0, 1, n); env = np.sin(np.pi*u**.62)**1.6; x = np.zeros(n); q = (rng.beta(1.7, 2.4, int(L*420))*n).astype(int); x[q] = np.minimum(rng.exponential(1, len(q)), 2.2)*rng.choice([-1, 1], len(q))
        y = bp(noise(n), 170, 620, 1)*.34*env+bp(x, 500, 2600/soft, 1)*env**1.2; j = int((at-.18*L)*SR); A[j:j+n] += pan(y*g, p)
    def crunch(at, L, g, p):              # a boot pressing down through crust and packed snow
        n = int(L*SR); u = np.linspace(0, 1, n); x = np.zeros(n); q = (rng.beta(1.6, 2.6, int(L*620))*n).astype(int); x[q] = rng.exponential(1, len(q))*rng.choice([-1, 1], len(q)); x = bp(x, 700, 4200, 1)*np.sin(np.pi*u**.7)**1.1+bp(noise(n), 300, 1300)*.25*np.sin(np.pi*u**.6)**1.5; j = int(at*SR); A[j:j+n] += pan(x*g, p)
    def cloth(at, L, g, p):               # wool and leather sliding
        n = int(L*SR); u = np.linspace(0, 1, n); y = bp(noise(n), 500, 2400, 1)*np.sin(np.pi*u)**1.5*(.6+.4*np.interp(u, np.linspace(0, 1, int(L*9)+2), rng.random(int(L*9)+2))); j = int(at*SR); b = min(j+n, N); A[j:b] += pan(y*g*.16, p)[:b-j]
    for s, i, e, d in BREATHS:
        if s > 0: rustle(s, i+.2, .09*d**1.6, rng.uniform(-.3, .3)); cloth(s, i+e*.6, .22*d, 0); plate_hit(s+i*.8, .035*d**2, rng.uniform(900, 1300), rng.uniform(-.3, .3), .05)
    for k in range(16): plate_hit(rng.uniform(.3, 4.3), rng.uniform(.012, .035), rng.uniform(1300, 2500), .25, .035)          # trembling fingers on the breastplate
    for k, ((side, a, b, *_), w) in enumerate(zip(STEPS, HEAVY)):
        p = .22 if side == 'r' else -.22; crunch(b-.07, .50, .27*w, p); crunch(a-.06, .26, .09*w, p); rustle(a, .7, .16*w, p); cloth(a, .8, .30*w, p); plate_hit(b+.03, .055*w, 760+90*(k % 2), p, .06); dull(b, .16*w**2, p, 78, .055); creak(a+.1, .45, .12*w, p)
    # a knee gives and is caught; then nothing catches him
    cloth(2.92, .6, .38, .2); creak(3.0, .5, .15, .1); plate_hit(3.08, .045, 980, .2, .05); cloth(3.76, .6, .34, -.2); creak(3.84, .5, .13, -.1); rustle(FOLD_R[0]-.1, .9, .22, 0); cloth(FAIL, .8, .62, 0); creak(FOLD_L[0], .5, .20, .1); plate_hit(4.78, .045, 1320, .2, .05)
    dull(KNEE_DOWN_R, 1., .15, 66, .085); dull(KNEE_DOWN_L, .72, -.18, 74, .075); press(KNEE_DOWN_R, .50, .74, .15, 1.2); plate_hit(KNEE_DOWN_R+.03, .10, 690, .2, .07); press(KNEE_DOWN_L, .52, .62, -.18, 1.2); plate_hit(KNEE_DOWN_L+.03, .075, 930, -.2, .06); rustle(KNEE_DOWN_R-.03, .7, .24, 0)
    cloth(TOPPLE, .8, .60, .2); press(HAND_R, .42, .46, .45); plate_hit(HAND_R+.03, .065, 1080, .4, .05); press(HIP, .70, .62, .2, 1.5); plate_hit(HIP+.04, .075, 620, .2, .07); rustle(HIP, .8, .22, .1)
    cloth(6.2, .9, .62, .1); creak(6.3, .5, .18, .1); press(SHOULDER, .95, .82, .25, 1.7); plate_hit(SHOULDER+.04, .10, 560, .3, .09); plate_hit(SHOULDER+.15, .045, 1180, .1, .05); press(HEAD, .75, .52, .05, 1.8); plate_hit(HEAD+.04, .045, 740, 0, .08); press(HAND_L, .40, .24, -.45); rustle(6.9, 1.0, .20, 0)
    for at, g, f0, p in ((7.42, .035, 1350, -.3), (7.75, .022, 1700, .2), (8.35, .015, 1500, -.1)): plate_hit(at, g, f0, p, .05)       # settling
    press(7.65, .7, .16, .1, 1.5); press(9.35, 1.3, .12, 0, 1.5); press(10.6, 1.2, .09, 0, 1.5); creak(10.4, .8, .06, 0); rustle(14.4, 1.4, .05, 0)      # snow under the back of his helmet as his head turns
    A = np.stack([hp(lp(A[:, 0], 3600, 1), 110), hp(lp(A[:, 1], 3600, 1), 110)], 1)

    mix = W*.80+S+pan(B*.86, 0)+A*1.45+low*.60
    ir = np.stack([hp(noise(int(1.6*SR)), 300)*np.exp(-np.arange(int(1.6*SR))/(.35*SR)) for _ in (0, 1)], 1); ir /= np.sqrt((ir**2).sum(0)); wet = np.stack([fftconvolve(A[:, c]+.12*B, ir[:, c])[:N] for c in (0, 1)], 1); mix += wet*.05
    mix *= np.clip((t-FIRST_FRAME/FPS)/.25, 0, 1)[:, None]*np.interp(t, [0, DURATION-1.0, DURATION], [1, 1, .0])[:, None]**.8
    mix = mix*(.052/np.sqrt((mix**2).mean())); mix = np.tanh(mix/.7)*.7          # a quiet track: nothing is pushed against the ceiling
    wavfile.write(path, SR, (mix*32767).astype(np.int16))
