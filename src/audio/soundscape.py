"""Sound, fully synthesised: breath heard from inside a helmet, plate and mail shifting, mountain wind, snowfall.
Breath timing comes from animation/breathing.py, so picture and sound share one performance."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt
from animation.breathing import BREATHS
from animation.collapse import HAND_L, HAND_R, HEAD, HIP, KNEES, SHOULDER, STEPS, TOPPLE
from utils.helpers import DURATION, wander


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
    open_ = np.interp(t, [0, 4, 5.4, SHOULDER, 7.4, 9.5, 12.5, DURATION], [.18, .18, .15, .07, .10, .25, .36, .34]); W *= open_[:, None]      # the world opens up as he looks out

    # ---- snowfall: minute ticks and a soft hush
    S = np.zeros((N, 2)); hush = hp(noise(), 6000)*.004; S += np.stack([hush, np.roll(hush, 977)], 1)
    for _ in range(900):
        i = rng.integers(0, N-2000); L = rng.integers(120, 700); g = hp(noise(L+200), rng.uniform(3000, 8000))[200:]*np.exp(-np.arange(L)/(L*.18))*rng.uniform(.002, .014); S[i:i+L] += pan(g, rng.uniform(-1, 1))
    S *= np.interp(t, [0, 7, 10.5, DURATION], [.5, .5, 1.2, 1.35])[:, None]

    # ---- breath: turbulent noise through throat formants, muffled by steel and wool
    B = np.zeros(N)
    def formants(x, F): return sum(g*bp(x, f*(1-q), f*(1+q), 1) for f, q, g in F)
    for k, (s, i, e, d) in enumerate(BREATHS):
        weak = np.clip(1.15-d, 0, 1)
        for kind, st, L in (('in', s, i), ('ex', s+i+.04, e)):
            n = int(L*1.12*SR); u = np.linspace(0, 1, n); x = noise(n)
            if kind == 'in': env = np.sin(np.pi*u**.75)**1.3; y = formants(x, [(780, .30, .8), (1750, .25, .9), (3100, .3, .55)])*.72
            else: env = np.minimum(1, u/.07)**1.2*(1-u)**1.5*1.25; y = formants(x, [(430, .38, 1.5), (980, .32, 1.0), (2100, .3, .35)])
            rag = 1+(.55*(1-weak)+.15)*np.interp(np.arange(n), np.linspace(0, n, int(L*24)+2), rng.normal(0, .5, int(L*24)+2)); y = y*env*np.clip(rag, .15, 2)
            if kind == 'ex' and d > .55:        # strained voice and a wet rattle under the early exhales
                f = 88-14*u+3*np.interp(u, np.linspace(0, 1, 14), rng.normal(size=14)); ph = 2*np.pi*np.cumsum(f)/SR; v = sum(np.sin(h*ph+h)/h**1.25 for h in range(1, 14)); v = formants(v, [(420, .35, 1.), (900, .25, .5)])
                y = y/np.abs(y).max()+v/np.abs(v).max()*.34*np.clip(np.sin(np.pi*np.minimum(1, u*1.7)), 0, 1)*(d-.45)
                cr = np.zeros(n); q = rng.integers(0, n, int(L*46)); cr[q] = rng.normal(size=len(q)); y += bp(cr, 500, 1900)*4.*(d-.5)*env
            y = y/np.abs(y).max()*env.max(); j = int(st*SR); a, b = max(j, 0), min(j+n, N)
            if b > a: B[a:b] += y[a-j:b-j]*d**1.25*(.62 if kind == 'in' else 1.)
    inside = lp(B, 1500, 2)*1.25+B*.16; ir = np.exp(-np.arange(int(.05*SR))/(.009*SR))*noise(int(.05*SR)); ir[0] = 6; ir /= np.sqrt((ir**2).sum()); inside = fftconvolve(inside, ir)[:N]
    B = norm(inside)*.62

    # ---- heartbeat, felt more than heard; it slows and is gone before the last breath
    H = np.zeros(N); T = .25; per = .62
    while T < 15.4:
        for off, g in ((0, 1.), (.21, .6)):
            j = int((T+off)*SR); n = int(.18*SR); u = np.arange(n)/SR
            if j+n < N: H[j:j+n] += g*np.sin(2*np.pi*(46+22*np.exp(-u*40))*u)*np.exp(-u*24)*np.minimum(1, u/.006)
        per = np.interp(T, [0, 4.5, 7, 10.5, 15], [.60, .50, .60, .98, 1.75]); T += per
    H *= np.interp(t, [0, 3.5, 5.4, 6.5, 8.2, 11, 14.5, 15.8], [.20, .25, .34, .44, .36, .15, .05, 0])

    # ---- armour: struck-plate modes, mail rustle, leather creak
    A = np.zeros((N, 2))
    def plate_hit(at, g, f0, p, dec=.10):
        n = int(.6*SR); u = np.arange(n)/SR; x = np.zeros(n)
        for k in range(11): f = f0*(1+k*.62+rng.uniform(-.12, .12)); x += np.sin(2*np.pi*f*u+rng.uniform(0, 6))*np.exp(-u/(dec/(1+.35*k)))*rng.uniform(.3, 1)/(1+k*.22)
        x += bp(noise(n), 1500, 7000)*np.exp(-u/.007)*1.2; x *= np.minimum(1, u/.0012); j = int(at*SR)
        if 0 <= j < N-n: A[j:j+n] += pan(x*g*.10, p)
    def rustle(at, L, g, p):
        n = int(L*SR); u = np.linspace(0, 1, n); x = np.zeros(n); q = rng.integers(0, n, int(L*330)); x[q] = rng.exponential(1, len(q))*rng.choice([-1, 1], len(q)); x = bp(x, 3200, 9500, 1)*np.sin(np.pi*u)**1.2; j = int(at*SR); b = min(j+n, N); a = max(j, 0); A[a:b] += pan(x*g, p)[a-j:b-j]
    def creak(at, L, g, p):
        n = int(L*SR); u = np.linspace(0, 1, n); r = np.cumsum(38+70*u+12*np.sin(u*9))/SR; x = np.diff(np.floor(r), prepend=0.); x = bp(x, 350, 1900, 1)*np.sin(np.pi*u); j = int(at*SR); A[j:j+n] += pan(x*g*3, p)
    for s, i, e, d in BREATHS:
        if s > 0: rustle(s, i+.2, .20*d**1.6, rng.uniform(-.3, .3)); plate_hit(s+i*.8, .16*d**2, rng.uniform(900, 1300), rng.uniform(-.3, .3), .05)
    for k in range(24): plate_hit(rng.uniform(.3, 4.9), rng.uniform(.03, .10), rng.uniform(1300, 2500), .25, .035)          # trembling fingers on the breastplate
    def thud(at, g, p, low, L=.42):       # weight arriving in deep snow
        j = int(at*SR); n = int(L*SR); u = np.arange(n)/SR; A[j:j+n] += pan((lp(noise(n), low)*np.exp(-u/.075)*2.2+np.sin(2*np.pi*(38+30*np.exp(-u*30))*u)*np.exp(-u/.07)*.9+bp(noise(n), 1500, 6000)*np.exp(-u/.13)*.26)*np.minimum(1, u/.004)*g, p)
    def crunch(at, L, g, p):              # a boot pressing down through crust and packed snow
        n = int(L*SR); u = np.linspace(0, 1, n); x = np.zeros(n); q = (rng.beta(1.6, 2.6, int(L*620))*n).astype(int); x[q] = rng.exponential(1, len(q))*rng.choice([-1, 1], len(q)); x = bp(x, 700, 5200, 1)*np.sin(np.pi*u**.7)**1.1+bp(noise(n), 300, 1300)*.35*np.sin(np.pi*u**.6)**1.5; j = int(at*SR); A[j:j+n] += pan(x*g, p)
    for k, (side, a, b, *_) in enumerate(STEPS):
        p = .22 if side == 'r' else -.22; crunch(b-.05, .46, .50, p); thud(b, .20, p, 700, .28); crunch(a-.06, .26, .18, p); rustle(a, .7, .34, p); plate_hit(b+.03, .20+.04*(k == 2), 760+90*k, p, .07); plate_hit(b+.11, .10, 1500, -p, .04); creak(a+.1, .45, .35, p)
    for k in range(16): plate_hit(3.35+k*.062+rng.uniform(0, .04), .06+.011*k, rng.uniform(700, 1700), rng.uniform(-.5, .5), .05)      # legs shaking under him
    creak(3.55, .6, .7, -.1); rustle(3.45, 1.0, .55, 0)
    thud(KNEES, .85, .15, 480, .55); thud(KNEES+.05, .7, -.15, 520, .5); crunch(KNEES-.03, .5, .7, 0); plate_hit(KNEES, .75, 420, .2, .13); plate_hit(KNEES+.05, .55, 700, -.2, .09); rustle(KNEES-.02, .7, .9, 0)
    creak(TOPPLE, .5, .6, .2); rustle(TOPPLE+.15, .7, .8, .2)
    thud(HAND_R, .55, .5, 620, .4); crunch(HAND_R-.02, .40, .75, .5); plate_hit(HAND_R, .45, 620, .5, .08)
    thud(HIP, .95, .2, 420, .6); plate_hit(HIP, .60, 380, .2, .13); crunch(HIP-.02, .45, .6, .2); thud(SHOULDER, 1.05, .3, 380, .65); plate_hit(SHOULDER, .85, 460, .3, .15); plate_hit(SHOULDER+.04, .5, 830, .1, .09); crunch(SHOULDER-.02, .6, .9, .3)
    thud(HEAD, .75, .1, 300, .5); plate_hit(HEAD, .55, 560, 0, .20); thud(HAND_L, .35, -.5, 620, .4); plate_hit(HAND_L, .35, 760, -.5, .07); rustle(HIP, 1.3, 1., .1)
    for k in range(9): plate_hit(HEAD+.25+k*.12+rng.uniform(0, .07), .10*(1-k/10), rng.uniform(900, 1900), rng.uniform(-.4, .4), .05)       # settling
    crunch(8.45, .55, .30, .15); creak(8.6, .7, .35, .1); crunch(9.6, .8, .20, 0); creak(10.2, .7, .22, 0); rustle(14.8, 1.4, .10, 0)      # snow under the back of his helmet as his head turns
    A = np.stack([lp(A[:, 0], 5200, 1), lp(A[:, 1], 5200, 1)], 1)

    near = np.interp(t, [0, 8, 12, DURATION], [1, 1, .92, .88]); mix = W*.80+S+pan(B*near*1.02, 0)+pan(H, 0)+A*.85
    ir = np.stack([hp(noise(int(1.6*SR)), 300)*np.exp(-np.arange(int(1.6*SR))/(.35*SR)) for _ in (0, 1)], 1); ir /= np.sqrt((ir**2).sum(0)); wet = np.stack([fftconvolve(A[:, c]+.12*B, ir[:, c])[:N] for c in (0, 1)], 1); mix += wet*.10
    mix *= np.clip(t/.35, 0, 1)[:, None]*np.interp(t, [0, DURATION-1.0, DURATION], [1, 1, .0])[:, None]**.8
    mix = np.tanh(mix/np.percentile(np.abs(mix), 99.95)*.95)*.84
    wavfile.write(path, SR, (mix*32767).astype(np.int16))
