"""Sound, fully synthesised: breath heard from inside a helmet, plate and mail shifting, mountain wind, snowfall.
Breath timing comes from animation/breathing.py, so picture and sound share one performance."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt
from animation.breathing import BREATHS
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
    open_ = np.interp(t, [0, 8, 11.5, 15, 21], [.15, .17, .27, .34, .30]); W *= open_[:, None]      # the world opens up as he looks out

    # ---- snowfall: minute ticks and a soft hush
    S = np.zeros((N, 2)); hush = hp(noise(), 6000)*.004; S += np.stack([hush, np.roll(hush, 977)], 1)
    for _ in range(900):
        i = rng.integers(0, N-2000); L = rng.integers(120, 700); g = hp(noise(L+200), rng.uniform(3000, 8000))[200:]*np.exp(-np.arange(L)/(L*.18))*rng.uniform(.002, .014); S[i:i+L] += pan(g, rng.uniform(-1, 1))
    S *= np.interp(t, [0, 9, 14, 21], [.5, .6, 1.2, 1.3])[:, None]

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
    while T < 17.2:
        for off, g in ((0, 1.), (.21, .6)):
            j = int((T+off)*SR); n = int(.18*SR); u = np.arange(n)/SR
            if j+n < N: H[j:j+n] += g*np.sin(2*np.pi*(46+22*np.exp(-u*40))*u)*np.exp(-u*24)*np.minimum(1, u/.006)
        per = np.interp(T, [0, 6, 12, 17], [.66, .60, .95, 1.6]); T += per
    H *= np.interp(t, [0, 7, 12, 16.5, 17.5], [.20, .26, .15, .04, 0])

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
    for k in range(30): plate_hit(rng.uniform(.3, 6.4), rng.uniform(.03, .13), rng.uniform(1300, 2500), .25, .035)          # trembling fingers on the breastplate
    creak(1.0, .5, .5, .2); creak(4.0, .6, .5, .1); creak(9.3, .8, .4, -.1); creak(11.7, .6, .3, 0)
    for k in range(9): plate_hit(6.25+k*.085+rng.uniform(0, .03), .10+.03*k, rng.uniform(800, 1500), .2+.05*k, .06)          # gauntlet scraping off the plate
    plate_hit(7.05, .75, 620, .5, .16); rustle(6.3, 1.1, .5, .4); plate_hit(7.93, .34, 480, .6, .05)
    j = int(7.9*SR); n = int(.42*SR); u = np.arange(n)/SR; A[j:j+n] += pan((lp(noise(n), 700)*np.exp(-u/.06)*1.4+bp(noise(n), 1800, 6000)*np.exp(-u/.10)*.22)*.55, .5)     # hand into snow
    rustle(8.8, 1.8, .16, -.1); rustle(12.2, 1.6, .12, 0)
    A = np.stack([lp(A[:, 0], 5200, 1), lp(A[:, 1], 5200, 1)], 1)

    near = np.interp(t, [0, 10, 14.5, 21], [1, 1, .9, .85]); mix = W*.80+S+pan(B*near*1.02, 0)+pan(H, 0)+A*.85
    ir = np.stack([hp(noise(int(1.6*SR)), 300)*np.exp(-np.arange(int(1.6*SR))/(.35*SR)) for _ in (0, 1)], 1); ir /= np.sqrt((ir**2).sum(0)); wet = np.stack([fftconvolve(A[:, c]+.12*B, ir[:, c])[:N] for c in (0, 1)], 1); mix += wet*.10
    mix *= np.clip(t/.35, 0, 1)[:, None]*np.interp(t, [0, 19.9, 21], [1, 1, .0])[:, None]**.8
    mix = np.tanh(mix/np.percentile(np.abs(mix), 99.95)*.95)*.84
    wavfile.write(path, SR, (mix*32767).astype(np.int16))
