"""What his failing strength does to every movement: joints follow his intention late and weakly, carry on past it, and his balance is a
real, delayed struggle against tipping over. Small time-stepped simulations, run once and then read at any moment."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from utils.helpers import DURATION, wander

RATE = 240
_T = np.arange(-1.5, DURATION+1.5, 1/RATE)


def tone(t):
    """How firmly his muscles hold him, as the frequency (Hz) at which a joint answers."""
    return np.interp(t, [0, 2.4, 4.2, 5.2, 6.8, 8.2, 9.6, 11], [2.8, 2.5, 2.1, 1.9, 1.7, 1.45, 1.5, 1.6])


def embody(intent, stiffness=1., damping=.72, lead=.085):
    """The movement that results when a heavy body part is pulled towards `intent` by muscles of fading strength."""
    want = np.asarray(intent(_T+lead)); x = want[0].copy(); v = np.zeros_like(x); out = np.empty_like(want); w = 2*np.pi*tone(_T)*stiffness; dt = 1/RATE
    for i in range(len(_T)): v = v+(w[i]**2*(want[i]-x)-2*damping*w[i]*v)*dt; x = x+v*dt; out[i] = x
    f = CubicSpline(_T, out); return lambda t: f(np.clip(t, _T[0], _T[-1]))


def _balance():
    """Standing is balancing a stick: gravity tips him, reflexes arrive 0.16 s late and ever weaker. Returns lean (right, forward), degrees."""
    n = int(.16*RATE); a = 9.81/1.0; k = a*np.interp(_T, [0, 2., 3.4, 4.6], [1.75, 1.55, 1.30, 1.18]); d = np.interp(_T, [0, 2., 4.6], [3.0, 2.5, 1.7]); x = np.zeros((len(_T), 2)); v = np.zeros((len(_T), 2)); push = np.stack([wander(np.clip(_T, -1.5, DURATION), s, 1.7) for s in (141, 142)], 1)*np.interp(_T, [0, 2., 4.], [.16, .24, .34])[:, None]
    for i in range(1, len(_T)):
        j = max(i-1-n, 0); acc = a*np.sin(x[i-1])-k[i]*x[j]-d[i]*v[j]+push[i]*[1., .8]; v[i] = v[i-1]+acc/RATE; x[i] = x[i-1]+v[i]/RATE-.6*x[i-1]*max(abs(x[i-1]).max()-.05, 0)
    return CubicSpline(_T, np.degrees(x))


BALANCE = _balance()


def falls(before, t0, *keys, soft=.13):
    """Movement of a weight that nothing holds: from `before(t)` it speeds up towards each key. Where a key is marked as a contact
    (True as third entry) it arrives at full speed and the snow stops it within about `soft` seconds, giving way a little."""
    T, X, V = [t0], [np.atleast_1d(np.asarray(before(t0), float)).ravel()], [np.atleast_1d(np.asarray((before(t0+.01)-before(t0-.01))/.02, float)).ravel()]
    K = [(t, np.atleast_1d(np.asarray(x, float)), len(r) > 0 and r[0]) for t, x, *r in keys]
    for i, (t, x, hit) in enumerate(K):
        mean = (x-X[-1])/(t-T[-1]); after = (K[i+1][1]-x)/(K[i+1][0]-t) if i+1 < len(K) else 0*x
        if hit:
            v = np.clip(1.75*mean-.45*V[-1], -2.2*np.abs(mean), 2.2*np.abs(mean)); T.append(t); X.append(x); V.append(v); T.append(t+soft); X.append(x+v*soft*.42); V.append(.10*v)
        else: T.append(t); X.append(x); V.append(np.where(mean*after > 0, 2*mean*after/(mean+after+1e-12), 0.))
    f = CubicHermiteSpline(T, X, V); end = X[-1]
    return lambda t: np.ravel(before(t)) if t < t0 else (f(t) if t < T[-1] else end)


def _vec(R): a = np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)); k = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])/2; return k if a < 1e-5 else k*a/np.sin(a)
def _rot(v): a = np.linalg.norm(v); k = v/(a+1e-12); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K


def hang(aim, neck, firmness, rate=120):
    """The head as a weight on the neck. `aim(t)`: orientation the neck pulls it towards. `neck(t)`: where the neck is. When his chest
    is stopped or thrown, the head carries on. Returns the orientation at any time, as an interpolator over rotation matrices."""
    ts = np.arange(-1.2, DURATION+.6, 1/rate); A = [aim(t) for t in ts]; p = np.array([neck(t) for t in ts]); acc = np.gradient(np.gradient(p, 1/rate, axis=0), 1/rate, axis=0); acc = np.stack([np.convolve(acc[:, i], np.ones(5)/5, 'same') for i in range(3)], 1)
    R = A[0]; w = np.zeros(3); out = [R]
    for i in range(1, len(ts)):
        f = 2*np.pi*firmness(ts[i]); turn = _vec(A[i]@A[i-1].T)*rate; up = R[:, 2]*.10+R[:, 1]*.03          # from the neck joint to the middle of the helmet
        w = w+(f*f*_vec(A[i]@R.T)-1.2*f*(w-.45*turn)-np.cross(up, acc[i])*float(np.interp(ts[i], [.2, .8, 4.2, 4.8, 8, 9], [0, 2.2, 2.2, 5., 5., 0])))/rate; R = _rot(w/rate)@R; out.append(R)
    def at(t):
        x = np.clip((t-ts[0])*rate, 0, len(ts)-1.001); i = int(x); return _rot(_vec(out[i+1]@out[i].T)*(x-i))@out[i]
    return at
