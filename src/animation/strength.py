"""What his failing strength does to every movement: joints follow his intention late and weakly, carry on past it, and his balance is a
real, delayed struggle against tipping over. Small time-stepped simulations, run once and then read at any moment."""
import numpy as np
from scipy.interpolate import CubicSpline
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
