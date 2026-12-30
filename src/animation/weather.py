"""The wind, and everything it carries. One gust curve drives snowfall, loose powder, haze and sound, so they always belong together.

Gentle at first, a flurry that builds while his legs fail, thickest as he reaches the ground, then it lets go and the mountains return."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from animation.collapse import FAIL, HEAD, HIP
from utils.helpers import CONFIG, DURATION, wander

_on = CONFIG['atmosphere']['snowstorm']; _k = _on['amount']*_on['enabled']
TOWARDS = np.array([.84, -.54, 0.])          # where the wind blows: from ahead on the left, across his face

# 0 still air .. 1 the height of the flurry
_flurry = PchipInterpolator([-2, 1.5, 2.3, 3.1, 3.9, FAIL+.2, 5.3, HIP, HEAD, 7.9, 9.0, 10.6, 13, 30], [0, .02, .13, .05, .16, .38, .80, .97, 1., .74, .40, .16, .05, 0])
_calm = PchipInterpolator([-2, 9, 13, DURATION, 30], [.34, .34, .24, .13, .10])          # the ordinary breeze, metres per second


def flurry(t): return _k*np.clip(_flurry(np.clip(t, -2, 30)), 0, 1)
def wind(t): return _calm(np.clip(t, -2, 30))*(1+.35*wander(t, 141, .5))+3.3*flurry(t)*(1+.22*wander(t, 142, 1.3))


_T = np.arange(-2.5, DURATION+3.5, 1/120); _S = np.concatenate([[0], np.cumsum((wind(_T[1:])+wind(_T[:-1]))/2/120)])
def carried(t): return np.interp(t, _T, _S)          # metres the air has moved so far


def haze(t):
    """How much the air itself hides, 1 = the ordinary clear-ish winter evening. It thins out slowly after the flurry."""
    return float(np.interp(t, [0, 3, 4.6, HIP, HEAD+.3, 8.6, 10.2, 12.5, 15.5, DURATION], [1.0, 1.0, 1.25, 1.8, 2.0, 1.85, 1.30, .78, .52, .44])) if _k else 1.15
