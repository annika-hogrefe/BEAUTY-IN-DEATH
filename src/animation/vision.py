"""What his eyes still manage. Optical failings only: focus that wanders, edges that soften, a moment where the two eyes no longer agree.

Every value is a fraction of the picture height, so preview and final look alike."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from animation.collapse import HAND_R, HEAD, HIP, KNEE_DOWN_L, KNEE_DOWN_R, SHOULDER
from utils.helpers import CONFIG, DURATION, wander


def _k(name): c = CONFIG['vision'][name]; return c['amount']*c['enabled']


_edge = PchipInterpolator([-2, 1.4, 3., 4.3, 5.4, HEAD, 8.4, 11, 14, 17, 30], [.0004, .0006, .0022, .0034, .0052, .0068, .0056, .0032, .0024, .0030, .0036])
_lost = PchipInterpolator([-2, 2.0, 2.45, 2.95, 3.5, 3.95, 4.35, 5.0, 6.2, HEAD, HEAD+.45, 8.3, 8.9, 9.5, 10.6, 12.2, 13.1, 14.2, 16.2, 17.4, 18.4, 30], [0, 0, .0010, .0004, .0002, .0016, .0008, .0012, .0018, .0034, .0044, .0024, .0010, .0020, .0004, .0001, .0009, .0001, .0002, .0011, .0004, .0009])


def _shock(t):
    """Contacts jolt his sight for a moment."""
    return sum(g*np.exp(-(t-a)/.16)*(1-np.exp(-(t-a)/.02)) for a, g in ((KNEE_DOWN_R, .55), (KNEE_DOWN_L, .45), (HAND_R, .15), (HIP, .45), (SHOULDER, .8), (HEAD, 1.)) if t > a)


def edge_blur(t): return _k('peripheral_softness')*float(_edge(np.clip(t, -2, 30)))
def lost_focus(t): return _k('focus_drift')*max(0., float(_lost(np.clip(t, -2, 30)))*(1+.25*float(wander(t, 151, 1.1))))+_k('disturbance')*.0040*_shock(t)
def double_image(t):
    """Offset between what the two eyes see, and how much of it he notices."""
    s = min(1., _shock(t)); w = float(np.interp(t, [5, HEAD, 8.2, 9.8], [0, .30, .22, 0])); a = _k('disturbance')*max(s*.42, w)
    return .010*(.35+.65*s)*(1+.4*float(wander(t, 152, 1.6))), .0032*float(wander(t, 153, 1.2)), min(.45, a)
def dimmed_edges(t): return _k('peripheral_softness')*float(np.interp(t, [0, 3, 5.4, HEAD, 9, 12, DURATION], [0, .03, .08, .13, .07, 0, 0]))          # on top of the even vignette, only around the fall
