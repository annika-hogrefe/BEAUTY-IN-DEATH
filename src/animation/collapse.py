"""The performance, as plain key tables: he stands wounded, his legs fail, he falls into the snow, and he lifts his head once more.

Times are seconds. Every channel drives the skeleton; nothing here moves the camera directly except where he turns his head."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from utils.helpers import CONFIG


def channel(*keys):
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1:]); return lambda t: f(np.clip(t, k[0, 0], k[-1, 0]))


# moments of contact: (time, x, y in body coordinates, strength)
SEAT, HAND, SHOULDER, HEAD = 6.78, 6.86, 7.52, 7.66
IMPACTS = [(HAND, .50, .02, .40), (SEAT, .05, -.40, 1.0), (SHOULDER, .22, -.88, .9), (6.62, .10, .32, .3), (7.95, .62, -.52, .3)]

LIGHT_ARRIVES = (13.4, 17.3)                            # low sun reaches the slope he lies on

# pelvis centre: x, y, height above the snow. It sinks, is caught for a moment by shaking legs, then simply drops.
PELVIS = channel((-1, 0, -.02, .925), (0, 0, -.02, .925), (1.6, .012, -.015, .922), (3.2, -.012, -.02, .918), (4.4, .01, -.03, .910), (5.0, .045, -.045, .885), (5.35, .035, -.06, .815), (5.70, .015, -.09, .690),
                 (5.95, .012, -.10, .668), (6.15, .025, -.125, .640), (6.35, .035, -.19, .545), (6.55, .045, -.28, .360), (SEAT, .055, -.375, .118), (6.88, .057, -.385, .132), (7.05, .06, -.39, .120), (7.6, .07, -.40, .112), (9, .07, -.40, .110), (25, .07, -.40, .110))
# lean forward, lean right, turn right
PELVIS_LEAN = channel((-1, 4, 0, 0), (3, 5, 1, 0), (4.6, 7, 2, 0), (5.7, 16, 2, 1), (6.2, 14, 4, 2), (6.55, 2, 6, 3), (SEAT, -14, 8, 4), (7.2, -24, 10, 3), (7.55, -38, 10, 0), (8, -40, 9, -1), (25, -41, 8, -2))
CHEST_LEAN = channel((-1, 1, 0, 0), (0, 1, 0, 0), (1.8, 3, -1, 1), (3.4, 2, 1, 0), (4.5, 6, 2, 0), (5.0, 3, 5, 1), (5.4, 14, 2, 2), (5.75, 24, 2, 3), (6.15, 23, 5, 4), (6.5, 15, 13, 7), (SEAT, 11, 22, 9), (6.95, 4, 25, 9), (7.2, -14, 24, 7),
                     (7.4, -33, 20, 3), (SHOULDER, -47, 16, 0), (7.68, -43, 15, -1), (7.95, -46, 14, -2), (9, -47, 13, -3), (12, -47, 13, -3), (14.5, -45, 11, -3), (25, -46.5, 11, -4))

# where the eyes point, relative to the final view: right, up, tilt (negative: head hangs to his right)
GAZE = channel((-1, -38, -75, 1), (0, -38, -75.5, 1), (2.0, -39, -78.5, -.5), (3.6, -37, -75.5, 1.5), (4.5, -38, -76.5, 2), (5.0, -36, -70, 4), (5.45, -37, -69, 0), (5.85, -36, -69, -3), (6.2, -30, -64, -6), (6.5, -14, -57, -10), (SEAT, -2, -53, -13),
               (7.0, 3, -45, -17), (7.25, 6, -33, -23), (SHOULDER, 7, -18, -31), (HEAD, 7, -13, -36), (7.9, 2, -20, -32), (8.4, -12, -31, -27), (9.6, -26, -38, -22), (11.0, -25.5, -37, -21), (12.0, -19, -27, -20.5), (12.7, -16, -23, -19.5),
               (13.9, -7, -11, -13.5), (15.0, -1.5, -1.5, -8), (15.8, -.3, 1.8, -5.8), (17.2, .2, 3.6, -3.8), (19, .1, 3.9, -3.0), (25, 0, 3.2, -2.6))

_real = CONFIG['camera_realism']; _tau = np.linspace(0, .60, 31); _w, _z = 2*np.pi*2.3, .58          # a head on a neck: 2.3 Hz, moderately damped
_h = np.exp(-_z*_w*_tau)*np.sin(_w*np.sqrt(1-_z*_z)*_tau); _h /= _h.sum()


def gaze(t):
    """Where the eyes point once the weight of the head is felt: it lags a little, then settles past the mark."""
    q = GAZE(t); k = _real['head_inertia']; return q+(k['amount'] if k['enabled'] else 0)*(np.tensordot(_h, GAZE(t+.055-_tau), 1)-q)


# ankles: x, y, height of the sole above the snow, toes up (degrees), toes out
FOOT_R = channel((-1, .125, -.03, -.055, 0, 9), (4.7, .125, -.03, -.055, 0, 9), (4.92, .15, .01, .015, 4, 10), (5.15, .175, .045, -.05, 0, 12), (6.2, .175, .05, -.05, 0, 12), (6.5, .185, .17, -.045, 8, 14), (SEAT, .20, .33, -.03, 24, 18), (7.1, .215, .405, -.02, 40, 22), (7.6, .225, .425, -.03, 50, 26), (25, .225, .43, -.035, 52, 27))
FOOT_L = channel((-1, -.120, .02, -.055, 0, 8), (6.25, -.120, .02, -.055, 0, 8), (6.55, -.130, .07, -.05, 2, 8), (SEAT, -.150, .15, -.05, 8, 10), (7.3, -.165, .20, -.05, 10, 12), (7.6, -.17, .215, -.05, 12, 14), (25, -.172, .22, -.052, 12, 15))
# which way each knee falls: outward component
KNEE_OUT_R = channel((-1, .10), (5.2, .10), (5.9, -.05), (6.5, .20), (7.2, .45), (8, .60), (25, .62)); KNEE_OUT_L = channel((-1, .10), (5.2, .10), (5.9, -.10), (6.6, .12), (7.4, .30), (8.4, .42), (25, .44))

# breaths: (start of inhale, inhale s, exhale s, depth). They shorten, are knocked out of him, falter, then grow faint and far apart.
STEP = 5.15                                               # the one stumbling step

BREATHS = [(-.5, .8, 1.2, 1.), (1.6, .75, 1.15, 1.05), (3.5, .6, .95, 1.1), (5.05, .45, .6, 1.), (6.12, .42, .30, 1.2), (6.95, .38, .32, 1.3), (8.35, .75, 1.0, 1.15), (10.1, .8, 1.25, 1.), (12.2, .85, 1.35, .85), (14.5, .9, 1.5, .62), (17.2, 1., 1.8, .40), (20.4, 1.1, 2.5, .24)]


def ring(t, t0, amplitude, hz, decay):
    """A knock that rings out: zero before t0, damped oscillation after."""
    s = np.maximum(np.asarray(t, float)-t0, 0); return amplitude*np.exp(-decay*s)*np.sin(2*np.pi*hz*s)


def frailty(t):
    """How much his body shakes and drifts: worst as he falls, almost gone at the end."""
    return float(np.interp(t, [0, 4, 5.2, 7.6, 9, 12, 14, 17, 20, 22.5, 24], [.75, .95, 1.5, 1.4, .8, 1.0, .9, .40, .16, .05, .03]))
