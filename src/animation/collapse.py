"""The performance, as plain key tables: he staggers three steps, sways, his legs buckle and he drops to his knees. He topples to his
right, throws out a hand, the arm folds under him, and he rolls onto his back. Lying there, he finds the mountains and the sky.

Times are seconds. Every channel drives the skeleton; nothing here moves the camera directly except where he turns his head."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from utils.helpers import CONFIG


def channel(*keys):
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1:]); return lambda t: f(np.clip(t, k[0, 0], k[-1, 0]))


# --- walking: where each foot stands first, then (side, leaves the snow, lands, x, y, toes out). He stops at the origin.
START = dict(r=(.110, -.98, 10), l=(-.135, -.66, 9))
STEPS = [('r', .10, .82, .090, -.34, 8), ('l', 1.20, 1.96, -.130, -.06, 12), ('r', 2.40, 3.04, .125, -.02, 12)]

# --- moments of contact. TOPPLE is when his weight leaves his knees.
KNEES, TOPPLE, HAND_R, HIP, SHOULDER, HEAD, HAND_L = 4.40, 4.85, 5.54, 5.86, 6.14, 6.34, 6.52
KNEE_R, KNEE_L = (.125, .425), (-.130, .370)              # where his knees sink in: x, y
PALM_R = (.780, .300)                                    # where his right hand plunges in
REST_R, REST_L = (.770, .270), (.060, -.440)              # where his hands come to lie
# (time, x, y in body coordinates, strength)
IMPACTS = [(b, x, y+.10, .11) for _, _, b, x, y, _ in STEPS]+[(KNEES, *KNEE_R, .17), (KNEES+.05, *KNEE_L, .15), (HAND_R, *PALM_R, .55), (HIP, .30, -.02, .60), (SHOULDER, .72, -.16, .80), (HEAD, .72, -.42, .55), (HAND_L, *REST_L, .30)]

LIGHT_ARRIVES = (8.8, 12.8)                              # low sun reaches the slope he lies on

# pelvis after he has stopped walking: x, y. While he stands or kneels its height follows from legs and knees (see body.py).
PELVIS = channel((3.0, .0, .0), (3.5, .014, .015), (3.98, .005, .055), (KNEES, 0, .125), (4.6, 0, .118), (TOPPLE, .012, .115), (5.2, .050, .100), (5.45, .105, .070), (5.66, .165, .030), (HIP, .235, -.015), (SHOULDER, .262, -.035), (6.5, .268, -.042), (25, .268, -.042))
SINK = channel((3.05, 0), (3.45, .035), (3.75, .10), (4.04, .235), (KNEES, 1))          # 0 standing .. 1 on his knees
DROP = channel((TOPPLE, .302), (5.05, .300), (5.25, .284), (5.45, .240), (5.66, .172), (HIP, .096), (5.95, .108), (6.08, .100), (25, .098))      # pelvis above the snow once he falls
# lean forward, lean right, turn right
PELVIS_LEAN = channel((-1, 6, 0, 0), (2, 7, 0, 0), (3.5, 9, 1, 0), (4.05, 15, -2, 0), (KNEES, 9, -3, 0), (TOPPLE, 14, 2, 0), (5.2, 12, 9, -2), (5.45, 4, 22, -7), (5.66, -8, 38, -14), (HIP, -28, 46, -25), (SHOULDER, -52, 26, -42), (6.4, -68, 9, -50), (6.7, -71, 5, -52), (25, -71, 4, -52))
CHEST_LEAN = channel((-1, 4, 0, 0), (1.2, 6, 1, 0), (2.2, 6, -1, 0), (2.9, 9, 1, 1), (3.3, 6, -4, -1), (3.65, 10, 4, 2), (4.0, 17, 2, 1), (KNEES, 17, 0, 0), (4.6, 27, 1, -1), (TOPPLE, 29, 5, 0), (5.1, 27, 12, 0), (5.35, 20, 25, -3), (5.66, 0, 47, -12), (HIP, -22, 55, -22),
                     (SHOULDER, -52, 38, -38), (HEAD, -66, 18, -48), (6.55, -70, 8, -52), (7.0, -69, 6, -52), (25, -69.5, 4, -52))

# legs once his weight has left them: ankle (x, y, height above the snow) and where the knee points (right, forward, up)
ANKLE_R = channel((TOPPLE, .115, .040, .150), (5.3, .100, .045, .140), (5.66, .060, .085, .110), (HIP, .030, .165, .085), (6.2, .030, .230, .070), (6.7, .035, .285, .060), (25, .035, .290, .058))
ANKLE_L = channel((TOPPLE, -.140, -.015, .150), (5.3, -.150, .010, .140), (5.66, -.190, .090, .140), (HIP, -.240, .190, .150), (6.2, -.330, .300, .120), (6.6, -.390, .355, .062), (7.3, -.415, .375, .055), (25, -.420, .380, .054))
KNEE_AIM_R = channel((TOPPLE, 0, 1, -.1), (5.66, .25, 1, .15), (HIP, .55, .9, .25), (6.5, .75, .75, .22), (7.1, .80, .70, .10), (25, .80, .70, .08))
KNEE_AIM_L = channel((TOPPLE, 0, 1, -.1), (5.66, .05, 1, .55), (HIP, .10, .75, .9), (6.4, .05, .40, 1), (7.3, -.15, .25, 1), (25, -.18, .25, 1))

# where the eyes point, relative to the final view: right, up, tilt (negative: head tips to his right)
_Y = 52.
GAZE = channel((-1, _Y, -80, 0), (0, _Y, -80, 0), (.8, _Y+2, -81, 1.5), (1.7, _Y-2, -78, -1.5), (2.5, _Y+1, -82, 1), (3.0, _Y, -80, 1), (3.35, _Y-2, -76, 4), (3.75, _Y+3, -78, -3), (4.05, _Y+2, -75, 2), (KNEES, _Y+2, -74, 3), (4.62, _Y+2, -82, 1), (TOPPLE, _Y+4, -80, -2), (5.12, _Y+13, -72, -8),
               (5.36, _Y+33, -64, -17), (HAND_R, _Y+37, -58, -27), (5.68, _Y+27, -46, -39), (HIP, _Y+3, -20, -50), (SHOULDER, 34, 8, -52), (HEAD, 24, 22, -46), (6.6, 20, 19, -43), (7.3, 18, 13, -41), (8.3, 17.5, 11.5, -40), (8.75, 13, 13.5, -34), (9.2, 13.5, 11, -34), (10.0, 9, 11, -25), (11.0, 3.5, 12, -13), (12.0, .8, 13.5, -7), (13.2, 0, 16, -4), (15.0, 0, 20, -3), (16.6, 0, 22.5, -2.4), (25, 0, 22.5, -2))
EYES = channel((-1, -29), (4.4, -28), (5.2, -24), (5.66, -14), (SHOULDER, -10), (HEAD, -12), (7.3, -20), (10, -22), (13, -19), (16.6, -15), (25, -15))      # how far the eyes are rolled up in the skull

_real = CONFIG['camera_realism']; _tau = np.linspace(0, .60, 31); _w, _z = 2*np.pi*2.3, .58          # a head on a neck: 2.3 Hz, moderately damped
_h = np.exp(-_z*_w*_tau)*np.sin(_w*np.sqrt(1-_z*_z)*_tau); _h /= _h.sum()


def gaze(t):
    """Where the eyes point once the weight of the head is felt: it lags a little, then settles past the mark."""
    q = GAZE(t); k = _real['head_inertia']; return q+(k['amount'] if k['enabled'] else 0)*(np.tensordot(_h, GAZE(t+.055-_tau), 1)-q)


# breaths: (start of inhale, inhale s, exhale s, depth). Laboured by the walk, then irregular, knocked out of him twice, then faint and far apart.
BREATHS = [(-.4, .55, .85, 1.), (1.1, .5, .8, 1.05), (2.45, .36, .42, .85), (3.28, .26, .28, .7), (3.86, .40, .34, 1.2), (4.98, .55, .62, 1.3), (7.15, .55, .75, 1.15), (8.75, .7, 1.05, 1.05), (10.75, .85, 1.4, .80), (13.05, .95, 1.7, .52), (15.75, 1.05, 2.1, .26)]


def ring(t, t0, amplitude, hz, decay):
    """A knock that rings out: zero before t0, damped oscillation after."""
    s = np.maximum(np.asarray(t, float)-t0, 0); return amplitude*np.exp(-decay*s)*np.sin(2*np.pi*hz*s)


def frailty(t):
    """How much his body shakes and drifts: worst as he falls, almost gone at the end."""
    return float(np.interp(t, [0, 2.4, 3.3, 5.6, 6.8, 8.5, 10.5, 13, 15.5, 17.5, 19], [.8, .95, 1.5, 1.2, .8, .95, .75, .38, .16, .05, .03]))


# ------------------------------------------------------------------------------------------------ feet while walking
def foot(side, t):
    """Sole position while walking: x, y, height above the snow, toes up (degrees), toes out."""
    x, y, toe = START[side]
    for s, a, b, x1, y1, o1 in STEPS:
        if s != side or t <= a-.16: continue
        if t >= b: x, y, toe = x1, y1, o1; continue
        u = np.clip((t-a)/(b-a), 0, 1); w = u*u*(3-2*u); heel = np.interp(t, [a-.16, a+.05, a+.45*(b-a), b-.10, b], [0, -26, -12, 9, 0])
        return np.array([x+(x1-x)*w+(.02 if side == 'r' else -.02)*np.sin(np.pi*u), y+(y1-y)*w, -.055+.115*np.sin(np.pi*u**.85)**1.2+.0022*max(-heel, 0), heel, toe+(o1-toe)*w])
    return np.array([x, y, -.055, 0, toe], float)
