"""The performance, as plain key tables: he staggers a few steps through the snow, his knees give way, he pitches forward onto his
hands, turns his head to the view, and at last looks up.

Times are seconds. Every channel drives the skeleton; nothing here moves the camera directly except where he turns his head."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from utils.helpers import CONFIG


def channel(*keys):
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1:]); return lambda t: f(np.clip(t, k[0, 0], k[-1, 0]))


# --- walking: where each foot stands first, then (side, leaves the snow, lands, x, y, toes out). He stops at the origin.
START = dict(r=(.105, -1.62, 9), l=(-.115, -1.34, 8))
STEPS = [('r', .10, .80, .110, -.98, 10), ('l', 1.08, 1.80, -.135, -.66, 9), ('r', 2.12, 2.84, .090, -.34, 8), ('l', 3.22, 3.98, -.130, -.06, 12), ('r', 4.42, 5.06, .125, -.02, 12)]

# --- moments of contact
KNEES, HAND_L, HAND_R = 6.42, 7.94, 8.10
KNEE_R, KNEE_L = (.125, .425), (-.130, .370)              # where his knees sink in: x, y
PALM_R, PALM_L = (.235, .82), (-.225, .89)               # where his hands plunge in
PUSH_R, PUSH_L = (.200, .47), (-.225, .50)                # and where he drags them to push himself up
# (time, x, y in body coordinates, strength)
IMPACTS = [(b, x, y+.10, .11) for _, _, b, x, y, _ in STEPS]+[(KNEES, *KNEE_R, .17), (KNEES+.05, *KNEE_L, .15), (HAND_L, *PALM_L, .85), (HAND_R, *PALM_R, .65)]

LIGHT_ARRIVES = (13.6, 17.6)                            # low sun reaches the slope he kneels on

# pelvis after he has stopped walking: x, y. Its height follows from legs and knees (see body.py).
PELVIS = channel((5.0, .0, .0), (5.5, .012, .015), (6.0, .005, .055), (KNEES, 0, .125), (6.62, 0, .118), (7.1, .004, .155), (7.55, .0, .225), (HAND_L, -.005, .310), (8.25, -.004, .325), (8.8, 0, .310), (11.6, 0, .290), (13.4, .010, .190), (15, .012, .150), (18.5, .012, .145), (21.5, .012, .125), (25, .012, .122))
SINK = channel((5.05, 0), (5.45, .035), (5.75, .10), (6.05, .235), (KNEES, 1))          # 0 standing .. 1 on his knees
# lean forward, lean right, turn right
PELVIS_LEAN = channel((-1, 8, 0, 0), (4, 9, 0, 0), (5.6, 10, 0, 0), (6.1, 15, -2, 0), (KNEES, 9, -5, 0), (7.0, 16, -5, 0), (7.55, 34, -5, 0), (HAND_L, 68, -6, 0), (8.25, 80, -6, 0), (11.6, 80, -6, 0), (13.4, 76, -5, -4), (18.5, 74, -5, -7), (21.5, 72, -5, -8), (25, 72, -5, -8))
CHEST_LEAN = channel((-1, 4, 0, 0), (1.5, 6, 1, 0), (3.5, 6, -1, 0), (4.8, 10, 1, 1), (5.5, 9, 3, 2), (6.0, 16, 2, 1), (KNEES, 17, 0, 0), (6.62, 27, -1, -1), (7.1, 29, 1, 0), (7.55, 48, -2, 2), (HAND_L, 80, -8, 6), (8.25, 95, -9, 2), (8.8, 93, -8, 0), (11.6, 92, -8, -1),
                     (12.6, 88, -9, -7), (14, 76, -9, -14), (16, 73, -9, -17), (18.5, 73, -9, -17), (21.5, 67, -9, -18), (25, 68, -9, -18))

# where the eyes point, relative to the final view: right, up, tilt (negative: head tips to his right)
_Y = 52.
GAZE = channel((-1, _Y, -78, 0), (0, _Y, -78, 0), (.8, _Y+2, -79, 1.5), (1.8, _Y-2, -77, -1.5), (2.8, _Y+2, -80, 1.5), (4.0, _Y-2, -78, -1), (5.0, _Y, -80, 1), (5.6, _Y+1, -78, 2), (6.0, _Y+2, -75, 3), (KNEES, _Y+2, -74, 4), (6.7, _Y+1, -80, 3), (7.2, _Y, -78, 1),
               (7.62, _Y-4, -80, -2), (HAND_L, _Y-4, -87, -5), (8.25, _Y-1, -91, -4), (8.8, _Y, -114, -2), (9.6, _Y, -128, -1), (10.15, _Y, -112, -3), (10.8, _Y-3, -66, -17), (11.3, _Y-11, -47, -33), (11.8, _Y-20, -33, -38), (12.5, _Y-30, -20, -33),
               (13.4, 9, -10, -23), (14.5, 3.5, -3.5, -13), (15.8, 1, .5, -6.5), (17.2, .3, 2.2, -4), (18.6, 0, 3.0, -3), (19.8, 0, 7.5, -2.6), (21.2, 0, 13.0, -2.2), (22.2, 0, 14.5, -2), (25, 0, 14.0, -1.6))
EYES = channel((-1, -29), (6.4, -28), (7.6, -10), (8.8, -20), (9.6, -26), (10.6, 0), (12, 14), (15, 20), (18.5, 21), (21.5, 26), (25, 26))      # how far the eyes are rolled up in the skull

_real = CONFIG['camera_realism']; _tau = np.linspace(0, .60, 31); _w, _z = 2*np.pi*2.3, .58          # a head on a neck: 2.3 Hz, moderately damped
_h = np.exp(-_z*_w*_tau)*np.sin(_w*np.sqrt(1-_z*_z)*_tau); _h /= _h.sum()


def gaze(t):
    """Where the eyes point once the weight of the head is felt: it lags a little, then settles past the mark."""
    q = GAZE(t); k = _real['head_inertia']; return q+(k['amount'] if k['enabled'] else 0)*(np.tensordot(_h, GAZE(t+.055-_tau), 1)-q)


# breaths: (start of inhale, inhale s, exhale s, depth). Laboured by the walk, knocked out of him twice, then faint and far apart.
BREATHS = [(-.4, .6, .95, 1.), (1.25, .55, .95, 1.05), (2.85, .55, .9, 1.1), (4.4, .55, .85, 1.15), (5.85, .42, .34, 1.2), (7.05, .5, .42, 1.25), (8.45, .7, .95, 1.2), (10.2, .75, 1.1, 1.05), (12.1, .85, 1.35, .88), (14.5, .9, 1.5, .64), (17.2, 1., 1.8, .42), (20.4, 1.1, 2.5, .24)]


def ring(t, t0, amplitude, hz, decay):
    """A knock that rings out: zero before t0, damped oscillation after."""
    s = np.maximum(np.asarray(t, float)-t0, 0); return amplitude*np.exp(-decay*s)*np.sin(2*np.pi*hz*s)


def frailty(t):
    """How much his body shakes and drifts: worst as he falls, almost gone at the end."""
    return float(np.interp(t, [0, 4, 5.2, 7.6, 9, 12, 14, 17, 20, 22.5, 24], [.8, .95, 1.4, 1.3, 1.05, 1.0, .85, .40, .16, .05, .03]))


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
