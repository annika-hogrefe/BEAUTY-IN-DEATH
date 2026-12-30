"""The performance, as intentions: two halting steps, a third to save his balance; then one leg gives, and the other. He sinks to his
knees, sits back, lists to his right onto a hand that cannot hold him, and lies down in the snow more than he falls into it.

Times are seconds. These tables say what he tries to do; strength.py turns them into what his failing body does with it."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from animation.strength import BALANCE, embody
from utils.helpers import CONFIG


def channel(*keys):
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1:]); return lambda t: f(np.clip(t, k[0, 0], k[-1, 0]))


# --- walking: where each foot stands first, then (side, leaves the snow, lands, x, y, toes out). The last one is a short step to catch himself.
START = dict(r=(.090, -.34, 8), l=(-.135, -.66, 9))
STEPS = [('l', .30, 1.12, -.130, -.06, 12), ('r', 1.62, 2.46, .125, -.02, 12), ('l', 3.34, 3.70, -.178, .012, 17)]

# --- moments of contact. TOPPLE is when his weight begins to leave his knees.
KNEE_DOWN_R, KNEE_DOWN_L, TOPPLE, HAND_R, HIP, SHOULDER, HEAD, HAND_L = 5.22, 5.78, 6.90, 7.86, 8.36, 9.42, 9.84, 10.20
KNEE_R, KNEE_L = (.125, .405), (-.158, .385)              # where his knees sink in: x, y
PALM_R = (.640, .235)                                    # where his right hand finds the snow
REST_R, REST_L = (.690, .215), (.060, -.440)              # where his hands come to lie
# (time, x, y in body coordinates, strength)
IMPACTS = [(b, x, y+.10, .09 if k < 2 else .05) for k, (_, _, b, x, y, _) in enumerate(STEPS)]+[(KNEE_DOWN_R, *KNEE_R, .10), (KNEE_DOWN_L, *KNEE_L, .08), (HAND_R, *PALM_R, .09), (HIP, .30, -.02, .08), (SHOULDER, .72, -.16, .15), (HEAD, .72, -.42, .11), (HAND_L, *REST_L, .06)]

LIGHT_ARRIVES = (10.8, 14.4)                             # low sun reaches the slope he lies on

# pelvis after his last step: x, y. While he stands or kneels its height follows from legs and knees (see body.py).
PELVIS = embody(channel((3.6, -.02, .0), (4.1, .010, .010), (4.6, .040, .050), (5.0, .052, .130), (KNEE_DOWN_R, .050, .180), (5.55, .020, .175), (KNEE_DOWN_L, -.004, .155), (6.2, .004, .112), (6.6, .014, .120), (TOPPLE, .022, .108), (7.4, .060, .092), (7.9, .125, .058), (HIP, .205, .010), (8.8, .232, -.012), (SHOULDER, .258, -.034), (10., .268, -.042), (26, .268, -.042)), 1.2)
# how far his knees sag before they fail, metres: the left gives, he catches it, then both soften
SAG = embody(channel((0, .004), (2.4, .012), (2.82, .022), (3.10, .062), (3.36, .034), (3.75, .030), (4.05, .046), (4.32, .040), (4.8, .06), (26, .06)), 1.3)
SINK = embody(channel((4.18, 0), (4.42, .085), (4.62, .150), (4.80, .260), (5.02, .66), (KNEE_DOWN_R, .97), (5.4, 1), (26, 1)), 1.5, .9)          # 0 standing .. 1 on his knees
FOLD_R, FOLD_L = (4.25, KNEE_DOWN_R), (4.40, KNEE_DOWN_L)     # while each leg folds
DROP = embody(channel((TOPPLE, .285), (7.2, .284), (7.5, .268), (7.8, .232), (8.05, .182), (HIP, .110), (8.6, .101), (9.2, .102), (26, .098)), 1.5, .95)      # pelvis above the snow once he slides off his heels
# lean forward, lean right, turn right
PELVIS_LEAN = embody(channel((-1, 6, 0, 0), (1.4, 7, 0, 0), (2.8, 8, 1, 0), (3.12, 11, -5, -1), (3.6, 9, 2, 1), (4.2, 11, 1, 0), (4.7, 15, 5, 1), (KNEE_DOWN_R, 13, 6, 0), (KNEE_DOWN_L, 8, -4, -1), (6.3, 13, 0, 0), (TOPPLE, 15, 4, 0), (7.4, 12, 10, -2), (7.9, 5, 20, -7), (HIP, -6, 31, -14), (8.8, -20, 36, -26), (9.2, -42, 26, -39), (9.6, -63, 11, -49), (10.1, -71, 5, -52), (26, -71, 4, -52)))
CHEST_LEAN = embody(channel((-1, 4, 0, 0), (1.0, 6, 1, 0), (2.2, 7, -1, 0), (3.05, 13, -5, -1), (3.5, 9, 3, 2), (4.1, 13, 1, 1), (4.7, 20, 4, 1), (KNEE_DOWN_R, 23, 7, 0), (5.55, 27, 2, 0), (KNEE_DOWN_L, 25, -5, -1), (6.2, 31, 1, -1), (6.55, 28, 2, 0), (TOPPLE, 32, 7, 0), (7.4, 28, 14, 0), (HAND_R, 19, 26, -4), (8.15, 14, 32, -8), (8.45, 6, 37, -13), (8.85, -16, 45, -24), (9.2, -42, 38, -34), (SHOULDER, -57, 28, -41), (HEAD, -67, 14, -49), (10.3, -70, 6, -52), (26, -69.5, 4, -52)), .95)

# legs once his weight has left them: ankle (x, y, height above the snow) and where the knee points (right, forward, up)
ANKLE_R = channel((TOPPLE, .125, .018, .062), (7.7, .110, .030, .066), (8.1, .070, .070, .072), (8.6, .035, .150, .070), (9.3, .030, .225, .070), (10.2, .035, .285, .060), (26, .035, .290, .058))
ANKLE_L = channel((TOPPLE, -.170, -.005, .062), (7.7, -.172, .008, .064), (8.2, -.200, .065, .070), (8.7, -.245, .160, .070), (9.3, -.320, .275, .066), (9.9, -.385, .350, .060), (10.8, -.415, .375, .055), (26, -.420, .380, .054))
KNEE_AIM_R = channel((TOPPLE, 0, 1, -.1), (8.0, .25, 1, .15), (8.6, .55, .9, .25), (9.7, .75, .75, .22), (10.6, .80, .70, .10), (26, .80, .70, .08))
KNEE_AIM_L = channel((TOPPLE, 0, 1, -.1), (8.0, .05, 1, .45), (8.7, .10, .75, .9), (9.6, .05, .40, 1), (10.8, -.15, .25, 1), (26, -.18, .25, 1))

# where the eyes point, relative to the final view: right, up, tilt (negative: head tips to his right)
_Y = 52.
GAZE = channel((-1, _Y, -80, 0), (.2, _Y, -80, 0), (.9, _Y-2, -81, -1.5), (1.9, _Y+2, -79, 1.5), (2.6, _Y, -81, 0), (3.1, _Y-3, -77, 4), (3.6, _Y+3, -80, -3), (4.2, _Y+1, -77, 0), (4.8, _Y+3, -75, -3), (5.3, _Y+3, -78, -4), (KNEE_DOWN_L, _Y, -80, 3), (6.35, _Y+1, -83, 0), (TOPPLE, _Y+5, -80, -3), (7.4, _Y+12, -74, -8),
               (HAND_R, _Y+24, -67, -16), (8.2, _Y+29, -61, -23), (8.55, _Y+25, -51, -31.5), (8.95, _Y+10, -31.5, -41.5), (9.3, 40, -9, -48), (9.65, 29, 6, -49), (HEAD, 24, 14, -47), (10.3, 20.5, 14.5, -44), (11.0, 18, 12, -41), (11.45, 14.5, 13, -36), (11.85, 14.5, 11, -35.5), (12.7, 9, 11, -24), (13.6, 3, 12.5, -11.5), (14.5, .6, 15, -6), (15.8, 0, 19, -3.4), (17.3, 0, 22.2, -2.4), (26, 0, 22.5, -2))
EYES = channel((-1, -29), (4.8, -28), (7.4, -25), (8.4, -16), (9.3, -10), (HEAD, -13), (10.8, -20), (12.7, -22), (14.6, -19), (17.3, -15), (26, -15))      # how far the eyes are rolled up in the skull

_real = CONFIG['camera_realism']; _tau = np.linspace(0, .70, 36); _w, _z = 2*np.pi*1.9, .62          # a heavy helmet on a tired neck: 1.9 Hz, moderately damped
_h = np.exp(-_z*_w*_tau)*np.sin(_w*np.sqrt(1-_z*_z)*_tau); _h /= _h.sum()


def gaze(t):
    """Where the eyes point once the weight of the head is felt: it lags a little, then settles past the mark."""
    q = GAZE(t); k = _real['head_inertia']; return q+(k['amount'] if k['enabled'] else 0)*(np.tensordot(_h, GAZE(t+.055-_tau), 1)-q)


def sway(t):
    """Lean to the right and forward, degrees, from the losing struggle for balance; on his knees only his trunk still sways."""
    return BALANCE(t)*np.interp(t, [0, 3.2, 4.4, 5.2, 6.8, 7.8], [.8, .8, .75, .35, .30, 0])


# breaths: (start of inhale, inhale s, exhale s, depth). Laboured, then uneven and shallow, a hitch as his legs go, then faint and far apart.
BREATHS = [(-.5, .60, .90, .90), (1.12, .58, .92, .95), (2.72, .42, .62, .80), (3.92, .50, .66, .85), (5.24, .26, .52, .55), (6.12, .60, .95, .90), (7.78, .34, .50, .50), (8.72, .42, .86, .62), (10.42, .66, 1.10, .80), (12.40, .76, 1.35, .62), (14.52, .86, 1.60, .42), (16.55, .95, 1.90, .24)]


def ring(t, t0, amplitude, hz, decay):
    """A knock that rings out: zero before t0, damped oscillation after."""
    s = np.maximum(np.asarray(t, float)-t0, 0); return amplitude*np.exp(-decay*s)*np.sin(2*np.pi*hz*s)


def frailty(t):
    """How much his body shakes and drifts: worst as he falls, almost gone at the end."""
    return float(np.interp(t, [0, 2.4, 3.4, 5.4, 7, 8.8, 10.5, 12.5, 15, 17.5, 19.5], [.7, .85, 1.1, 1.0, .9, .7, .6, .38, .16, .05, .03]))


# ------------------------------------------------------------------------------------------------ feet while walking
def foot(side, t):
    """Sole position while walking: x, y, height above the snow, toes up (degrees), toes out."""
    x, y, toe = START[side]
    for s, a, b, x1, y1, o1 in STEPS:
        if s != side or t <= a-.16: continue
        if t >= b: x, y, toe = x1, y1, o1; continue
        big = min(1., .25+np.hypot(x1-x, y1-y)/.55)          # a short step barely clears the snow
        u = np.clip((t-a)/(b-a), 0, 1); w = u*u*(3-2*u); heel = np.interp(t, [a-.16, a+.05, a+.45*(b-a), b-.10, b], [0, -26, -12, 9, 0])
        return np.array([x+(x1-x)*w+(.02 if side == 'r' else -.02)*np.sin(np.pi*u), y+(y1-y)*w, -.055+.115*big*np.sin(np.pi*u**.85)**1.2+.0022*max(-heel*big, 0), heel*big, toe+(o1-toe)*w])
    return np.array([x, y, -.055, 0, toe], float)
