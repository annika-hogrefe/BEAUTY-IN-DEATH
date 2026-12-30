"""The performance, as intentions: four long, staggering steps, each caught later than the one before; then his legs give way and his whole
weight comes down on his knees. He sits back, lists to his right onto a hand that cannot hold him, and lies down in the snow.

Times are seconds. These tables say what he tries to do; strength.py turns them into what his failing body does with it."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from animation.strength import BALANCE, embody, falls
from utils.helpers import CONFIG


def channel(*keys):
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1:]); return lambda t: f(np.clip(t, k[0, 0], k[-1, 0]))


# --- walking: where each foot stands first, then (side, leaves the snow, lands, x, y, toes out). He weaves: one foot crosses in front of
# the other, the next is thrown out wide to catch him. The last step only saves his balance.
START = dict(r=(.110, -1.42, 8), l=(-.135, -1.00, 9))
STEPS = [('r', .34, 1.10, .165, -.52, 15), ('l', 1.44, 2.12, -.045, -.17, 5), ('r', 2.36, 2.86, .185, .005, 19), ('l', 3.30, 3.72, -.178, .012, 17)]
HEAVY = (1.0, 1.35, 1.7, 1.45)                           # how hard he comes down on each of them

# --- moments of contact. TOPPLE is when his weight begins to leave his knees.
KNEE_DOWN_R, KNEE_DOWN_L, TOPPLE, HAND_R, HIP, SHOULDER, HEAD, HAND_L = 5.17, 5.31, 5.42, 5.92, 6.08, 6.66, 6.98, 7.06
FAIL = 4.62                                              # his legs stop holding him: from here on weight decides
KNEE_R, KNEE_L = (.125, .405), (-.158, .385)              # where his knees sink in: x, y
PALM_R = (.640, .235)                                    # where his right hand finds the snow
REST_R, REST_L = (.690, .215), (.060, -.440)              # where his hands come to lie
# (time, x, y in body coordinates, strength)
IMPACTS = [(b, x, y+.10, .08*g) for (_, _, b, x, y, _), g in zip(STEPS, HEAVY)]+[(KNEE_DOWN_R, *KNEE_R, .38), (KNEE_DOWN_L, *KNEE_L, .32), (HAND_R, *PALM_R, .22), (HIP, .30, -.02, .34), (SHOULDER, .72, -.16, .50), (HEAD, .72, -.42, .36), (HAND_L, *REST_L, .14)]

LIGHT_ARRIVES = (9.6, 13.6)                             # low sun reaches the slope he lies on

# pelvis after his last step: x, y. While he stands or kneels its height follows from legs and knees (see body.py).
# Up to FAIL he still moves himself, late and weakly. After it these are the paths of a falling weight; True marks a contact with the snow.
PELVIS = falls(embody(channel((3.6, -.02, .0), (4.1, .010, .010), (4.6, .040, .060), (5.0, .052, .13), (26, .05, .13)), 1.2), FAIL, (5.08, (.052, .172)), (5.34, (.030, .118), True), (5.62, (.050, .108)), (HIP, (.196, .020), True), (6.66, (.252, -.030)), (7.2, (.268, -.042)), (26, (.268, -.042)))
# how far his knees sag, metres: they give under every landing, a little deeper each time, and he only just gets them straight again
SAG = embody(channel((0, .010), (1.08, .014), (1.30, .070), (1.62, .020), (2.10, .024), (2.32, .092), (2.62, .036), (2.84, .040), (3.06, .118), (3.38, .050), (3.70, .056), (3.92, .125), (4.26, .080), (4.6, .100), (26, .10)), 1.4)
SINK = falls(embody(channel((4.36, 0), (4.62, .05), (4.9, .06), (26, .06)), 1.5, .9), FAIL+.07, (5.17, .93, True), (5.50, 1.), (26, 1.), soft=.085)          # 0 standing .. 1 on his knees: all of it at once, faster and faster
FOLD_R, FOLD_L = (4.52, KNEE_DOWN_R), (4.60, KNEE_DOWN_L)     # while each leg folds
DROP = falls(lambda t: np.array([.285]), TOPPLE, (5.60, .276), (HIP, .124, True), (6.45, .100), (7., .098), (26, .098))      # pelvis above the snow once he slides off his heels
# lean forward, lean right, turn right
# He lurches over whichever foot has just come down, and swings back too far.
PELVIS_LEAN = falls(embody(channel((-1, 7, 0, 0), (.6, 8, -3, -3), (1.18, 13, 5, 3), (1.68, 9, -2, 0), (2.20, 15, -7, -4), (2.58, 10, 2, 0), (2.95, 16, 8, 4), (3.34, 10, 1, 1), (3.80, 14, -6, -3), (4.25, 12, 0, 0), (4.7, 16, 3, 1), (26, 16, 3, 1))), FAIL, (5.10, (20, 7, 1)), (5.33, (9, 0, -1), True), (5.60, (12, 9, -2)), (HIP, (-8, 36, -14), True), (SHOULDER, (-54, 20, -43), True), (7.02, (-70, 6, -51)), (7.6, (-71, 4, -52)), (26, (-71, 4, -52)))
CHEST_LEAN = falls(embody(channel((-1, 6, 0, 0), (.6, 8, -3, -2), (1.24, 18, 6, 4), (1.70, 9, -1, 0), (2.26, 21, -8, -5), (2.62, 12, 2, 0), (3.00, 23, 9, 5), (3.42, 10, 2, 2), (3.86, 19, -7, -3), (4.28, 13, 0, 0), (4.7, 20, 4, 1), (26, 20, 4, 1)), .95), FAIL, (5.12, (24, 6, 1)), (5.33, (35, 7, 0), True), (5.72, (34, 18, -2)), (5.92, (22, 32, -6)), (6.20, (3, 43, -15)), (SHOULDER+.02, (-52, 32, -39), True), (7.02, (-68, 11, -50), True), (7.6, (-70, 6, -52)), (26, (-69.5, 4, -52)))

# legs once his weight has left them: ankle (x, y, height above the snow) and where the knee points (right, forward, up)
ANKLE_R = channel((TOPPLE, .125, .018, .062), (5.80, .110, .030, .066), (6.05, .070, .070, .072), (6.35, .035, .150, .070), (6.75, .030, .225, .068), (7.35, .035, .285, .060), (26, .035, .290, .058))
ANKLE_L = channel((TOPPLE, -.170, -.005, .062), (5.80, -.172, .008, .064), (6.08, -.200, .065, .072), (6.42, -.245, .160, .080), (6.78, -.320, .275, .082), (7.15, -.385, .350, .064), (7.8, -.415, .375, .055), (26, -.420, .380, .054))
KNEE_AIM_R = channel((TOPPLE, 0, 1, -.1), (5.95, .25, 1, .15), (6.35, .55, .9, .25), (6.95, .75, .75, .22), (7.6, .80, .70, .10), (26, .80, .70, .08))
KNEE_AIM_L = channel((TOPPLE, 0, 1, -.1), (5.95, .05, 1, .45), (6.42, .10, .75, .9), (6.95, .05, .40, 1), (7.8, -.15, .25, 1), (26, -.18, .25, 1))

# where the eyes point, relative to the final view: right, up, tilt (negative: head tips to his right)
_Y = 52.
GAZE = channel((-1, _Y, -80, 0), (.2, _Y, -80, 0), (.9, _Y-2, -81, -1.5), (1.9, _Y+2, -79, 1.5), (2.35, _Y, -80, 0), (2.75, _Y-9, -56, 3), (3.12, _Y-19, -30, 7), (3.50, _Y-20, -22, -2), (3.88, _Y-22, -33, -7), (4.20, _Y-21, -35, 0), (4.58, _Y-12, -50, 3), (5.0, _Y+1, -68, 1), (5.5, _Y+8, -74, -4),
               (HAND_R, _Y+22, -63, -20), (6.35, _Y+8, -30, -38), (SHOULDER, 34, -2, -46), (HEAD, 25, 12, -46), (7.4, 20.5, 14.5, -44), (8.1, 18, 12, -41), (8.55, 14.5, 13, -36), (8.95, 14.5, 11, -35.5), (9.8, 9, 11, -24), (10.8, 3, 12.5, -11.5), (11.8, .6, 14, -6), (13.4, 0, 16.6, -3.4), (15.2, 0, 18.0, -2.4), (26, 0, 18.2, -2))
EYES = channel((-1, -29), (2.4, -28), (3.3, -9), (4.0, -10), (4.6, -22), (5.4, -25), (6.0, -18), (6.6, -12), (HEAD, -13), (8.0, -20), (9.8, -22), (11.8, -19), (15.2, -15), (26, -15))      # how far the eyes are rolled up in the skull
LIMP = channel((4.56, 0), (5.02, .85), (6.50, .85), (7.5, 0), (26, 0))            # how much his head merely hangs from his chest instead of being held up
NECK = channel((4.3, 0, -46, 0), (5.1, 0, -48, 0), (5.9, 9, -57, 0), (6.4, 4, -60, -4), (7.0, 2, -58, -12), (26, 2, -58, -12))          # how it hangs there: turned right, bent down, tipped

FIRM = lambda t: float(np.interp(t, [0, 3, 4.4, 5.0, 6.8, 8.2, 26], [2.1, 1.9, 1.75, 1.5, 1.6, 1.7, 1.7]))*(1 if CONFIG['camera_realism']['head_inertia']['enabled'] else 6)          # Hz


def sway(t):
    """Lean to the right and forward, degrees, from the losing struggle for balance; on his knees only his trunk still sways."""
    return BALANCE(t)*np.interp(t, [0, 3.2, 4.4, 5.1, 5.6], [.8, .85, .8, .3, 0])


# breaths: (start of inhale, inhale s, exhale s, depth). Laboured, then uneven and shallow, a hitch as his legs go, then faint and far apart.
BREATHS = [(-.5, .60, .90, .90), (1.12, .58, .92, .95), (2.62, .46, .62, .85), (3.72, .42, .60, .80), (4.90, .22, .34, .50), (5.62, .30, .42, .62), (6.98, .30, .74, .55), (8.10, .60, 1.00, .85), (9.90, .70, 1.25, .72), (12.0, .80, 1.50, .55), (14.25, .90, 1.70, .38), (16.45, .95, 1.90, .22)]


def ring(t, t0, amplitude, hz, decay):
    """A knock that rings out: zero before t0, damped oscillation after."""
    s = np.maximum(np.asarray(t, float)-t0, 0); return amplitude*np.exp(-decay*s)*np.sin(2*np.pi*hz*s)


def frailty(t):
    """How much his body shakes and drifts: worst as he falls, almost gone at the end."""
    return float(np.interp(t, [0, 2.4, 3.4, 5.4, 7, 8.8, 10.5, 12.5, 15, 17.5, 19.5], [.7, .9, 1.25, .9, .7, .8, .6, .36, .15, .05, .03]))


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
