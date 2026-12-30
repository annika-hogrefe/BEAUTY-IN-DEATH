"""Solves the whole body at any moment: spine, neck, head, legs, arms and fingers. The eyes are part of the head."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from animation import collapse as C
from animation.breathing import breath
from character import rigging as R
from character.armour import chest_at, chest_front
from character.arrows import WOUNDS
from scene.layout import BODY_YAW, body_ground
from utils.helpers import CONFIG, wander

_MICRO = CONFIG['camera_realism']['micro_movement']['amount']*CONFIG['camera_realism']['micro_movement']['enabled']


# ------------------------------------------------------------------------------------------- hands: key poses
def _on_chest(s, x, fingers, lift, back):
    """Hand resting on the breastplate at torso coordinates (s down, x right), in chest space."""
    p, n = chest_at(s, x); y = np.array(fingers, float); y = R.unit(y-n*(y@n)); return p+n*lift-y*back, R.hand_frame(y, n)


def _snow(x, y, lift, fingers, back):
    return np.array([x, y, body_ground(x, y)+lift]), R.hand_frame(fingers, back)


CHEST, BODY, PELVIS = 'chest', 'body', 'pelvis'
REACH = (-1, .18, .0)
_side = lambda x, y, z, f=(.06, .45, -.88), b=(.88, .35, .15): (np.array([x, y, z]), R.hand_frame(f, b))
# time, space, (wrist, rotation), curl 0 open .. 1 closed. His right hand holds a shaft, then shoots out to catch him.
_dig = ([.52, .40, -.75], [.55, .40, .60])
RIGHT = [(-1, CHEST, _on_chest(.201, .124, REACH, .040, .052), .35), (.9, CHEST, _on_chest(.199, .122, REACH, .040, .052), .55), (1.8, CHEST, _on_chest(.204, .125, REACH, .042, .052), .25), (2.6, CHEST, _on_chest(.199, .122, REACH, .040, .052), .55), (3.4, CHEST, _on_chest(.203, .125, REACH, .041, .052), .3),
         (4.3, CHEST, _on_chest(.204, .125, REACH, .042, .052), .45), (4.65, CHEST, _on_chest(.206, .126, REACH, .043, .052), .3), (4.96, CHEST, _on_chest(.203, .126, REACH, .042, .052), .4), (5.17, CHEST, (np.array([.260, .190, -.180]), R.hand_frame([.10, .95, .10], [.60, .10, .75])), .2),
         (5.36, CHEST, (np.array([.400, .330, -.120]), R.hand_frame([.70, .60, -.10], [.20, .10, .95])), .0), (C.HAND_R, BODY, _snow(*C.PALM_R, .110, *_dig), .05), (C.HIP, BODY, _snow(*C.PALM_R, .088, *_dig), .35), (C.SHOULDER, BODY, _snow(.780, .290, .080, [.35, .75, -.45], [.35, .30, .80]), .45), (6.6, BODY, _snow(*C.REST_R, .060, [-.45, .85, -.20], [.30, .10, .90]), .35), (7.6, BODY, _snow(*C.REST_R, .056, [-.50, .83, -.16], [.25, .10, .92]), .5), (25, BODY, _snow(*C.REST_R, .055, [-.50, .83, -.15], [.25, .10, .92]), .4)]
_m = (-.88, .35, .15)
# the left arm swings with his steps, comes up when he sways, and is then simply carried along: it has no strength left
LEFT = [(-1, PELVIS, _side(-.345, .02, -.060, (.05, .25, -.95), _m), .45), (.45, PELVIS, _side(-.345, .185, -.010, (.10, .60, -.78), _m), .4), (1.55, PELVIS, _side(-.350, .030, -.055, (.05, .28, -.95), _m), .5), (2.7, PELVIS, _side(-.350, .200, .000, (.10, .62, -.76), _m), .35),
        (3.4, PELVIS, _side(-.400, .200, .080, (-.05, .70, -.70), (-.75, .35, .50)), .15), (4.05, PELVIS, _side(-.400, .240, .130, (-.10, .80, -.55), (-.60, .35, .70)), .1), (4.6, PELVIS, _side(-.360, .210, .070, (.05, .70, -.70), (-.70, .35, .55)), .35), (5.2, PELVIS, _side(-.330, .250, .100, (.12, .78, -.60), (-.65, .35, .65)), .4),
        (5.75, CHEST, (np.array([-.270, .300, -.250]), R.hand_frame([.25, .85, -.40], [-.75, .10, .60])), .35), (C.SHOULDER, CHEST, (np.array([-.370, .230, -.230]), R.hand_frame([-.05, .85, -.45], [-.85, .10, .45])), .3), (C.HAND_L, BODY, _snow(*C.REST_L, .070, [-.80, .20, -.15], [-.10, -.35, .90]), .3), (6.75, BODY, _snow(*C.REST_L, .058, [-.80, .22, -.08], [-.10, -.30, .93]), .4), (25, BODY, _snow(*C.REST_L, .055, [-.80, .22, -.06], [-.10, -.30, .93]), .35)]


def _hand_target(keys, spaces, t):
    i = int(np.clip(sum(k[0] <= t for k in keys)-1, 0, len(keys)-2)); (t0, s0, (p0, r0), c0), (t1, s1, (p1, r1), c1) = keys[i], keys[i+1]
    u = np.clip((t-t0)/(t1-t0), 0, 1); w = u*u*(3-2*u); (P0, Q0), (P1, Q1) = spaces[s0], spaces[s1]
    v = .45*u+.55*w if 4.96 < t < C.HAND_R or 5.2 < t < C.HAND_L else w            # flung forward without stopping at each key
    return (P0+Q0@p0)*(1-v)+(P1+Q1@p1)*v, R.slerp(Q0@r0, Q1@r1, v), c0+(c1-c0)*w


# ------------------------------------------------------------------------------------------- what fingers may not enter
_SHAFTS = [(chest_at(*at)[0], R.unit(direction), length) for at, direction, length in WOUNDS]


def _clearance(chest, near_chest):
    """Free distance from points to the breastplate and the three shafts."""
    P, Q = chest
    def f(pts):
        q = (pts-P)@Q; d = np.full(len(q), 9.)
        if near_chest: d = chest_front(q)
        for a, u, length in _SHAFTS:
            k = np.clip((q-a)@u, 0, length); d = np.minimum(d, np.linalg.norm(q-a-k[:, None]*u, axis=1)-.0052)
        return d
    return f


# ------------------------------------------------------------------------------------------- walking and kneeling
LEG = (R.THIGH+R.SHIN)*.992


def _sole(side, t):
    """Ankle position and foot rotation while on his feet."""
    x, y, h, up, toe = C.foot(side, t); sg = 1 if side == 'r' else -1; fy = R.rz(-sg*toe); Rf = fy@R.rx(up); return np.array([x, y, body_ground(x, y)+h])+Rf@np.array([0, 0, R.ANKLE_HEIGHT]), Rf, fy


def _walk():
    """Pelvis path that carries his weight from foot to foot, as low as his legs require."""
    ts = np.arange(-1.5, 5.5, 1/96); a = {s: np.array([_sole(s, t)[0] for t in ts]) for s in 'rl'}; lift = {s: np.array([C.foot(s, t)[2]+.055 for t in ts]) for s in 'rl'}
    bear = lift['l']-lift['r']; x = gaussian_filter1d(np.clip(bear/.05, -1, 1)*.040, 20)-.004; y = gaussian_filter1d((a['r'][:, 1]+a['l'][:, 1])/2, 26)+.035
    top = np.min([a[s][:, 2]+np.sqrt(np.maximum(LEG**2-(x+sg*R.HIP[0]-a[s][:, 0])**2-(y-a[s][:, 1])**2, .2)) for s, sg in (('r', 1), ('l', -1))], axis=0)-R.HIP[2]
    return ts, x, y, gaussian_filter1d(minimum_filter1d(top, 21), 12)-.012


_WT, _WX, _WY, _WH = _walk()
KNEE = {s: np.array([*k, body_ground(*k)+.052]) for s, k in (('r', C.KNEE_R), ('l', C.KNEE_L))}
HEEL = {s: KNEE[s]+R.SHIN*R.unit([(.01 if s == 'r' else -.01), -1., .30]) for s in 'rl'}                  # ankles once he kneels


def _pelvis(t, Rp):
    on = float(np.interp(t, [2.9, 3.55], [0, 1])); on = on*on*(3-2*on); px, py = C.PELVIS(t); x = float(np.interp(t, _WT, _WX))*(1-on)+px*on; y = float(np.interp(t, _WT, _WY))*(1-on)+py*on
    # on his knees, thigh length alone decides how high his hips are
    z = [KNEE[s][2]+np.sqrt(max(R.THIGH**2-float(((np.array([x, y, 0])+Rp@(R.HIP*[sg, 1, 1])-KNEE[s])[:2]**2).sum()), .02))-(Rp@(R.HIP*[sg, 1, 1]))[2] for s, sg in (('r', 1), ('l', -1))]; low = min(z)
    k = float(C.SINK(t)[0]) if t < C.KNEES else 1.; z = float(np.interp(t, _WT, _WH))*(1-k)+low*k
    f = float(np.interp(t, [C.TOPPLE, C.TOPPLE+.35], [0, 1])); f = f*f*(3-2*f); return np.array([x, y, z*(1-f)+(body_ground(x, y)+float(C.DROP(t)[0]))*f])       # falling: nothing holds him up any more


@lru_cache(maxsize=4096)
def solve(t):
    """All joints at time t. Returns {name: (position, rotation)} in body coordinates."""
    t = float(t); b = float(breath(t)); f = C.frailty(t); J = {}
    fw, ri, tu = C.PELVIS_LEAN(t); Rp = R.lean(fw+C.ring(t, C.KNEES, 2.5, 2.6, 7), ri, tu); P = _pelvis(t, Rp); J['pelvis'] = (P, Rp)
    quake = float(np.interp(t, [2.8, 3.6, C.KNEES-.05, C.KNEES], [.1, 1, 1.2, 0])); P = P+quake*np.array([.0025*wander(t, 102, 5.), .003*wander(t, 104, 5.5), -.003*abs(wander(t, 105, 6.))]); J['pelvis'] = (P, Rp)
    step = sum(C.ring(t, b, 1., 2.6, 6) for _, _, b, *_ in C.STEPS)
    # chest: lifts with each breath and is thrown by every impact
    W = P+Rp@R.WAIST; fw, ri, tu = C.CHEST_LEAN(t); lying = float(np.interp(t, [C.SHOULDER, C.HEAD+.2], [0, 1])); f_ = f*(1-.75*lying)
    fw += f_*1.3*wander(t, 111, .5)-1.5*b*(1-.6*lying)+1.1*step+C.ring(t, C.KNEES, 6.5, 2.2, 5.5)-C.ring(t, C.SHOULDER, 3.5, 3.2, 8); ri += f_*1.2*wander(t, 112, .45)+C.ring(t, C.KNEES, -2, 2., 6)-C.ring(t, C.HAND_R, 3.5, 2.6, 7)-C.ring(t, C.SHOULDER, 3, 3., 8); tu += f_*.9*wander(t, 113, .4)
    def torso(q): Rc = R.lean(q, ri, tu); return W+Rc@(R.NOTCH+np.array([0, .006*b, .008*b])), Rc
    T, Rc = torso(fw); J['chest'] = (T, Rc)
    for i, k in enumerate((.88, .62, .38, .16)): J[f'fauld{i}'] = (W, R.slerp(Rp, Rc, k))
    # head: he aims his eyes, but weight, pain and impact have a say
    yaw, pit, rol = C.gaze(t); k = f*float(np.interp(t, [C.HEAD, C.HEAD+1], [1, .75])); facing = BODY_YAW+tu
    yaw += k*(1.1*wander(t, 121, .55)+.20*wander(t, 122, 2.1)); pit += k*(.95*wander(t, 123, .6)+.22*wander(t, 124, 2.3))+.9*b-1.3*step+C.ring(t, C.KNEES, -7.5, 2.3, 6)+C.ring(t, C.HAND_R, -5, 2.6, 7)+C.ring(t, C.SHOULDER, 4, 2.9, 8)+C.ring(t, C.HEAD, -6.5, 3.4, 6)
    m = _MICRO*float(np.interp(t, [0, 6, 12, 17, 19], [1, 1, .55, .15, .1])); yaw += m*(.10*wander(t, 131, 3.7)+.05*wander(t, 132, 7.)); pit += m*(.12*wander(t, 133, 3.3)+.05*wander(t, 134, 7.5)); rol += m*.09*wander(t, 135, 2.9)
    rol += k*(1.1*wander(t, 125, .5)+.15*wander(t, 126, 1.8))+sum((1 if s == 'r' else -1)*C.ring(t, b_, .8, 1.8, 5) for s, _, b_, *_ in C.STEPS)+C.ring(t, C.KNEES, 2.5, 1.9, 6)+C.ring(t, C.HAND_R, -4, 2.3, 6)+C.ring(t, C.HEAD, -4.5, 2.6, 6)
    # the skull carries most of the movement, the eyes in their sockets the rest
    look = lambda p_, y_: R.rz(-(y_-BODY_YAW))@R.rx(p_)@R.ry(-rol)
    Rh, Rg = look(pit-float(C.EYES(t)[0]), facing+(yaw-facing)*.80), look(pit, yaw); N = T+Rc@R.NECK; Rn = R.slerp(Rc, Rh, .42); atlas = N+Rn@np.array([0, .012, R.NECK_LENGTH])
    J['neck'] = (N, Rn); J['head'] = (atlas, Rh); J['eye'] = (atlas+Rh@R.EYE, Rg)
    # legs
    for side, sg in (('r', 1), ('l', -1)):
        ankle, Rf, fy = _sole(side, min(t, C.STEPS[-1][2]+.14)); hip = P+Rp@(R.HIP*[sg, 1, 1]); down = float(np.interp(t, [3.33, C.KNEES], [0, 1])); down = down*down*(3-2*down); pole = fy@np.array([sg*.10, 1, .55])
        if down > 0: ankle = ankle*(1-down)+HEEL[side]*down; Rf = R.slerp(Rf, fy@R.rx(-72), down); pole = R.unit(pole)*(1-down)+R.unit(KNEE[side]-(hip+ankle)/2)*down
        if t < C.KNEES: knee, end = R.two_bone(hip, ankle, R.THIGH, R.SHIN, pole)
        else:          # the knee stays where it sank in; a few millimetres of give keep the thigh its true length
            d = KNEE[side]-hip; flat = R.unit([d[0], d[1], 0]); knee = hip+flat*np.sqrt(max(R.THIGH**2-d[2]**2, 0))+np.array([0, 0, d[2]]) if abs(d[2]) < R.THIGH else hip+R.THIGH*R.unit(d); end = knee+R.SHIN*R.unit(HEEL[side]-knee)
        if t > C.TOPPLE:        # his legs only follow now: shins and knees come out of the snow as his weight rolls off them
            k = float(np.interp(t, [C.TOPPLE, C.TOPPLE+.45], [0, 1])); k = k*k*(3-2*k); q = (C.ANKLE_R if sg > 0 else C.ANKLE_L)(t); free = np.array([q[0], q[1], body_ground(q[0], q[1])+q[2]])
            pole = R.unit(knee-(hip+end)/2)*(1-k)+R.unit((C.KNEE_AIM_R if sg > 0 else C.KNEE_AIM_L)(t))*k; knee, end = R.two_bone(hip, end*(1-k)+free*k, R.THIGH, R.SHIN, pole)
            Rf = R.slerp(Rf, R.axis_frame(knee-end, R.unit(pole))@R.rx(-28), k)
        front = R.unit(knee-(hip+end)/2+1e-3*pole) if np.linalg.norm(knee-(hip+end)/2) > .03 else R.unit(pole)
        Rt, Rs = R.axis_frame(hip-knee, front), R.axis_frame(knee-end, front); Rk = R.slerp(Rt, Rs, .5)
        J['thigh_'+side], J['shin_'+side], J['knee_'+side], J['foot_'+side] = (hip, Rt), (knee, Rs), (knee, Rk), (end, Rf)
        hinge = P+Rp@np.array([sg*.088, .108, -.040]); J['tasset_'+side] = (hinge, R.slerp(Rp, Rt, float(np.interp(t, [C.HIP, C.HEAD+.4], [.90, 1.06]))))         # lying down, it settles onto his thigh
    # arms
    spaces = {CHEST: J['chest'], PELVIS: J['pelvis'], BODY: (np.zeros(3), np.eye(3))}
    for side, sg, keys in (('r', 1, RIGHT), ('l', -1, LEFT)):
        S = T+Rc@(R.SHOULDER*[sg, 1, 1]); w, Rw, c = _hand_target(keys, spaces, t); tr = float(np.interp(t, [0, 2.4, 3.2, 5.0, 5.3, 6.5, 10, 15], [1., 1.2, 1.5, 1.5, .4, .25, .12, 0])); sd = 200 if sg > 0 else 260
        w = w+tr*np.array([.0011*wander(t, sd+k, 8.)+.0016*wander(t, sd+5+k, 2.) for k in range(3)])
        Rw = Rw@R.rx(1.2*tr*wander(t, sd+11, 8.))@R.ry(1.4*tr*wander(t, sd+12, 7.))@R.rz(1.2*tr*wander(t, sd+13, 3.))
        pole = Rc@np.array([sg*.75, -.35, -.85]) if sg > 0 else Rc@np.array([sg*.8, -.55, -.55])
        planted = float(np.interp(t, [C.HAND_R-.4, C.HAND_R], [0, 1])); pole = pole*(1-planted)+(Rc@np.array([sg*.95, -.25, -.30]))*planted
        elbow, wrist = R.two_bone(S, w, R.UPPER_ARM, R.FOREARM, pole); Ru = R.axis_frame(S-elbow, Rc@np.array([sg*.35, 1, 0])); fdir = R.unit(wrist-elbow)
        bend = np.degrees(np.arccos(np.clip(fdir@Rw[:, 1], -1, 1)))
        Rfa = R.hand_frame(fdir, Rw[:, 2] if abs(fdir@Rw[:, 2]) < .97 else Rw[:, 1])
        if bend > 48: Rw = R.slerp(Rfa, Rw, 48/bend)                     # a wrist in a gauntlet bends no further
        J['shoulder_'+side] = (S, R.slerp(Rc, Ru, .5)); J['upperarm_'+side] = (S, Ru); J['forearm_'+side] = (elbow, Rfa); J['elbow_'+side] = (elbow, R.axis_frame(R.unit(S-elbow)+R.unit(elbow-wrist), elbow-(S+wrist)/2))
        J['hand_'+side] = (wrist, Rw); J['cuff_'+side] = (wrist, R.slerp(Rfa, Rw, .55-.45*planted))
        # fingers close until they meet steel or wood
        free = _clearance(J['chest'], sg > 0 and t < 5.25 or sg < 0 and 5 < t < C.HAND_L); mir = np.diag([sg, 1., 1.])
        for q, (fx, fy_, ls, rad) in enumerate(R.FINGERS):
            n = wander(t, sd+30+q, 6.)*tr; wanted = (8+20*c+3*q+2.4*n, 20+30*c+4*q+3*n, 14+18*c+2*q); spread = sg*(1.5-q if q else .1)*-5*(1-.5*c); base_rot = R.rz(-spread)
            ang = R.curl_until_contact(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, rad, wanted, free)
            for i, j in enumerate(R.finger_chain(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, ang)): J[f'f{q}{i}_{side}'] = j
        tb = mir@R.THUMB_FRAME@mir; ang = R.curl_until_contact(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, R.THUMB_RADIUS, (6+14*c, 14+20*c), free)
        for i, j in enumerate(R.finger_chain(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, ang)): J[f't{i}_{side}'] = j
    return J
