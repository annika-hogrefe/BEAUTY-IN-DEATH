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
# time, space, (wrist, rotation), curl 0 open .. 1 closed
_dig_r = _snow(*C.PALM_R, .100, [-.05, .66, -.75], [.10, .74, .66]); _dig_l = _snow(*C.PALM_L, .100, [.08, .66, -.75], [-.10, .74, .66])
RIGHT = [(-1, CHEST, _on_chest(.161, .124, REACH, .040, .052), .35), (.9, CHEST, _on_chest(.159, .122, REACH, .040, .052), .55), (2.1, CHEST, _on_chest(.164, .125, REACH, .042, .052), .25), (3.1, CHEST, _on_chest(.159, .122, REACH, .040, .052), .65), (4.6, CHEST, _on_chest(.163, .125, REACH, .041, .052), .3),
         (6.3, CHEST, _on_chest(.164, .125, REACH, .042, .052), .45), (6.7, CHEST, _on_chest(.166, .126, REACH, .043, .052), .3), (7.42, CHEST, _on_chest(.163, .126, REACH, .042, .052), .4), (7.64, CHEST, (np.array([.235, .190, -.200]), R.hand_frame([-.30, .85, .10], [.60, .10, .75])), .2),
         (7.88, CHEST, (np.array([.235, .360, -.030]), R.hand_frame([-.05, .90, .35], [.10, -.40, .90])), .0), (C.HAND_R, BODY, _dig_r, .1), (8.5, BODY, _snow(*C.PALM_R, .088, [-.05, .66, -.75], [.10, .74, .66]), .45), (10, BODY, _snow(*C.PALM_R, .086, [-.05, .66, -.75], [.10, .74, .66]), .6),
         (12.95, BODY, _snow(*C.PALM_R, .086, [-.05, .66, -.75], [.10, .74, .66]), .5), (13.25, BODY, _snow(.215, .60, .150, [-.05, .66, -.75], [.10, .74, .66]), .3), (13.65, BODY, _snow(*C.PUSH_R, .092, [-.05, .66, -.75], [.10, .74, .66]), .2), (14.2, BODY, _snow(*C.PUSH_R, .086, [-.05, .66, -.75], [.10, .74, .66]), .5), (25, BODY, _snow(*C.PUSH_R, .084, [-.05, .66, -.75], [.10, .74, .66]), .45)]
_m = (-.88, .35, .15)
LEFT = [(-1, PELVIS, _side(-.345, .02, -.060, (.05, .25, -.95), _m), .45), (.45, PELVIS, _side(-.345, .185, -.010, (.10, .60, -.78), _m), .4), (1.45, PELVIS, _side(-.350, .030, -.055, (.05, .28, -.95), _m), .5), (2.5, PELVIS, _side(-.350, .200, .000, (.10, .62, -.76), _m), .35), (3.6, PELVIS, _side(-.345, .040, -.050, (.05, .30, -.95), _m), .5),
        (4.75, PELVIS, _side(-.355, .190, .000, (.10, .60, -.78), _m), .35), (5.5, PELVIS, _side(-.390, .200, .060, (-.05, .70, -.70), (-.75, .35, .50)), .15), (6.1, PELVIS, _side(-.400, .240, .130, (-.10, .80, -.55), (-.60, .35, .70)), .1), (6.6, PELVIS, _side(-.370, .200, .060, (.05, .70, -.70), (-.70, .35, .55)), .3), (7.35, PELVIS, _side(-.365, .230, .110, (.05, .80, -.55), (-.60, .35, .70)), .3),
        (7.68, CHEST, (np.array([-.245, .390, .010]), R.hand_frame([.10, .92, .25], [-.15, -.30, .93])), .0), (C.HAND_L, BODY, _dig_l, .0), (8.35, BODY, _snow(*C.PALM_L, .088, [.08, .66, -.75], [-.10, .74, .66]), .35), (10.2, BODY, _snow(*C.PALM_L, .086, [.08, .66, -.75], [-.10, .74, .66]), .6),
        (11.9, BODY, _snow(*C.PALM_L, .086, [.08, .66, -.75], [-.10, .74, .66]), .5), (12.25, BODY, _snow(-.245, .63, .150, [.08, .66, -.75], [-.10, .74, .66]), .3), (12.7, BODY, _snow(*C.PUSH_L, .092, [.08, .66, -.75], [-.10, .74, .66]), .2), (13.2, BODY, _snow(*C.PUSH_L, .086, [.08, .66, -.75], [-.10, .74, .66]), .5), (25, BODY, _snow(*C.PUSH_L, .084, [.08, .66, -.75], [-.10, .74, .66]), .45)]


def _hand_target(keys, spaces, t):
    i = int(np.clip(sum(k[0] <= t for k in keys)-1, 0, len(keys)-2)); (t0, s0, (p0, r0), c0), (t1, s1, (p1, r1), c1) = keys[i], keys[i+1]
    u = np.clip((t-t0)/(t1-t0), 0, 1); w = u*u*(3-2*u); (P0, Q0), (P1, Q1) = spaces[s0], spaces[s1]
    v = .45*u+.55*w if 7.42 < t < C.HAND_R else w            # flung forward without stopping at each key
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
    ts = np.arange(-1.5, 7.5, 1/96); a = {s: np.array([_sole(s, t)[0] for t in ts]) for s in 'rl'}; lift = {s: np.array([C.foot(s, t)[2]+.055 for t in ts]) for s in 'rl'}
    bear = lift['l']-lift['r']; x = gaussian_filter1d(np.clip(bear/.05, -1, 1)*.040, 20)-.004; y = gaussian_filter1d((a['r'][:, 1]+a['l'][:, 1])/2, 26)+.035
    top = np.min([a[s][:, 2]+np.sqrt(np.maximum(LEG**2-(x+sg*R.HIP[0]-a[s][:, 0])**2-(y-a[s][:, 1])**2, .2)) for s, sg in (('r', 1), ('l', -1))], axis=0)-R.HIP[2]
    return ts, x, y, gaussian_filter1d(minimum_filter1d(top, 21), 12)-.012


_WT, _WX, _WY, _WH = _walk()
KNEE = {s: np.array([*k, body_ground(*k)+.052]) for s, k in (('r', C.KNEE_R), ('l', C.KNEE_L))}
HEEL = {s: KNEE[s]+R.SHIN*R.unit([(.01 if s == 'r' else -.01), -1., .30]) for s in 'rl'}                  # ankles once he kneels


def _pelvis(t, Rp):
    on = float(np.interp(t, [4.9, 5.6], [0, 1])); on = on*on*(3-2*on); px, py = C.PELVIS(t); x = float(np.interp(t, _WT, _WX))*(1-on)+px*on; y = float(np.interp(t, _WT, _WY))*(1-on)+py*on
    # on his knees, thigh length alone decides how high his hips are
    z = [KNEE[s][2]+np.sqrt(max(R.THIGH**2-float(((np.array([x, y, 0])+Rp@(R.HIP*[sg, 1, 1])-KNEE[s])[:2]**2).sum()), .02))-(Rp@(R.HIP*[sg, 1, 1]))[2] for s, sg in (('r', 1), ('l', -1))]; low = min(z)
    k = float(C.SINK(t)[0]) if t < C.KNEES else 1.; return np.array([x, y, float(np.interp(t, _WT, _WH))*(1-k)+low*k])


@lru_cache(maxsize=4096)
def solve(t):
    """All joints at time t. Returns {name: (position, rotation)} in body coordinates."""
    t = float(t); b = float(breath(t)); f = C.frailty(t); J = {}
    fw, ri, tu = C.PELVIS_LEAN(t); Rp = R.lean(fw+C.ring(t, C.KNEES, 2.5, 2.6, 7), ri, tu); P = _pelvis(t, Rp); J['pelvis'] = (P, Rp)
    quake = float(np.interp(t, [4.8, 5.6, C.KNEES-.05, C.KNEES], [.1, 1, 1.2, 0])); P = P+quake*np.array([.0025*wander(t, 102, 5.), .003*wander(t, 104, 5.5), -.003*abs(wander(t, 105, 6.))]); J['pelvis'] = (P, Rp)
    step = sum(C.ring(t, b, 1., 2.6, 6) for _, _, b, *_ in C.STEPS)
    # chest: lifts with each breath, is thrown by every impact. Once his hands are in the snow, his arms hold it up.
    W = P+Rp@R.WAIST; fw, ri, tu = C.CHEST_LEAN(t); propped = float(np.interp(t, [C.HAND_L, C.HAND_L+.3], [0, 1])); sag = float(np.interp(t, [8.3, 9, 14, 24], [0, 1, .8, .1]))
    fw += f*(1-.6*propped)*1.3*wander(t, 111, .5)-1.5*b+1.1*step+C.ring(t, C.KNEES, 6.5, 2.2, 5.5)+C.ring(t, C.HAND_L, 3.5, 3.0, 7)+.5*sag*wander(t, 114, 6.); ri += f*1.2*wander(t, 112, .45)+C.ring(t, C.KNEES, -2, 2., 6)+C.ring(t, C.HAND_L, -3, 2.4, 6); tu += f*.9*wander(t, 113, .4)
    def torso(q): Rc = R.lean(q, ri, tu); return W+Rc@(R.NOTCH+np.array([0, .006*b, .008*b])), Rc
    arrive = float(np.interp(t, [C.HAND_L-.40, C.HAND_L], [0, 1])); arrive = arrive*arrive*(3-2*arrive)
    if arrive > 0:             # he can not be higher than his arms are long: his body follows his hands down
        at = dict(body=(np.zeros(3), np.eye(3)), chest=(W, Rp), pelvis=(P, Rp)); palm = [(sg, _hand_target(keys, at, max(t, land))[0]) for sg, keys, land in ((1, RIGHT, C.HAND_R), (-1, LEFT, C.HAND_L))]
        def over(q): T, Rc = torso(q); return max(np.linalg.norm(T+Rc@(R.SHOULDER*[sg, 1, 1])-w) for sg, w in palm)-(R.UPPER_ARM+R.FOREARM)*.994
        if over(fw) > 0:       # lean further, up to the angle where both arms just reach
            q = np.arange(fw, fw+110, 4.); o = [over(v) for v in q]; n = next((k for k, v in enumerate(o) if v <= 0), int(np.argmin(o))); a, c = q[max(n-1, 0)], q[n]
            for _ in range(16): m = (a+c)/2; a, c = (m, c) if over(m) > 0 else (a, m)
            fw += (c-fw)*arrive
    T, Rc = torso(fw); J['chest'] = (T, Rc)
    for i, k in enumerate((.88, .62, .38, .16)): J[f'fauld{i}'] = (W, R.slerp(Rp, Rc, k))
    # head: he aims his eyes, but weight, pain and impact have a say
    yaw, pit, rol = C.gaze(t); k = f*float(np.interp(t, [8, 9], [1, .8]))
    yaw += k*(1.1*wander(t, 121, .55)+.20*wander(t, 122, 2.1)); pit += k*(.95*wander(t, 123, .6)+.22*wander(t, 124, 2.3))+.9*b-1.3*step+C.ring(t, C.KNEES, -7.5, 2.3, 6)+C.ring(t, C.HAND_L, -7, 2.5, 6)+C.ring(t, C.HAND_R, -2.5, 2.8, 7)
    m = _MICRO*float(np.interp(t, [0, 8, 16, 22, 24], [1, 1, .55, .15, .1])); yaw += m*(.10*wander(t, 131, 3.7)+.05*wander(t, 132, 7.)); pit += m*(.12*wander(t, 133, 3.3)+.05*wander(t, 134, 7.5)); rol += m*.09*wander(t, 135, 2.9)
    rol += k*(1.1*wander(t, 125, .5)+.15*wander(t, 126, 1.8))+sum((1 if s == 'r' else -1)*C.ring(t, b_, .8, 1.8, 5) for s, _, b_, *_ in C.STEPS)+C.ring(t, C.KNEES, 2.5, 1.9, 6)+C.ring(t, C.HAND_L, -4, 2.3, 6)
    # the skull carries most of the movement, the eyes in their sockets the rest
    look = lambda p_, y_: R.rz(-(y_-BODY_YAW))@R.rx(p_)@R.ry(-rol)
    Rh, Rg = look(pit-float(C.EYES(t)[0]), BODY_YAW+(yaw-BODY_YAW)*.80), look(pit, yaw); N = T+Rc@R.NECK; Rn = R.slerp(Rc, Rh, .42); atlas = N+Rn@np.array([0, .012, R.NECK_LENGTH])
    J['neck'] = (N, Rn); J['head'] = (atlas, Rh); J['eye'] = (atlas+Rh@R.EYE, Rg)
    # legs
    for side, sg in (('r', 1), ('l', -1)):
        ankle, Rf, fy = _sole(side, min(t, 5.2)); hip = P+Rp@(R.HIP*[sg, 1, 1]); down = float(np.interp(t, [5.35, C.KNEES], [0, 1])); down = down*down*(3-2*down); pole = fy@np.array([sg*.10, 1, .55])
        if down > 0: ankle = ankle*(1-down)+HEEL[side]*down; Rf = R.slerp(Rf, fy@R.rx(-72), down); pole = R.unit(pole)*(1-down)+R.unit(KNEE[side]-(hip+ankle)/2)*down
        if t < C.KNEES: knee, end = R.two_bone(hip, ankle, R.THIGH, R.SHIN, pole)
        else:          # the knee stays where it sank in; a few millimetres of give keep the thigh its true length
            d = KNEE[side]-hip; flat = R.unit([d[0], d[1], 0]); knee = hip+flat*np.sqrt(max(R.THIGH**2-d[2]**2, 0))+np.array([0, 0, d[2]]) if abs(d[2]) < R.THIGH else hip+R.THIGH*R.unit(d); end = knee+R.SHIN*R.unit(HEEL[side]-knee)
        front = R.unit(knee-(hip+end)/2+1e-3*pole) if np.linalg.norm(knee-(hip+end)/2) > .03 else R.unit(pole)
        Rt, Rs = R.axis_frame(hip-knee, front), R.axis_frame(knee-end, front); Rk = R.slerp(Rt, Rs, .5)
        J['thigh_'+side], J['shin_'+side], J['knee_'+side], J['foot_'+side] = (hip, Rt), (knee, Rs), (knee, Rk), (end, Rf)
        hinge = P+Rp@np.array([sg*.088, .108, -.040]); J['tasset_'+side] = (hinge, R.slerp(Rp, Rt, .90))
    # arms
    spaces = {CHEST: J['chest'], PELVIS: J['pelvis'], BODY: (np.zeros(3), np.eye(3))}
    for side, sg, keys in (('r', 1, RIGHT), ('l', -1, LEFT)):
        S = T+Rc@(R.SHOULDER*[sg, 1, 1]); w, Rw, c = _hand_target(keys, spaces, t); tr = float(np.interp(t, [0, 4, 5, 7.4, 7.7, 8.2, 14, 20], [1., 1.2, 1.5, 1.5, .4, .25, .1, 0])); sd = 200 if sg > 0 else 260
        w = w+tr*np.array([.0011*wander(t, sd+k, 8.)+.0016*wander(t, sd+5+k, 2.) for k in range(3)])
        Rw = Rw@R.rx(1.2*tr*wander(t, sd+11, 8.))@R.ry(1.4*tr*wander(t, sd+12, 7.))@R.rz(1.2*tr*wander(t, sd+13, 3.))
        pole = Rc@np.array([sg*.75, -.35, -.85]) if sg > 0 else Rc@np.array([sg*.8, -.55, -.55])
        planted = float(np.interp(t, [7.5, 8.0], [0, 1])); pole = pole*(1-planted)+(Rc@np.array([sg*.80, -.10, -.75]))*planted
        elbow, wrist = R.two_bone(S, w, R.UPPER_ARM, R.FOREARM, pole); Ru = R.axis_frame(S-elbow, Rc@np.array([sg*.35, 1, 0])); fdir = R.unit(wrist-elbow)
        bend = np.degrees(np.arccos(np.clip(fdir@Rw[:, 1], -1, 1)))
        Rfa = R.hand_frame(fdir, Rw[:, 2] if abs(fdir@Rw[:, 2]) < .97 else Rw[:, 1])
        if bend > 48: Rw = R.slerp(Rfa, Rw, 48/bend)                     # a wrist in a gauntlet bends no further
        J['shoulder_'+side] = (S, R.slerp(Rc, Ru, .5)); J['upperarm_'+side] = (S, Ru); J['forearm_'+side] = (elbow, Rfa); J['elbow_'+side] = (elbow, R.axis_frame(R.unit(S-elbow)+R.unit(elbow-wrist), elbow-(S+wrist)/2))
        J['hand_'+side] = (wrist, Rw); J['cuff_'+side] = (wrist, R.slerp(Rfa, Rw, .55-.45*planted))
        # fingers close until they meet steel or wood
        free = _clearance(J['chest'], sg > 0 and t < 7.6); mir = np.diag([sg, 1., 1.])
        for q, (fx, fy_, ls, rad) in enumerate(R.FINGERS):
            n = wander(t, sd+30+q, 6.)*tr; wanted = (8+20*c+3*q+2.4*n, 20+30*c+4*q+3*n, 14+18*c+2*q); spread = sg*(1.5-q if q else .1)*-5*(1-.5*c); base_rot = R.rz(-spread)
            ang = R.curl_until_contact(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, rad, wanted, free)
            for i, j in enumerate(R.finger_chain(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, ang)): J[f'f{q}{i}_{side}'] = j
        tb = mir@R.THUMB_FRAME@mir; ang = R.curl_until_contact(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, R.THUMB_RADIUS, (6+14*c, 14+20*c), free)
        for i, j in enumerate(R.finger_chain(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, ang)): J[f't{i}_{side}'] = j
    return J
