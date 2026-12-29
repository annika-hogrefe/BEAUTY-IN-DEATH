"""Solves the whole body at any moment: spine, neck, head, legs, arms and fingers. The eyes are part of the head."""
from functools import lru_cache
import numpy as np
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


CHEST, BODY, PELVIS, THIGH_L = 'chest', 'body', 'pelvis', 'thigh_l'
REACH = (-1, .18, .0)
# time, space, (wrist, rotation), curl 0 open .. 1 closed
RIGHT = [(-1, CHEST, _on_chest(.161, .124, REACH, .040, .052), .35), (.9, CHEST, _on_chest(.159, .122, REACH, .040, .052), .55), (2.1, CHEST, _on_chest(.164, .125, REACH, .042, .052), .25), (3.1, CHEST, _on_chest(.159, .122, REACH, .040, .052), .65), (4.1, CHEST, _on_chest(.163, .125, REACH, .041, .052), .3),
         (4.75, CHEST, _on_chest(.190, .160, (-1, .15, -.05), .048, .052), .2), (5.15, CHEST, (np.array([.265, .130, -.345]), R.hand_frame([-.35, .75, -.60], [.75, .55, .25])), .25), (5.6, PELVIS, (np.array([.360, .185, .020]), R.hand_frame([.05, .55, -.80], [.85, .35, .30])), .35),
         (6.1, PELVIS, (np.array([.420, .200, .060]), R.hand_frame([.25, .70, -.60], [.75, .20, .60])), .1), (6.48, BODY, (np.array([.500, .020, .400+body_ground(.5, .02)]), R.hand_frame([.45, .75, -.35], [.10, .20, .95])), .0),
         (C.HAND, BODY, _snow(.465, -.065, .050, [.50, .80, -.14], [-.05, .15, 1]), .05), (7.02, BODY, _snow(.470, -.070, .034, [.50, .80, -.20], [-.05, .2, 1]), .25), (7.28, BODY, _snow(.535, -.170, .040, [.72, .62, -.18], [.10, .2, 1]), .45), (C.SHOULDER, BODY, _snow(.625, -.330, .045, [.70, .68, -.14], [.35, .1, .93]), .55),
         (8.2, BODY, _snow(.625, -.340, .035, [.68, .70, -.20], [.42, .1, .9]), .5), (9.4, BODY, _snow(.622, -.335, .034, [.66, .72, -.20], [.42, .1, .9]), .75), (11, BODY, _snow(.624, -.338, .034, [.67, .71, -.20], [.42, .1, .9]), .5), (25, BODY, _snow(.625, -.340, .033, [.67, .71, -.20], [.43, .1, .9]), .42)]
LEFT = [(-1, PELVIS, (np.array([-.335, .130, -.040]), R.hand_frame([.06, .45, -.88], [-.88, .35, .15])), .45), (4.4, PELVIS, (np.array([-.335, .140, -.030]), R.hand_frame([.06, .50, -.86], [-.88, .35, .15])), .5), (5.0, PELVIS, (np.array([-.390, .210, .080]), R.hand_frame([-.10, .75, -.65], [-.70, .30, .60])), .15),
        (5.55, THIGH_L, (np.array([-.030, .138, -.215]), R.hand_frame([.10, .06, -1], [-.12, 1, .06])), .35), (6.25, THIGH_L, (np.array([-.034, .140, -.225]), R.hand_frame([.10, .06, -1], [-.12, 1, .06])), .5), (6.6, PELVIS, (np.array([-.400, .330, .180]), R.hand_frame([-.25, .85, .20], [-.55, -.10, .82])), .1),
        (7.1, PELVIS, (np.array([-.430, .320, .260]), R.hand_frame([-.35, .85, .30], [-.60, -.20, .75])), .15), (7.75, BODY, _snow(-.435, -.300, .050, [-.45, .88, -.10], [-.30, .1, .95]), .4), (8.3, BODY, _snow(-.440, -.300, .040, [-.45, .88, -.16], [-.34, .1, .93]), .5), (25, BODY, _snow(-.440, -.300, .038, [-.45, .88, -.16], [-.34, .1, .93]), .45)]


def _hand_target(keys, spaces, t):
    i = int(np.clip(sum(k[0] <= t for k in keys)-1, 0, len(keys)-2)); (t0, s0, (p0, r0), c0), (t1, s1, (p1, r1), c1) = keys[i], keys[i+1]
    u = np.clip((t-t0)/(t1-t0), 0, 1); w = u*u*(3-2*u); (P0, Q0), (P1, Q1) = spaces[s0], spaces[s1]
    if s0 == s1 == BODY or t < C.HAND-1.4 or t > C.SHOULDER: v = w
    else: v = .35*u+.65*w                      # carried through the fall without stopping at each key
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


@lru_cache(maxsize=4096)
def solve(t):
    """All joints at time t. Returns {name: (position, rotation)} in body coordinates."""
    t = float(t); b = float(breath(t)); f = C.frailty(t); J = {}
    # pelvis: its weight sways, and shaking legs carry the tremor upward
    x, y, h = C.PELVIS(t); on_feet = float(np.interp(t, [5.9, 6.4], [1, 0])); quake = float(np.interp(t, [4.6, 5.6, 6.2, 6.4], [.15, 1, 1.3, 0]))
    x += on_feet*(.013*wander(t, 101, .45)+.0025*quake*wander(t, 102, 5.)); y += on_feet*(.012*wander(t, 103, .5)+.003*quake*wander(t, 104, 5.5)); h += .004*quake*wander(t, 105, 6.)+C.ring(t, C.SEAT, .016, 3.2, 9)
    P = np.array([x, y, body_ground(x, y)+h]); fw, ri, tu = C.PELVIS_LEAN(t); Rp = R.lean(fw, ri, tu); J['pelvis'] = (P, Rp)
    # chest: lifts with each breath, is thrown by both impacts
    W = P+Rp@R.WAIST; fw, ri, tu = C.CHEST_LEAN(t)
    fw += f*1.3*wander(t, 111, .5)-1.5*b+C.ring(t, C.SEAT, 5.5, 2.3, 6)+C.ring(t, C.SHOULDER, -2.6, 3.0, 8); ri += f*1.2*wander(t, 112, .45)+C.ring(t, C.SEAT, 2, 2., 6); tu += f*.9*wander(t, 113, .4)
    Rc = R.lean(fw, ri, tu); T = W+Rc@(R.NOTCH+np.array([0, .006*b, .008*b])); J['chest'] = (T, Rc)
    for i, k in enumerate((.88, .62, .38, .16)): J[f'fauld{i}'] = (W, R.slerp(Rp, Rc, k))
    # head: he aims his eyes, but weight, pain and impact have a say
    yaw, pit, rol = C.gaze(t); k = f*float(np.interp(t, [8, 9], [1, .8]))
    yaw += k*(1.1*wander(t, 121, .55)+.20*wander(t, 122, 2.1)); pit += k*(.95*wander(t, 123, .6)+.22*wander(t, 124, 2.3))+.9*b+C.ring(t, 5.72, -2.2, 2.4, 6)+C.ring(t, C.SEAT, -8.5, 2.3, 6.5)+C.ring(t, C.HEAD, 5., 2.8, 7)
    m = _MICRO*float(np.interp(t, [0, 8, 16, 22, 24], [1, 1, .55, .15, .1])); yaw += m*(.10*wander(t, 131, 3.7)+.05*wander(t, 132, 7.)); pit += m*(.12*wander(t, 133, 3.3)+.05*wander(t, 134, 7.5))+C.ring(t, C.STEP, -1.5, 3.1, 7); rol += m*.09*wander(t, 135, 2.9)+C.ring(t, C.STEP, .9, 2.6, 6)
    rol += k*(1.1*wander(t, 125, .5)+.15*wander(t, 126, 1.8))+C.ring(t, C.SEAT, -3, 1.9, 6)+C.ring(t, C.HEAD, -4.5, 2.3, 6)
    # eyes roll down in their sockets, so the skull tips only part of the way
    look = lambda p_: R.rz(-(yaw-BODY_YAW))@R.rx(p_)@R.ry(-rol)
    Rh, Rg = look(pit*(float(np.interp(t, [7, 8.4], [.60, .36])) if pit < 0 else .85)), look(pit); N = T+Rc@R.NECK; Rn = R.slerp(Rc, Rh, .42); atlas = N+Rn@np.array([0, .012, R.NECK_LENGTH])
    J['neck'] = (N, Rn); J['head'] = (atlas, Rh); J['eye'] = (atlas+Rh@R.EYE, Rg)
    # legs
    for side, sg, foot, out in (('r', 1, C.FOOT_R, C.KNEE_OUT_R), ('l', -1, C.FOOT_L, C.KNEE_OUT_L)):
        x, y, h, up, toe = foot(t); hip = P+Rp@(R.HIP*[sg, 1, 1]); fy = R.rz(-sg*toe); Rf = fy@R.rx(up); ankle = np.array([x, y, body_ground(x, y)+h])+Rf@np.array([0, 0, R.ANKLE_HEIGHT])
        pole = fy@np.array([sg*float(out(t)[0]), 1, .55]); knee, end = R.two_bone(hip, ankle, R.THIGH, R.SHIN, pole)
        front = R.unit(knee-(hip+end)/2+1e-3*pole) if np.linalg.norm(knee-(hip+end)/2) > .03 else R.unit(pole)
        Rt, Rs = R.axis_frame(hip-knee, front), R.axis_frame(knee-end, front); Rk = R.slerp(Rt, Rs, .5)
        J['thigh_'+side], J['shin_'+side], J['knee_'+side], J['foot_'+side] = (hip, Rt), (knee, Rs), (knee, Rk), (end, Rf)
        hinge = P+Rp@np.array([sg*.088, .108, -.040]); J['tasset_'+side] = (hinge, R.slerp(Rp, Rt, .90))
    # arms
    spaces = {CHEST: J['chest'], PELVIS: J['pelvis'], BODY: (np.zeros(3), np.eye(3)), THIGH_L: J['thigh_l']}
    for side, sg, keys in (('r', 1, RIGHT), ('l', -1, LEFT)):
        S = T+Rc@(R.SHOULDER*[sg, 1, 1]); w, Rw, c = _hand_target(keys, spaces, t); tr = float(np.interp(t, [0, 4, 5, 6.2, 6.7, 9, 14, 20], [1., 1.3, 1.6, 1.2, .3, .5, .2, 0])); sd = 200 if sg > 0 else 260
        w = w+tr*np.array([.0011*wander(t, sd+k, 8.)+.0016*wander(t, sd+5+k, 2.) for k in range(3)])
        Rw = Rw@R.rx(1.2*tr*wander(t, sd+11, 8.))@R.ry(1.4*tr*wander(t, sd+12, 7.))@R.rz(1.2*tr*wander(t, sd+13, 3.))
        pole = Rc@np.array([sg*.75, -.35, -.85]) if sg > 0 else Rc@np.array([sg*.8, -.55, -.55])
        lying = float(np.interp(t, [6.2, 6.9, 7.6], [0, .5, 1])); pole = pole*(1-lying)+np.array([sg*.6, -.35, -.6])*lying
        elbow, wrist = R.two_bone(S, w, R.UPPER_ARM, R.FOREARM, pole); Ru = R.axis_frame(S-elbow, Rc@np.array([sg*.35, 1, 0])); fdir = R.unit(wrist-elbow)
        bend = np.degrees(np.arccos(np.clip(fdir@Rw[:, 1], -1, 1)))
        Rfa = R.hand_frame(fdir, Rw[:, 2] if abs(fdir@Rw[:, 2]) < .97 else Rw[:, 1])
        if bend > 48: Rw = R.slerp(Rfa, Rw, 48/bend)                     # a wrist in a gauntlet bends no further
        J['shoulder_'+side] = (S, R.slerp(Rc, Ru, .5)); J['upperarm_'+side] = (S, Ru); J['forearm_'+side] = (elbow, Rfa); J['elbow_'+side] = (elbow, R.axis_frame(R.unit(S-elbow)+R.unit(elbow-wrist), elbow-(S+wrist)/2))
        J['hand_'+side] = (wrist, Rw); J['cuff_'+side] = (wrist, R.slerp(Rfa, Rw, .55))
        # fingers close until they meet steel or wood
        free = _clearance(J['chest'], sg > 0 and t < 5.6); mir = np.diag([sg, 1., 1.])
        for q, (fx, fy_, ls, rad) in enumerate(R.FINGERS):
            n = wander(t, sd+30+q, 6.)*tr; wanted = (8+20*c+3*q+2.4*n, 20+30*c+4*q+3*n, 14+18*c+2*q); spread = sg*(1.5-q if q else .1)*-5*(1-.5*c); base_rot = R.rz(-spread)
            ang = R.curl_until_contact(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, rad, wanted, free)
            for i, j in enumerate(R.finger_chain(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, ang)): J[f'f{q}{i}_{side}'] = j
        tb = mir@R.THUMB_FRAME@mir; ang = R.curl_until_contact(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, R.THUMB_RADIUS, (6+14*c, 14+20*c), free)
        for i, j in enumerate(R.finger_chain(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, ang)): J[f't{i}_{side}'] = j
    return J
