"""Solves the whole body at any moment: spine, neck, head, legs, arms and fingers. The eyes are part of the head."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from animation import collapse as C
from animation.breathing import breath
from animation.strength import hang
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


CHEST, BODY, PELVIS, LAP_R, LAP_L = 'chest', 'body', 'pelvis', 'lap_r', 'lap_l'
REACH = (-1, .18, .0)
_side = lambda x, y, z, f=(.06, .45, -.88), b=(.88, .35, .15): (np.array([x, y, z]), R.hand_frame(f, b))
# time, space, (wrist, rotation), curl 0 open .. 1 closed. His right hand holds a shaft, slips off it onto his thigh, then finds the snow beside him.
_dig = ([.45, .62, -.60], [.45, .30, .75])
_lap = lambda side, out, up, down: (np.array([side*out, up, -down]), R.hand_frame([-.12*side, -.10, -1.], [.25*side, 1, 0]))          # lying on his thigh, carried along by it
RIGHT = [(-1, CHEST, _on_chest(.201, .124, REACH, .040, .052), .35), (1.1, CHEST, _on_chest(.199, .122, REACH, .040, .052), .55), (2.0, CHEST, _on_chest(.204, .125, REACH, .042, .052), .25), (2.9, CHEST, _on_chest(.199, .122, REACH, .040, .052), .60), (3.8, CHEST, _on_chest(.203, .125, REACH, .041, .052), .3),
         (4.45, CHEST, _on_chest(.204, .125, REACH, .042, .052), .5), (4.98, CHEST, _on_chest(.206, .126, REACH, .043, .052), .25), (5.24, CHEST, (np.array([.262, .190, -.225]), R.hand_frame([-.10, .90, -.30], [.60, .30, .70])), .15),
         (5.60, BODY, (np.array([.470, .310, .330]), R.hand_frame([.55, .70, -.45], [.10, .40, .90])), .05), (C.HAND_R, BODY, _snow(*C.PALM_R, .100, *_dig), .05), (6.10, BODY, _snow(*C.PALM_R, .070, *_dig), .25), (6.45, BODY, _snow(.650, .230, .066, [.25, .80, -.40], [.35, .25, .85]), .4), (6.85, BODY, _snow(.680, .220, .062, [-.25, .90, -.25], [.32, .15, .90]), .4), (7.6, BODY, _snow(*C.REST_R, .056, [-.42, .87, -.16], [.27, .10, .92]), .5), (26, BODY, _snow(*C.REST_R, .055, [-.42, .87, -.15], [.27, .10, .92]), .4)]
_m = (-.88, .35, .15)
# the left arm swings with his steps, lifts a little when he sways, then lies on his thigh and is simply carried along
LEFT = [(-1, PELVIS, _side(-.345, .120, -.035, (.08, .42, -.88), _m), .45), (.75, PELVIS, _side(-.345, .035, -.055, (.05, .28, -.95), _m), .5), (2.0, PELVIS, _side(-.350, .185, -.005, (.10, .60, -.78), _m), .38), (2.75, PELVIS, _side(-.352, .120, -.020, (.08, .50, -.86), _m), .4),
        (3.30, PELVIS, _side(-.385, .165, .035, (.0, .66, -.75), (-.80, .35, .40)), .2), (4.0, PELVIS, _side(-.372, .150, .010, (.04, .58, -.80), (-.82, .35, .35)), .35), (4.62, PELVIS, _side(-.385, .205, .060, (.0, .70, -.70), (-.76, .35, .48)), .2), (5.06, PELVIS, _side(-.400, .245, .165, (-.02, .88, -.42), (-.70, .30, .62)), .12), (5.46, LAP_L, _lap(-1, .055, .180, .160), .2), (5.80, LAP_L, _lap(-1, .060, .196, .140), .15), (6.02, LAP_L, _lap(-1, .070, .212, .115), .05),
        (6.36, PELVIS, _side(-.290, .195, .160, (.10, .90, -.30), (-.70, .10, .70)), .2), (6.72, PELVIS, _side(-.330, .135, .095, (.0, .85, -.40), (-.80, .10, .55)), .3), (C.HAND_L, BODY, _snow(*C.REST_L, .070, [-.80, .20, -.15], [-.10, -.35, .90]), .3), (7.5, BODY, _snow(*C.REST_L, .058, [-.80, .22, -.08], [-.10, -.30, .93]), .4), (26, BODY, _snow(*C.REST_L, .055, [-.80, .22, -.06], [-.10, -.30, .93]), .35)]


def _hand_target(keys, spaces, t):
    i = int(np.clip(sum(k[0] <= t for k in keys)-1, 0, len(keys)-2)); (t0, s0, (p0, r0), c0), (t1, s1, (p1, r1), c1) = keys[i], keys[i+1]
    u = np.clip((t-t0)/(t1-t0), 0, 1); w = u*u*(3-2*u); (P0, Q0), (P1, Q1) = spaces[s0], spaces[s1]
    v = .6*u+.4*w if keys is RIGHT and 4.98 < t < C.HAND_R or keys is LEFT and 4.0 < t < C.HAND_L else w            # a limp arm does not stop at each key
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
    ts = np.arange(-1.5, 6.5, 1/96); a = {s: np.array([_sole(s, t)[0] for t in ts]) for s in 'rl'}; lift = {s: np.array([C.foot(s, t)[2]+.055 for t in ts]) for s in 'rl'}
    bear = lift['l']-lift['r']; on = .5+.5*np.clip(bear/.05, -1, 1); x = gaussian_filter1d(.62*(a['r'][:, 0]*on+a['l'][:, 0]*(1-on)), 17)-.004; y = gaussian_filter1d((a['r'][:, 1]+a['l'][:, 1])/2, 22)+.045
    top = np.min([a[s][:, 2]+np.sqrt(np.maximum(LEG**2-(x+sg*R.HIP[0]-a[s][:, 0])**2-(y-a[s][:, 1])**2, .2)) for s, sg in (('r', 1), ('l', -1))], axis=0)-R.HIP[2]
    return ts, x, y, gaussian_filter1d(minimum_filter1d(top, 21), 12)-.012


_WT, _WX, _WY, _WH = _walk()
KNEE = {s: np.array([*k, body_ground(*k)+.052]) for s, k in (('r', C.KNEE_R), ('l', C.KNEE_L))}
HEEL = {s: KNEE[s]+R.SHIN*R.unit([(.01 if s == 'r' else -.01), -1., .30]) for s in 'rl'}                  # ankles once he kneels


def _ease(t, a, b): k = float(np.clip((t-a)/(b-a), 0, 1)); return k*k*(3-2*k)


def _pelvis(t, Rp):
    on = _ease(t, 3.72, 4.45); px, py = C.PELVIS(t); sr, sf = C.sway(t); x = float(np.interp(t, _WT, _WX))*(1-on)+px*on+.010*sr; y = float(np.interp(t, _WT, _WY))*(1-on)+py*on+.008*sf
    # on his knees, thigh length alone decides how high his hips are; the right knee is down first and carries him alone for a moment
    zr, zl = [KNEE[s][2]+np.sqrt(max(R.THIGH**2-float(((np.array([x, y, 0])+Rp@(R.HIP*[sg, 1, 1])-KNEE[s])[:2]**2).sum()), .02))-(Rp@(R.HIP*[sg, 1, 1]))[2] for s, sg in (('r', 1), ('l', -1))]; both = _ease(t, C.KNEE_DOWN_L-.20, C.KNEE_DOWN_L+.06); low = zr*(1-both)+min(zr, zl)*both
    k = float(np.clip(C.SINK(t)[0], 0, 1)); z = (float(np.interp(t, _WT, _WH))-float(C.SAG(t)[0]))*(1-k)+low*k
    f = _ease(t, C.TOPPLE, C.TOPPLE+.40); return np.array([x, y, z*(1-f)+(body_ground(x, y)+float(C.DROP(t)[0]))*f])       # sliding off his heels: nothing holds him up any more


@lru_cache(maxsize=16384)
def trunk(t):
    """Pelvis and chest at time t: (pelvis position, rotation), waist pivot, (throat position, chest rotation)."""
    b = float(breath(t)); f = C.frailty(t)
    fw, ri, tu = C.PELVIS_LEAN(t); sr, sf = C.sway(t); Rp = R.lean(fw+.25*sf, ri+.25*sr, tu); P = _pelvis(t, Rp)
    quake = float(np.interp(t, [2.4, 3.4, 4.5, C.KNEE_DOWN_R], [.1, .9, 1., 0])); P = P+quake*np.array([.0020*wander(t, 102, 5.), .0022*wander(t, 104, 5.5), -.0025*abs(wander(t, 105, 6.))])
    step = sum(C.ring(t, b_, 1.5*g, 2.0, 5.5) for (_, _, b_, *_), g in zip(C.STEPS, C.HEAVY))
    # chest: lifts with each breath, sways with him, and gives a little at every contact
    W = P+Rp@R.WAIST; fw, ri, tu = C.CHEST_LEAN(t); lying = float(np.interp(t, [C.SHOULDER, C.HEAD+.4], [0, 1])); f_ = f*(1-.75*lying)
    fw += .55*sf+f_*1.3*wander(t, 111, .5)-1.5*b*(1-.6*lying)+1.0*step+C.ring(t, C.KNEE_DOWN_R, 2.6, 1.9, 6)+C.ring(t, C.HIP, 1.8, 2.2, 7)-C.ring(t, C.HEAD, 1.2, 2.6, 7); ri += .60*sr+f_*1.2*wander(t, 112, .45)+C.ring(t, C.KNEE_DOWN_R, 1.5, 1.8, 6)-C.ring(t, C.KNEE_DOWN_L, 1.3, 1.9, 6)-C.ring(t, C.HIP, 1.6, 2.3, 7)+C.ring(t, C.HEAD, 1.4, 2.1, 6); tu += f_*.9*wander(t, 113, .4)
    prop = float(np.interp(t, [C.HAND_R, C.HAND_R+.08, 6.25, 6.45], [0, 1, 1, 0])); ri += prop*.6*wander(t, 114, 5.5); fw += prop*.45*wander(t, 115, 5.)          # the arm that should hold him gives
    Rc = R.lean(fw, ri, tu); return P, Rp, W, W+Rc@(R.NOTCH+np.array([0, .006*b, .008*b])), Rc


# ------------------------------------------------------------------------------------------- the head on its neck
_look = lambda yaw, pitch, roll: R.rz(-(yaw-BODY_YAW))@R.rx(pitch)@R.ry(-roll)


def _aim(t):
    """Where his neck pulls his gaze: what he tries to look at while he can hold his head, the way it hangs from his chest once he cannot."""
    b = float(breath(t)); k = C.frailty(t); sr, sf = C.sway(t); step = sum(C.ring(t, b_, 1.6*g, 2.2, 5.5) for (_, _, b_, *_), g in zip(C.STEPS, C.HEAVY)); yaw, pit, rol = C.GAZE(t)
    yaw += k*(1.1*wander(t, 121, .55)+.20*wander(t, 122, 2.1)); pit += k*(.95*wander(t, 123, .6)+.22*wander(t, 124, 2.3))+.9*b-1.1*step-.25*sf
    rol += -.45*sr+k*(1.1*wander(t, 125, .5)+.15*wander(t, 126, 1.8))+sum((1 if s == 'r' else -1)*C.ring(t, b_, 1.4*g, 1.6, 4.5) for (s, _, b_, *_), g in zip(C.STEPS, C.HEAVY))
    held, limp = _look(yaw, pit, rol), float(C.LIMP(t)[0])
    if limp <= 0: return held
    turn, bend, tip = C.NECK(t); return R.slerp(held, trunk(t)[4]@R.rz(-turn)@R.rx(bend)@R.ry(-tip), limp)


@lru_cache(maxsize=1)
def _head(): return hang(_aim, lambda t: (lambda q: q[3]+q[4]@R.NECK)(trunk(round(float(t), 6))), C.FIRM)


@lru_cache(maxsize=4096)
def solve(t):
    """All joints at time t. Returns {name: (position, rotation)} in body coordinates."""
    t = float(t); J = {}; P, Rp, W, T, Rc = trunk(t); J['pelvis'] = (P, Rp); J['chest'] = (T, Rc)
    for i, k in enumerate((.88, .62, .38, .16)): J[f'fauld{i}'] = (W, R.slerp(Rp, Rc, k))
    # his eyes are part of his head, his head hangs on his neck, his neck is carried by his chest
    m = _MICRO*float(np.interp(t, [0, 6, 12.5, 17.5, 19.5], [1, 1, .55, .15, .1]))
    Rg = _head()(t)@R.rz(m*(.10*wander(t, 131, 3.7)+.05*wander(t, 132, 7.)))@R.rx(m*(.12*wander(t, 133, 3.3)+.05*wander(t, 134, 7.5)))@R.ry(m*.09*wander(t, 135, 2.9)); Rh = Rg@R.rx(-float(C.EYES(t)[0]))
    N = T+Rc@R.NECK; Rn = R.slerp(Rc, Rh, .42); atlas = N+Rn@np.array([0, .012, R.NECK_LENGTH])
    J['neck'] = (N, Rn); J['head'] = (atlas, Rh); J['eye'] = (atlas+Rh@R.EYE, Rg)
    # legs
    for side, sg in (('r', 1), ('l', -1)):
        ankle, Rf, fy = _sole(side, min(t, C.STEPS[-1][2]+.14)); hip = P+Rp@(R.HIP*[sg, 1, 1]); a, land = C.FOLD_R if sg > 0 else C.FOLD_L; down = _ease(t, a, land+.05); pole = fy@np.array([sg*.10, 1, .55])
        if down > 0: ankle = ankle*(1-down)+HEEL[side]*down; Rf = R.slerp(Rf, fy@R.rx(-72), down); pole = R.unit(pole)*(1-down)+R.unit(KNEE[side]-(hip+ankle)/2)*down
        knee, end = R.two_bone(hip, ankle, R.THIGH, R.SHIN, pole); rest = _ease(t, land-.09, land+.09)
        if rest > 0:   # the knee stays where it sank in; a few millimetres of give keep the thigh its true length
            d = KNEE[side]-hip; flat = R.unit([d[0], d[1], 0]); knee_ = hip+flat*np.sqrt(max(R.THIGH**2-d[2]**2, 0))+np.array([0, 0, d[2]]) if abs(d[2]) < R.THIGH else hip+R.THIGH*R.unit(d); end_ = knee_+R.SHIN*R.unit(HEEL[side]-knee_)
            pole = R.unit(knee-(hip+end)/2)*(1-rest)+R.unit(knee_-(hip+end_)/2)*rest; knee, end = R.two_bone(hip, end*(1-rest)+end_*rest, R.THIGH, R.SHIN, pole)
        if t > C.TOPPLE:        # his legs only follow now: shins and knees come out of the snow as his weight rolls off them
            k = _ease(t, C.TOPPLE, C.TOPPLE+.58); q = (C.ANKLE_R if sg > 0 else C.ANKLE_L)(t); free = np.array([q[0], q[1], body_ground(q[0], q[1])+q[2]])
            pole = R.unit(knee-(hip+end)/2)*(1-k)+R.unit((C.KNEE_AIM_R if sg > 0 else C.KNEE_AIM_L)(t))*k; knee, end = R.two_bone(hip, end*(1-k)+free*k, R.THIGH, R.SHIN, pole)
            Rf = R.slerp(Rf, R.axis_frame(knee-end, R.unit(pole))@R.rx(-28), k)
        front = R.unit(knee-(hip+end)/2+1e-3*pole) if np.linalg.norm(knee-(hip+end)/2) > .03 else R.unit(pole)
        Rt, Rs = R.axis_frame(hip-knee, front), R.axis_frame(knee-end, front); Rk = R.slerp(Rt, Rs, .5)
        J['thigh_'+side], J['shin_'+side], J['knee_'+side], J['foot_'+side] = (hip, Rt), (knee, Rs), (knee, Rk), (end, Rf)
        hinge = P+Rp@np.array([sg*.088, .108, -.040]); J['tasset_'+side] = (hinge, R.slerp(Rp, Rt, float(np.interp(t, [C.HIP, C.HEAD+.6], [.90, 1.06]))))         # lying down, it settles onto his thigh
    # arms
    spaces = {CHEST: J['chest'], PELVIS: J['pelvis'], BODY: (np.zeros(3), np.eye(3)), LAP_R: J['thigh_r'], LAP_L: J['thigh_l']}
    for side, sg, keys in (('r', 1, RIGHT), ('l', -1, LEFT)):
        S = T+Rc@(R.SHOULDER*[sg, 1, 1]); w, Rw, c = _hand_target(keys, spaces, t); tr = float(np.interp(t, [0, 2.4, 3.4, 4.6, 5.4, 6.2, 7.2, 9, 11.5, 15], [.9, 1.1, 1.4, 1.3, .6, .7, .3, .25, .12, 0])); sd = 200 if sg > 0 else 260
        w = w+tr*np.array([.0011*wander(t, sd+k, 8.)+.0016*wander(t, sd+5+k, 2.) for k in range(3)])
        Rw = Rw@R.rx(1.2*tr*wander(t, sd+11, 8.))@R.ry(1.4*tr*wander(t, sd+12, 7.))@R.rz(1.2*tr*wander(t, sd+13, 3.))
        pole = Rc@np.array([sg*.75, -.35, -.85]) if sg > 0 else Rc@np.array([sg*.8, -.55, -.55])
        planted = float(np.interp(t, [C.HAND_R-.5, C.HAND_R], [0, 1])); pole = pole*(1-planted)+(Rc@np.array([sg*.95, -.25, -.30]))*planted
        elbow, wrist = R.two_bone(S, w, R.UPPER_ARM, R.FOREARM, pole); Ru = R.axis_frame(S-elbow, Rc@np.array([sg*.35, 1, 0])); fdir = R.unit(wrist-elbow)
        bend = np.degrees(np.arccos(np.clip(fdir@Rw[:, 1], -1, 1)))
        Rfa = R.hand_frame(fdir, Rw[:, 2] if abs(fdir@Rw[:, 2]) < .97 else Rw[:, 1])
        if bend > 48: Rw = R.slerp(Rfa, Rw, 48/bend)                     # a wrist in a gauntlet bends no further
        J['shoulder_'+side] = (S, R.slerp(Rc, Ru, .5)); J['upperarm_'+side] = (S, Ru); J['forearm_'+side] = (elbow, Rfa); J['elbow_'+side] = (elbow, R.axis_frame(R.unit(S-elbow)+R.unit(elbow-wrist), elbow-(S+wrist)/2))
        J['hand_'+side] = (wrist, Rw); J['cuff_'+side] = (wrist, R.slerp(Rfa, Rw, .55-.45*planted))
        # fingers close until they meet steel or wood
        free = _clearance(J['chest'], sg > 0 and t < 5.5 or sg < 0 and 5.3 < t < C.HAND_L); mir = np.diag([sg, 1., 1.])
        for q, (fx, fy_, ls, rad) in enumerate(R.FINGERS):
            n = wander(t, sd+30+q, 6.)*tr; wanted = (8+20*c+3*q+2.4*n, 20+30*c+4*q+3*n, 14+18*c+2*q); spread = sg*(1.5-q if q else .1)*-5*(1-.5*c); base_rot = R.rz(-spread)
            ang = R.curl_until_contact(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, rad, wanted, free)
            for i, j in enumerate(R.finger_chain(wrist, Rw, np.array([sg*fx, fy_, .001]), base_rot, ls, ang)): J[f'f{q}{i}_{side}'] = j
        tb = mir@R.THUMB_FRAME@mir; ang = R.curl_until_contact(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, R.THUMB_RADIUS, (6+14*c, 14+20*c), free)
        for i, j in enumerate(R.finger_chain(wrist, Rw, mir@R.THUMB_BASE, tb, R.THUMB_LENGTHS, ang)): J[f't{i}_{side}'] = j
    return J
