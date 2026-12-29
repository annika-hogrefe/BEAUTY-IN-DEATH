"""Chest, arrows and hand: how the body moves, keyed on every frame."""
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from scipy.interpolate import PchipInterpolator
from animation.breathing import breath
from character import armour as G
from scene.snow_bed import ground
from utils.helpers import FPS, FRAME_COUNT, wander


def frame_from(y, z): y = y/np.linalg.norm(y); z = z-y*(z@y); z /= np.linalg.norm(z); return Matrix(np.stack([np.cross(y, z), y, z], 1).tolist()).to_quaternion()


def on_chest(s, x, yd, h=.030, back=.052): p, n = G.chest_at(s, x); y = np.array(yd, float); y -= n*(y@n); y /= np.linalg.norm(y); return p+n*h-y*back, frame_from(y, n)


def hand_poses(Rb):
    """Key poses of the right hand: (seconds, (wrist position, rotation), grip 0..1)."""
    def restp(x, y, h): w = Rb@np.array([x, y, 0]); return np.array([x, y, ground(w[:1], w[1:2])[0]+h])
    C1 = on_chest(.200, .066, (-1, .20, -.10)); C2 = on_chest(.190, .056, (-1, .14, -.02)); C3 = on_chest(.225, .098, (-1, .38, -.25)); C4 = on_chest(.255, .140, (-.9, .55, -.45), .034)
    KP = [(-1, C1, 0), (1.2, C2, .3), (2.6, C1, 0), (4.2, C2, .5), (5.4, C1, .1), (6.2, C3, .1), (6.9, C4, .35), (7.45, (np.array([.315, .375, -.50]), frame_from(np.array([-.35, .85, -.45]), np.array([.55, .35, .75]))), .8),
          (7.95, (restp(.395, .42, .055), frame_from(np.array([.10, .95, -.28]), np.array([.35, .22, .9]))), 1.), (8.25, (restp(.405, .43, .045), frame_from(np.array([.12, .95, -.30]), np.array([.40, .25, .88]))), .9), (23, (restp(.407, .432, .043), frame_from(np.array([.12, .95, -.31]), np.array([.42, .25, .87]))), 1.)]
    return KP


def animate_body(rig):
    """Bake breathing, the arrows' sway, and the hand from trembling on the chest to lying in the snow."""
    KP = hand_poses(rig.rotation); torso, hand = rig.torso, rig.hand
    tk = np.array([k[0] for k in KP]); lp = PchipInterpolator(tk, np.array([k[1][0] for k in KP])); gp = PchipInterpolator(tk, np.array([k[2] for k in KP]))
    for fr in range(-1, FRAME_COUNT+1):
        t = fr/FPS; b = float(breath(t))
        heave = Vector(G.NN)*.0085*b-Vector(G.DN)*.004*b; torso.location = heave; torso.rotation_euler = (.012*b, .002*wander(t, 21, 1.), 0); torso.keyframe_insert('location', frame=fr); torso.keyframe_insert('rotation_euler', frame=fr)
        for i, (a, q0) in enumerate(rig.arrows):
            k = .010; a.rotation_quaternion = Quaternion((1, 0, 0), k*b*(1+.3*i)+.0035*wander(t, 30+i, 5.)*(t < 9))@Quaternion((0, 0, 1), .003*wander(t, 40+i, 4.))@q0; a.keyframe_insert('rotation_quaternion', frame=fr)
        i = int(np.clip(np.searchsorted(tk, t, 'right')-1, 0, len(tk)-2)); u = (t-tk[i])/(tk[i+1]-tk[i]); u = u*u*(3-2*u); qa, qb = KP[i][1][1], KP[i+1][1][1]; hq = qa.slerp(qb, u)
        on = np.interp(t, [0, 6.3, 7.1], [1, 1, 0]); tr = np.interp(t, [0, 5, 6.5, 8, 9, 23], [.8, 1.1, 1.8, .7, .25, .0])
        jit = Vector([wander(t, 50+k, 9.)*.0009+wander(t, 60+k, 2.)*.0022 for k in range(3)])*tr; hand.location = Vector(lp(t))+heave*on+jit
        hand.rotation_quaternion = hq@Quaternion((1, 0, 0), .020*tr*wander(t, 71, 9.))@Quaternion((0, 1, 0), .026*tr*wander(t, 72, 8.))@Quaternion((0, 0, 1), .022*tr*wander(t, 73, 3.)); hand.keyframe_insert('location', frame=fr); hand.keyframe_insert('rotation_quaternion', frame=fr)
        c = float(gp(t))
        for k, js in enumerate(rig.fingers):
            w = wander(t, 80+k, 7.)*tr; g1 = 9+16*c+3*k+2.2*w; g2 = 24+22*c+4*k+3.*w; g3 = 16+14*c+2*k
            for e, an, sp in zip(js, (g1, g2, g3), ((1.5-k)*4.5*(1-.5*c), 0, 0)): e.rotation_euler = (-np.radians(an), 0, np.radians(sp)); e.keyframe_insert('rotation_euler', frame=fr)
        for e, an in zip(rig.thumb, (8+10*c, 20+14*c)): e.rotation_euler = (-np.radians(an+1.5*wander(t, 90, 6.)*tr), 0, 0); e.keyframe_insert('rotation_euler', frame=fr)
