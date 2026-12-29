"""The knight's skeleton: a 1.80 m adult. Segment lengths, joint frames, and two-bone IK for arms and legs.

Pure numpy, so the camera, the finishing stage and Blender all read exactly the same body.
Body coordinates: +X his right, +Y the way he faces when standing, +Z up, metres; origin on the snow between his feet."""
import numpy as np

THIGH, SHIN, ANKLE_HEIGHT = .430, .405, .085
UPPER_ARM, FOREARM = .300, .262
HIP = np.array([.092, 0, -.020])                       # from pelvis centre, mirrored for the left
WAIST = np.array([0, -.010, .130])                     # pelvis centre -> spine pivot
NOTCH = np.array([0, .030, .352])                      # spine pivot -> hollow of the throat, origin of all chest armour
SHOULDER = np.array([.182, -.050, -.030])              # from the throat
NECK = np.array([0, -.062, .035])                      # throat -> base of the neck
NECK_LENGTH = .118
EYE = np.array([0, .088, .082])                        # top of the neck -> point between the eyes


def rx(a): a = np.radians(a); c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): a = np.radians(a); c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): a = np.radians(a); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def unit(v): v = np.asarray(v, float); return v/np.linalg.norm(v)


def lean(forward=0., right=0., turn=0.):
    """Orientation from plain body language, in degrees; `turn` is towards his right."""
    return rz(-turn)@ry(right)@rx(-forward)


def axis_frame(z, y_hint):
    """Rotation whose Z runs along `z` and whose Y points as near to `y_hint` as possible."""
    z = unit(z); y = np.asarray(y_hint, float); y = unit(y-z*(z@y)); return np.stack([np.cross(y, z), y, z], 1)


def hand_frame(fingers, back):
    """Rotation of a hand: Y along the fingers, Z out of the back of the hand."""
    y = unit(fingers); z = np.asarray(back, float); z = unit(z-y*(z@y)); return np.stack([np.cross(y, z), y, z], 1)


def slerp(A, B, f):
    """Rotation a fraction `f` of the way from A to B."""
    R = A.T@B; c = np.clip((np.trace(R)-1)/2, -1, 1); a = np.arccos(c)
    if a < 1e-7: return A.copy()
    if np.pi-a < 1e-4: k = unit(np.sqrt(np.maximum(np.diag(R)+1, 0))+1e-9)
    else: k = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])/(2*np.sin(a))
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return A@(np.eye(3)+np.sin(a*f)*K+(1-np.cos(a*f))*K@K)


def angle_between(A, B):
    return np.degrees(np.arccos(np.clip((np.trace(A.T@B)-1)/2, -1, 1)))


def two_bone(root, target, l1, l2, pole):
    """Middle and end joint of a limb reaching for `target`, bending towards `pole`. Bones never stretch."""
    d = np.asarray(target, float)-root; L = np.linalg.norm(d); u = d/L; L = np.clip(L, abs(l1-l2)+.02, (l1+l2)*.9985)
    a = (l1*l1-l2*l2+L*L)/(2*L); h = np.sqrt(max(l1*l1-a*a, 0)); p = np.asarray(pole, float); p = unit(p-u*(u@p))
    return root+u*a+p*h, root+u*L


# --- fingers of one gauntlet: base in hand space, bone lengths, radius
FINGERS = [(-.0315, .090, (.044, .027, .021), .0100), (-.0105, .096, (.048, .031, .022), .0104), (.0110, .092, (.044, .029, .021), .0100), (.0310, .083, (.035, .022, .019), .0090)]
THUMB_BASE = np.array([-.044, .048, -.009])
_ty = unit([-.50, .84, -.18]); _tz = np.array([-.62, -.2, .75]); _tz = unit(_tz-_ty*(_tz@_ty))
THUMB_FRAME = np.stack([np.cross(_ty, _tz), _ty, _tz], 1)
THUMB_LENGTHS, THUMB_RADIUS = (.036, .030), .0112


def finger_chain(P, R, base, base_rot, lengths, angles):
    """World (position, rotation) of each joint for given curl angles in degrees."""
    p, r, out = P+R@base, R@base_rot, []
    for L, a in zip(lengths, angles): r = r@rx(-a); out.append((p, r)); p = p+r@np.array([0, L, 0])
    return out


def curl_until_contact(P, R, base, base_rot, lengths, radius, wanted, clearance, margin=.003):
    """Close a finger joint by joint towards `wanted` degrees, stopping each joint where the finger would touch something.
    `clearance(points)` returns the free distance at each point."""
    angles = []
    for i in range(len(lengths)):
        for a in np.arange(wanted[i], -25, -2.):
            chain = finger_chain(P, R, base, base_rot, lengths[:i+1], angles+[a]); p, r = chain[-1]
            pts = np.array([p+r@np.array([0, lengths[i]*f, 0]) for f in (.35, .7, 1., 1.15)])
            if (clearance(pts) > radius+.0035+margin).all(): break
        angles.append(float(a))
    return angles
