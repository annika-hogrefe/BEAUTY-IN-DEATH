"""The gaze: where the knight's eyes point at every moment. One continuous take, no cuts."""
import bpy
import numpy as np
from mathutils import Matrix
from scipy.interpolate import PchipInterpolator
from animation.breathing import breath
from utils.helpers import CONFIG, FPS, FRAME_COUNT, wander

VFOV = CONFIG['camera']['vertical_fov_degrees']
BODY_YAW = -38.0          # his body faces left of the final view, degrees
HOLD_CUT = 384            # from this frame the body is out of sight and the final hold is cut from one wide still
HOLD_FRAME = 432          # the moment that still is rendered at
HOLD_VFOV = 92.0

K = np.array([  # t, yaw, pitch, roll
    [-1, -37.5, -56.0, 1.5], [0, -37.5, -56.5, 1.5], [2.2, -38.5, -58.0, .6], [4.6, -37.6, -57.0, 1.2], [6.1, -37.0, -60.0, 2.6],
    [7.3, -32.0, -57.0, 0.0], [8.6, -25.5, -50.5, -6.5], [10.0, -17.0, -38.0, -13.], [11.1, -10.5, -27.5, -16.5], [11.9, -7.0, -24.5, -16.],
    [13.3, -2.5, -11.0, -11.5], [14.7, 0.2, 0.6, -6.0], [16.0, .8, 4.6, -2.8], [17.5, .3, 5.0, -1.5], [21, 0., 4.2, -1.3], [23, 0., 4.1, -1.3]])
_p = [PchipInterpolator(K[:, 0], K[:, i]) for i in (1, 2, 3)]
def _smooth(f, t, w=.32):
    o = np.linspace(-1, 1, 13); g = np.exp(-2.5*o*o); return sum(a*f(np.clip(np.asarray(t)+w*q, -1, 23)) for a, q in zip(g, o))/g.sum()
def life(t): return np.interp(t, [0, 6, 8, 11, 14, 17, 19.5, 21], [.8, 1, 1.45, 1.35, .8, .34, .12, .05])
def camera(t):
    """yaw, pitch, roll in degrees (+yaw = right) and head offset in metres"""
    b = breath(t); L = life(t)
    yaw = _smooth(_p[0], t)+L*(.85*wander(t, 1, .55)+.22*wander(t, 2, 2.1))
    pit = _smooth(_p[1], t)+L*(.70*wander(t, 3, .6)+.24*wander(t, 4, 2.3))+.85*b
    rol = _smooth(_p[2], t)+L*(.80*wander(t, 5, .5)+.15*wander(t, 6, 1.8))
    off = np.array([L*.004*wander(t, 7, .6), .003*b, .0065*b+L*.003*wander(t, 8, .7)])
    return yaw, pit, rol, off
def cam_matrix(t):
    """3x3 camera-to-world (camera looks along -Z, up +Y)"""
    y, p, r, o = camera(t); y, p, r = np.radians([-y, p+90, r])
    Rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); Rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return Rz(y)@Rx(p)@Rz(r), o


focus_log = PchipInterpolator([-1, 0, 6, 8.3, 10, 11.5, 13, 23], np.log([.5, .5, .5, .75, 1.6, 6, 40, 200]))      # focus pull, log metres


def animate_camera(scene):
    """Create the eyes and key them on every frame. Returns the camera object."""
    cd = bpy.data.cameras.new('Eyes'); cam = bpy.data.objects.new('Eyes', cd); scene.collection.objects.link(cam); scene.camera = cam
    cam.rotation_mode = 'QUATERNION'; cd.clip_start = .01; cd.clip_end = 1000; cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 36
    cd.lens = 18/np.tan(np.radians(VFOV/2)); cd.dof.use_dof = True; cd.dof.aperture_fstop = 9.
    prev = None
    for fr in range(-1, FRAME_COUNT+1):
        t = fr/FPS; R_, o = cam_matrix(t); q = Matrix(R_.tolist()).to_quaternion(); q = q if prev is None or q.dot(prev) > 0 else -q; prev = q
        cam.location = o; cam.rotation_quaternion = q; cam.keyframe_insert('location', frame=fr); cam.keyframe_insert('rotation_quaternion', frame=fr)
        cd.dof.focus_distance = float(np.exp(focus_log(t))); cd.dof.keyframe_insert('focus_distance', frame=fr)
    return cam
