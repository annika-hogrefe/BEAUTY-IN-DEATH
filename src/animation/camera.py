"""The knight's eyes. The camera has no animation of its own: it is wherever his body has carried his head."""
import bpy
import numpy as np
from mathutils import Matrix
from scipy.interpolate import PchipInterpolator
from animation.body import solve
from scene.layout import BODY_TO_WORLD, to_world
from utils.helpers import CONFIG, FPS, FRAME_COUNT

VFOV = CONFIG['camera']['vertical_fov_degrees']
HOLD_CUT = 436            # from this frame the near view may come from one high-quality still (off by default)
HOLD_FRAME = 452
HOLD_VFOV = 74.0
_LOOK = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])         # camera axes (right, up, backward) inside the head


def cam_matrix(t):
    """Camera-to-world rotation and world position (looks along -Z, up +Y)."""
    p, r = solve(round(float(t), 6))['eye']; return BODY_TO_WORLD@r@_LOOK, to_world(p)


_focus = PchipInterpolator([-1, 2.4, 2.9, 3.5, 4.1, 4.5, 5.0, 5.9, 6.6, 7.0, 7.8, 9.2, 11, 26], np.log([.50, .50, 1.6, 7., 5., 1.2, .60, .60, .8, 1.5, 6, 40, 200, 200]))
def focus_log(t): return _focus(np.clip(t, -1, 26))      # log of the distance his eyes focus at


def shutter(t):
    """Exposure as a fraction of a frame: long while he staggers and drops to his knees, ordinary from the moment he tips over."""
    m = CONFIG['camera_realism']['motion_blur']; return m['enabled']*float(np.interp(t, [5.60, 6.20], [m['shutter_while_falling'], m['shutter']]))


def animate_camera(scene):
    """Create the eyes and key them on every frame."""
    cd = bpy.data.cameras.new('Eyes'); cam = bpy.data.objects.new('Eyes', cd); scene.collection.objects.link(cam); scene.camera = cam
    cam.rotation_mode = 'QUATERNION'; cd.clip_start = .01; cd.clip_end = 1000; cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 36
    cd.lens = 18/np.tan(np.radians(VFOV/2)); cd.dof.use_dof = True; cd.dof.aperture_fstop = 9.; prev = None
    for fr in range(-1, FRAME_COUNT+1):
        t = fr/FPS; R_, o = cam_matrix(t); q = Matrix(R_.tolist()).to_quaternion(); q = q if prev is None or q.dot(prev) > 0 else -q; prev = q
        cam.location = o; cam.rotation_quaternion = q; cam.keyframe_insert('location', frame=fr); cam.keyframe_insert('rotation_quaternion', frame=fr)
        cd.dof.focus_distance = float(np.exp(focus_log(t))); cd.dof.keyframe_insert('focus_distance', frame=fr)
    return cam
