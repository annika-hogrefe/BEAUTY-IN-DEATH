"""World layout shared by every stage. The knight's eye is at (0, 0, EYE_Z), +Y is the final view, +X is right, in metres."""
import numpy as np
from utils.helpers import CONFIG
from utils.noise import grid

_s = CONFIG['scene']
EYE_Z = _s['eye_altitude_m']
SUN_AZ, SUN_EL = np.radians(_s['sun_azimuth_degrees']), np.radians(_s['sun_elevation_degrees'])      # clockwise from +Y
SUN = np.array([np.sin(SUN_AZ)*np.cos(SUN_EL), np.cos(SUN_AZ)*np.cos(SUN_EL), np.sin(SUN_EL)])
SUN_COL = np.array(_s['sun_colour'])
PLATE_YAW = tuple(_s['panorama_yaw_degrees'])        # part of the horizon rendered in detail, + = right
PLATE_EL = tuple(_s['panorama_elevation_degrees'])

# --- the ground he stands and falls on -------------------------------------------------------------------------------
BODY_YAW = -38.0                                       # he faces this far left of the final view
_a = np.radians(-BODY_YAW)
BODY_TO_WORLD = np.array([[np.cos(_a), -np.sin(_a), 0], [np.sin(_a), np.cos(_a), 0], [0, 0, 1]])


def snow_height(x, y, detail=True):
    """Undisturbed snow surface in world coordinates (the eye's final position is close to the origin)."""
    x, y = np.asarray(x, float), np.asarray(y, float); R = np.hypot(x, y)
    g = lambda s_, z_, o, k=0: grid(np.atleast_2d(x/s_), np.atleast_2d(y/s_), z_, o, k).reshape(np.shape(x))
    z = -.8-.33*y-.10*x
    # the drift behind him that will catch his back; body coordinates
    bx, by = BODY_TO_WORLD[0, 0]*x+BODY_TO_WORLD[1, 0]*y, BODY_TO_WORLD[0, 1]*x+BODY_TO_WORLD[1, 1]*y
    s = np.clip((-.50-by)/.62, 0, 1); z = z+.45*s*s*(3-2*s)*np.exp(-((bx-.15)/1.5)**2)
    if detail:
        z = z+g(2.3, 1.7, 4)*.15*np.clip(R/2.5, 0, 1)+(g(1.0, 4.2, 4, 1)-.5)*.05*np.clip(R/2, .2, 1)+g(.30, 2.2, 5)*.030
        z = z+(grid(np.atleast_2d((x+.5*y)/.62), np.atleast_2d((y-.5*x)/.17), 6.1, 4, 1).reshape(np.shape(x))-.5)*.012+g(.075, 9.4, 4)*.0040       # crust and small ripples
        # wind-carved ridges give the middle distance a surface
        z = z+(grid(np.atleast_2d((x+.35*y)/5.), np.atleast_2d((y-.35*x)/1.7), 3.9, 4, 1).reshape(np.shape(x))-.5)*.30*np.clip((R-1.6)/6, 0, 1)
    return z


GROUND_0 = float(snow_height(np.zeros(1), np.zeros(1), False)[0])


def body_ground(x, y):
    """Smooth snow height below a point in body coordinates, relative to where he stands."""
    p = BODY_TO_WORLD@np.array([x, y, 0.]); return float(snow_height(np.array([p[0]]), np.array([p[1]]), False)[0])-GROUND_0


def to_world(p):
    """Body coordinates (origin on the snow between his feet) to world."""
    return np.asarray(p)@BODY_TO_WORLD.T+np.array([0, 0, GROUND_0])
