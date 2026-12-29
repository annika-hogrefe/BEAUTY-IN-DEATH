"""World layout shared by every stage. The knight's eye is at (0, 0, EYE_Z), +Y is the final view, +X is right, in metres."""
import numpy as np
from utils.helpers import CONFIG

_s = CONFIG['scene']
EYE_Z = _s['eye_altitude_m']
SUN_AZ, SUN_EL = np.radians(_s['sun_azimuth_degrees']), np.radians(_s['sun_elevation_degrees'])      # clockwise from +Y
SUN = np.array([np.sin(SUN_AZ)*np.cos(SUN_EL), np.cos(SUN_AZ)*np.cos(SUN_EL), np.sin(SUN_EL)])
SUN_COL = np.array(_s['sun_colour'])
PLATE_YAW = tuple(_s['panorama_yaw_degrees'])        # part of the horizon rendered in detail, + = right
PLATE_EL = tuple(_s['panorama_elevation_degrees'])
