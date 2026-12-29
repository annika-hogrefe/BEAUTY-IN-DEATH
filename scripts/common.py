"""Shared constants. World: eye at (0,0,EYE_Z), +Y is the final view direction, X right, metres."""
import os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT = os.path.join(ROOT, 'build')
EYE_Z = 450.0
SUN_AZ, SUN_EL = np.radians(92), np.radians(10)      # clockwise from +Y
SUN = np.array([np.sin(SUN_AZ)*np.cos(SUN_EL), np.cos(SUN_AZ)*np.cos(SUN_EL), np.sin(SUN_EL)])
SUN_COL = np.array([1.0, .50, .27])
PLATE_YAW = (-62.0, 42.0)      # degrees, + = right
PLATE_EL = (-40.0, 55.0)
