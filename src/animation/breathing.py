"""The knight's breath. Chest, head, vapour and sound all read the same table (BREATHS in collapse.py)."""
import numpy as np
from animation.collapse import BREATHS


def breath(t):
    """Lung volume, 0 empty to about 1 full."""
    t = np.asarray(t, float); v = np.zeros_like(t)
    for s, i, e, d in BREATHS:
        a = np.clip((t-s)/i, 0, 1); b = np.clip((t-s-i)/e, 0, 1)
        v += d*(a*a*(3-2*a))*(1-(1-(1-b)**2.2))
    return v
