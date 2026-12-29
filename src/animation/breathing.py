"""The knight's breaths. Picture (chest, head, vapour) and sound all read this one table."""
import numpy as np

# breaths: (start of inhale, inhale s, exhale s, depth). They shorten, falter, then grow faint and far apart.
BREATHS = [(-.5, .8, 1.2, 1.), (1.6, .75, 1.15, 1.05), (3.55, .7, 1.2, 1.1), (5.5, .55, .75, .9), (6.85, .5, .95, 1.25), (8.45, .7, 1.2, 1.),
           (10.55, .75, 1.35, .85), (12.9, .85, 1.5, .62), (15.45, .95, 1.7, .40), (18.1, 1., 2.4, .24)]
def breath(t):
    """lung volume, 0 empty .. ~1 full"""
    t = np.asarray(t, float); v = np.zeros_like(t)
    for s, i, e, d in BREATHS:
        a = np.clip((t-s)/i, 0, 1); b = np.clip((t-s-i)/e, 0, 1)
        v += d*(a*a*(3-2*a))*(1-(1-(1-b)**2.2))
    return v
def exhale(t):
    t = np.asarray(t, float); v = np.zeros_like(t)
    for s, i, e, d in BREATHS:
        b = (t-s-i)/e; v += d*np.where((b > 0) & (b < 1), np.sin(np.pi*np.clip(b, 0, 1)**.6), 0)
    return v
