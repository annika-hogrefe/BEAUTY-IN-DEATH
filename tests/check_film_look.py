"""Checks the Film Look compositor: each effect can be switched on its own, changes the picture, and does nothing when off.

    python tests/check_film_look.py
"""
import copy
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from rendering.film_look import DEFAULTS, Grader
from utils.helpers import CONFIG

W, H = 640, 360
x = np.geomspace(.004, 4, W, dtype=np.float32); card = np.stack([x*1.1, x, x*.8], -1)[None].repeat(H, 0); card[150:210, 300:340] = 8.; card[::40] *= .3
OFF = {k: {'enabled': False} for k in DEFAULTS}
failed = []
with tempfile.TemporaryDirectory() as d:
    shot = lambda cfg, frame=1: Grader((W, H), cfg, os.path.join(d, 'card'))(card, frame).astype(float)
    base = shot(OFF); again = shot(OFF, 9)
    if np.abs(base-again).max() > 0: failed.append('picture changes over time with everything off')
    for name in DEFAULTS:
        cfg = copy.deepcopy(OFF); cfg[name] = {**CONFIG['film_look'][name], 'enabled': True}; a = shot(cfg); change = np.abs(a-base).mean()
        print(f'{name:22s} mean change {change:6.2f} / 255'); failed += [name+' has no effect'] if change < .02 else []
        if name == 'grain' and np.abs(a-shot(cfg, 2)).mean() < .02: failed.append('grain does not move')
    full = shot(CONFIG['film_look']); print(f'all on: darkest {full.min():.0f}, brightest {full.max():.0f}')
    if full.mean(2)[:, 60:].min() < 2: failed.append('blacks are crushed')
print('FAILED: '+'; '.join(failed) if failed else 'ok'); sys.exit(bool(failed))
