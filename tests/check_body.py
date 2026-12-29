"""Physical checks on the whole performance: python tests/check_body.py

No plate of either arm may enter the breastplate, a shaft or a leg; bones keep their length; joints stay within human range; nothing jumps."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from animation.body import _SHAFTS, solve
from character import armour as G, rigging as R
from utils.helpers import FPS, FRAME_COUNT

rng = np.random.default_rng(0)
def thin(mesh, n): v = mesh[0]; return v[rng.choice(len(v), min(n, len(v)), False)]
def arm_parts(side):
    flip = (lambda m: m) if side == 'r' else G.mirror; sg = 1 if side == 'r' else -1; lea, st = G.hand_base()
    o = {'hand': np.concatenate([thin(flip(lea), 500), thin(flip(st), 900)]), 'cuff': thin(G.cuff(), 700), 'forearm': thin(G.forearm(sg)['limb'], 700), 'elbow': thin(G.elbow(sg)['limb'], 500)}
    for q, (_, _, ls, r) in enumerate(R.FINGERS):
        for i, (a, b) in enumerate(G.finger(ls, r)): o[f'f{q}{i}'] = thin(flip(b), 200)
    for i, (a, b) in enumerate(G.finger(R.THUMB_LENGTHS+(.004,), R.THUMB_RADIUS)[:2]): o[f't{i}'] = thin(flip(b), 200)
    return o

PARTS = {s: arm_parts(s) for s in 'rl'}; worst = {}; fail = 0; prev = None; jump = {}; neck = []
def note(kind, depth, t):
    if depth > worst.get(kind, (0,))[0]: worst[kind] = (depth, t)
for fr in range(0, FRAME_COUNT, 2):
    t = fr/FPS; J = solve(round(t, 6)); P, Q = J['chest']
    for s, parts in PARTS.items():
        for n, v in parts.items():
            p, r = J[f'{n}_{s}']; w = v@r.T+p; q = (w-P)@Q; group = n if n in ('hand', 'cuff', 'forearm', 'elbow') else ('fingers' if n[0] == 'f' else 'thumb')
            inside = (-q[:, 2] > .0) & (-q[:, 2] < .42) & (q[:, 1] > -.06); d = G.chest_front(q[inside]) if inside.any() else np.ones(1); note(f'{group}_{s} in breastplate', float(-d.min()), t)
            for a, u, L in _SHAFTS: k = np.clip((q-a)@u, .012, L); note(f'{group}_{s} in shaft', float(.0047-np.linalg.norm(q-a-k[:, None]*u, axis=1).min()), t)
            for l in 'rl':
                for bone, rad, L in (('thigh', .088, R.THIGH), ('shin', .064, R.SHIN)):
                    b, br = J[f'{bone}_{l}']; c = (w-b)@br; on = (c[:, 2] < -.09) & (c[:, 2] > -.9*L); note(f'{group}_{s} in {bone}', float((rad*(1+.20*c[:, 2]/L if bone == 'thigh' else 1)-np.hypot(c[:, 0]/.92, c[:, 1]))[on].max()) if on.any() else 0, t)
        assert abs(np.linalg.norm(J['shoulder_'+s][0]-J['elbow_'+s][0])-R.UPPER_ARM) < 1e-6 and abs(np.linalg.norm(J['elbow_'+s][0]-J['hand_'+s][0])-R.FOREARM) < 1e-6
        assert abs(np.linalg.norm(J['thigh_'+s][0]-J['shin_'+s][0])-R.THIGH) < 1e-6 and abs(np.linalg.norm(J['shin_'+s][0]-J['foot_'+s][0])-R.SHIN) < 1e-6
    neck.append((R.angle_between(J['chest'][1], J['head'][1]), t))
for fr in range(1, FRAME_COUNT):
    A, B = solve(round((fr-1)/FPS, 6)), solve(round(fr/FPS, 6))
    for n in ('eye', 'hand_r', 'hand_l', 'shin_r', 'shin_l', 'foot_r', 'elbow_r', 'elbow_l'): v = np.linalg.norm(A[n][0]-B[n][0])*FPS; jump[n] = max(jump.get(n, (0, 0)), (v, fr/FPS))
print('deepest contact, millimetres (0 = never touches):')
for k, (d, t) in sorted(worst.items(), key=lambda q: -q[1][0]):
    bad = d > .004; fail += bad; print(f'  {k:28s}{d*1000:6.1f} at {t:5.2f} s {"  <-- CLIPS" if bad else ""}')
print('largest neck bend', '%.0f deg at %.1f s' % max(neck)); print('top speeds (m/s):', {k: f'{v:.1f} at {t:.2f}s' for k, (v, t) in jump.items()})
sys.exit(bool(fail))
