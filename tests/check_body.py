"""Physical checks on the whole performance: python tests/check_body.py

No plate of either arm may enter the breastplate, a shaft or a leg; shafts stay clear of legs and snow; bones keep their length; joints stay within human range; nothing jumps."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import get_context
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from animation import collapse as C
from animation.body import _SHAFTS, solve
from character import armour as G, rigging as R
from scene.layout import body_ground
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

PARTS = {s: arm_parts(s) for s in 'rl'}; worst = {}; fail = 0; jump = {}; neck = []


def frames(share):
    """Check every fourth pair of frames, offset by `share`, so four processes cover them all."""
    worst, neck = {}, []
    def note(kind, depth, t):
        if depth > worst.get(kind, (0,))[0]: worst[kind] = (depth, t)
    for fr in range(2*share, FRAME_COUNT, 8):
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
    return worst, neck


with get_context('fork').Pool(4) as pool:
    for w_, n_ in pool.map(frames, range(4)):
        neck += n_
        for k, v in w_.items(): worst[k] = max(worst.get(k, (0, 0)), v)
for fr in range(1, FRAME_COUNT):
    A, B = solve(round((fr-1)/FPS, 6)), solve(round(fr/FPS, 6))
    for n in ('eye', 'hand_r', 'hand_l', 'shin_r', 'shin_l', 'foot_r', 'foot_l', 'elbow_r', 'elbow_l'): v = np.linalg.norm(A[n][0]-B[n][0])*FPS; jump[n] = max(jump.get(n, (0, 0)), (v, fr/FPS))
print('deepest contact, millimetres (0 = never touches):')
for k, (d, t) in sorted(worst.items(), key=lambda q: -q[1][0]):
    bad = d > .004; fail += bad; print(f'  {k:28s}{d*1000:6.1f} at {t:5.2f} s {"  <-- CLIPS" if bad else ""}')
slide = 0
for fr in range(int(C.STEPS[0][1]*FPS), int((C.STEPS[-1][2]+.25)*FPS)):          # a planted foot must not slide
    t = fr/FPS
    for s in 'rl':
        if any(q[0] == s and q[1]-.2 < t < q[2]+.1 for q in C.STEPS): continue
        slide = max(slide, np.linalg.norm(solve(round(t, 6))['foot_'+s][0]-solve(round(t+1/FPS, 6))['foot_'+s][0]))
print('largest slide of a planted foot: %.1f mm per frame' % (slide*1000)); fail += slide > .003
def gap(a0, a1, b0, b1): u, v = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 1, 25)); return np.linalg.norm(a0+u[..., None]*(a1-a0)-b0-v[..., None]*(b1-b0), axis=-1).min()
least = {}; turn = []
for fr in range(0, FRAME_COUNT, 2):                                # shafts against legs and snow, one leg against the other
    t = fr/FPS; J = solve(round(t, 6)); P, Q = J['chest']; leg = {(b, l): (J[f'{b}_{l}'][0], J[f'{e}_{l}'][0]) for b, e in (('thigh', 'shin'), ('shin', 'foot')) for l in 'rl'}
    def low(n, v): least[n] = min(least.get(n, (9, 0)), (v, t))
    for i, (a, u, L) in enumerate(_SHAFTS):
        tip = P+Q@(a+u*L); low('shaft above the snow', tip[2]-body_ground(tip[0], tip[1]))
        for (b, l), q in leg.items(): low('shaft to '+b, gap(P+Q@(a+u*.05), tip, *q)-(.080 if b == 'thigh' else .055))
    for b in ('thigh', 'shin'):
        for c in ('thigh', 'shin'): (p0, p1), (q0, q1) = leg[b, 'r'], leg[c, 'l']; low(f'right {b} to left {c}', gap(p0+.35*(p1-p0) if b == 'thigh' else p0, p1, q0+.35*(q1-q0) if c == 'thigh' else q0, q1)-(.066 if b == 'thigh' else .050)-(.066 if c == 'thigh' else .050))
    turn.append((R.angle_between(J['eye'][1], solve(round(t+1/FPS, 6))['eye'][1])*FPS, t))
print('least clearance, millimetres:')
for n, (v, t) in least.items(): bad = v < -.012; fail += bad; print(f'  {n:28s}{v*1000:6.0f} at {t:5.2f} s {"  <-- TOUCHES" if bad else ""}')
print('fastest turn of the eyes %.0f deg/s at %.2f s' % max(turn))
print('largest neck bend', '%.0f deg at %.1f s' % max(neck)); print('top speeds (m/s):', {k: f'{v:.1f} at {t:.2f}s' for k, (v, t) in jump.items()})
# a body that falls: it has to speed up under its own weight, must not be thrown about, and he keeps seeing himself on the way down
T_ = np.arange(FRAME_COUNT*2)/FPS/2; Js = [solve(round(float(t), 6)) for t in T_]; eye = np.array([J['eye'][0] for J in Js]); jolt = np.linalg.norm(np.diff(eye[::2], 2, axis=0), axis=1)*FPS**2/9.81
def mass(J):          # centre of mass from the usual shares of body weight
    q = lambda n, *v: J[n][0]+J[n][1]@np.array(v); m = [(14, J['pelvis'][0]), (30, q('chest', 0, -.06, -.18)), (6, J['head'][0])]+[(9, (J['thigh_'+s][0]+J['shin_'+s][0])/2) for s in 'rl']+[(5, (J['shin_'+s][0]+J['foot_'+s][0])/2) for s in 'rl']+[(3, (J['shoulder_'+s][0]+J['elbow_'+s][0])/2) for s in 'rl']+[(2.5, (J['elbow_'+s][0]+J['hand_'+s][0])/2) for s in 'rl']
    return sum(w*p for w, p in m)/sum(w for w, _ in m)
h = np.array([mass(J)[2] for J in Js]); v = np.gradient(h, 1/FPS/2); drop = -np.convolve(np.gradient(v, 1/FPS/2), np.ones(5)/5, 'same')[4:-4].min()/9.81
def off(J): d = J['chest'][0]+J['chest'][1]@np.array([0, .1, -.15])-J['eye'][0]; return np.degrees(np.arccos(d@J['eye'][1][:, 1]/np.linalg.norm(d)))
away = max(off(J) for t, J in zip(T_, Js) if C.FAIL+.4 < t < C.HEAD)
print(f'centre of mass {h[0]:.2f} m standing, {h[-1]:.2f} m lying')
for name, value, lo, hi in (('fastest sinking of his weight, m/s', -v.min(), .8, 1.9), ('fall of his weight, g', drop, .20, .9), ('head speed, m/s', jump['eye'][0], .9, 1.8), ('head turn, deg/s', max(turn)[0], 60, 140), ('head jolt at contact, g', jolt.max(), .5, 1.8), ('hand speed, m/s', max(jump['hand_r'][0], jump['hand_l'][0]), 0, 2.), ('knee speed, m/s', max(jump['shin_r'][0], jump['shin_l'][0]), 0, 2.2), ('gaze away from his chest, deg', away, 0, 50)):
    bad = not lo <= value <= hi; fail += bad; print(f'  {name:36s}{value:7.2f}  allowed {lo} to {hi} {"  <-- OUT OF RANGE" if bad else ""}')
sys.exit(bool(fail))
