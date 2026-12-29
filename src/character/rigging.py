"""Joint hierarchy of the right gauntlet: wrist, four fingers with three joints each, and a two-joint thumb."""
from dataclasses import dataclass
from mathutils import Matrix, Vector
from character import armour as G
from utils.helpers import new_empty, new_object


@dataclass
class KnightRig:
    """The controls that the animation modules move."""
    body: object
    torso: object
    arrows: list          # (control, rest rotation)
    hand: object
    fingers: list         # four lists of three joints, knuckle to tip
    thumb: list
    rotation: object      # body-to-world rotation matrix


def build_gauntlet(body, LE, STG):
    """Build the hand in leather `LE` and steel `STG`. Returns the wrist control, finger joints and thumb joints."""
    hand = new_empty('Hand', body); hand.rotation_mode = 'QUATERNION'; l, st = G.hand_base(); new_object('GlovePalm', l, LE, hand); new_object('GauntletPlates', st, STG, hand); joints = []
    for q, (fx, fy, ls, r) in enumerate(G.FING):
        par = hand; js = []
        for i, (le, pl) in enumerate(G.finger(ls, r)):
            e = new_empty(f'F{q}{i}', par); e.location = (fx, fy, .001) if i == 0 else (0, ls[i-1], 0); new_object(f'FL{q}{i}', le, LE, e); new_object(f'FP{q}{i}', pl, STG, e); js.append(e); par = e
        joints.append(js)
    th = new_empty('ThumbBase', hand); th.location = (-.044, .048, -.009); th.rotation_mode = 'QUATERNION'; ty = Vector((-.50, .84, -.18)).normalized(); tz = Vector((-.62, -.2, .75)); tz = (tz-ty*tz.dot(ty)).normalized(); th.rotation_quaternion = Matrix((ty.cross(tz), ty, tz)).transposed().to_quaternion()
    par = th; tj = []
    for i, (le, pl) in enumerate(G.finger((.036, .030, .006)[:2]+(.004,), .0112)[:2]): e = new_empty(f'T{i}', par); e.location = (0, 0 if i == 0 else .036, 0); new_object(f'TL{i}', le, LE, e); new_object(f'TP{i}', pl, STG, e); tj.append(e); par = e
    return hand, joints, tj
