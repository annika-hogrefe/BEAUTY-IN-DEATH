"""Dresses the skeleton: everything of the knight that he can see of himself, each part bound to one joint."""
from dataclasses import dataclass, field
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from animation import collapse as C, cords
from animation.body import solve
from animation.breathing import breath
from character import armour as G
from character import rigging as R
from character.arrows import BROKEN, WOUNDS, arrow, broken_shaft
from scene.layout import BODY_TO_WORLD, GROUND_0
from scene.materials import arrow_wood, cloth, feather, leather, mail_steel, sinew, steel
from utils.geometry import tube
from utils.helpers import FPS, FRAME_COUNT, new_empty, new_object, wander


@dataclass
class Knight:
    root: object
    joints: dict = field(default_factory=dict)      # joint name -> Blender control
    arrows: list = field(default_factory=list)      # (control, rest rotation)


def build_knight():
    root = new_empty('Knight'); root.matrix_world = Matrix.LocRotScale(Vector((0, 0, GROUND_0)), Matrix(BODY_TO_WORLD.tolist()), None); K = Knight(root)
    M = dict(steel=steel('PlateSteel', True, 1.06), limb=steel('PlateSteelLimbs', False, 1.0), gauntlet=steel('GauntletSteel', False, 1.12), cloth=cloth('DarkWool', (.016, .018, .024)), leather=leather(), scale=leather('ScaleLeather', (.022, .013, .015), (.085, .052, .055)))
    M['mail'] = mail_steel()

    def joint(name):
        if name not in K.joints:
            e = new_empty(name, root); e.rotation_mode = 'QUATERNION'; K.joints[name] = e
        return K.joints[name]

    def dress(name, parts):
        for m, g in parts.items(): new_object(f'{name}_{m}', g, M[m], joint(name))

    # chest
    plate, bl, wd = G.breastplate(); new_object('Breastplate', plate, M['steel'], joint('chest'), attrs=dict(blood=bl, wound=wd))
    s = np.linspace(-1, 1, 120)*np.radians(104); x, n = G.chest(np.full(120, .002), s); lift = .035*np.abs(np.sin(s))**2*.96; roll = tube(G.body(.002-lift, x, n+.001), .0046, 12)
    dress('chest', dict(limb=G.join([G.plackart_rivets(), G.gild(roll), G.gorget()]), cloth=G.torso_soft(), mail=G.collar()))
    # his unseen head: it only shades the breastplate and shows as a dark shape in the steel
    shade = new_object('HeadShade', G.gridmesh(np.array([[[.088*np.sin(q)*np.cos(b), .012+.105*np.sin(q)*np.sin(b), .085+.125*np.cos(q)] for b in np.linspace(0, 2*np.pi, 32, endpoint=False)] for q in np.linspace(.02, 3.12, 20)]), True), M['cloth'], joint('head')); shade.visible_camera = False
    # waist
    for i in range(4): dress(f'fauld{i}', dict(limb=G.fauld(i)))
    dress('pelvis', dict(mail=G.mail_skirt(), cloth=G.pelvis_cloth(), limb=G.clasp(), scale=G.join([G.hip_scales(1), G.hip_scales(-1)])))
    # limbs
    for side, sg in (('r', 1), ('l', -1)):
        flip = (lambda m: m) if sg > 0 else G.mirror
        dress('tasset_'+side, dict(limb=G.tasset(sg))); dress('thigh_'+side, G.thigh(sg)); dress('knee_'+side, G.knee(sg)); dress('shin_'+side, G.shin(sg)); dress('foot_'+side, G.foot(sg))
        dress('shoulder_'+side, dict(limb=G.shoulder(sg))); dress('upperarm_'+side, G.upper_arm(sg)); dress('elbow_'+side, G.elbow(sg)); dress('forearm_'+side, G.forearm(sg)); dress('cuff_'+side, dict(gauntlet=G.cuff()))
        lea, st = G.hand_base(); dress('hand_'+side, dict(leather=flip(lea), gauntlet=flip(st)))
        for q, (_, _, ls, r) in enumerate(R.FINGERS):
            for i, (lea, st) in enumerate(G.finger(ls, r)): dress(f'f{q}{i}_{side}', dict(leather=flip(lea), gauntlet=flip(st)))
        for i, (lea, st) in enumerate(G.finger(R.THUMB_LENGTHS+(.004,), R.THUMB_RADIUS)[:2]): dress(f't{i}_{side}', dict(leather=flip(lea), gauntlet=flip(st)))
    # arrows
    WO, FE, TW = arrow_wood(), [feather('GooseGrey', (.42, .40, .38), (.13, .12, .12)), feather('GooseWhite', (.62, .60, .56), (.30, .28, .26)), feather('GooseRusset', (.34, .10, .065), (.12, .035, .028))], sinew()
    for i, ((ws, wx), dr, vis) in enumerate(WOUNDS):
        p, nn = G.chest_at(ws, wx); d = Vector(dr).normalized(); a = new_empty(f'Arrow{i+1}', joint('chest')); a.location = Vector(p)-Vector(nn)*.002; a.rotation_mode = 'QUATERNION'; q = d.to_track_quat('Z', 'Y')@Quaternion((0, 0, 1), i*1.3+.4); a.rotation_quaternion = q; K.arrows.append((a, q.copy()))
        if i == BROKEN: g = broken_shaft(vis); new_object(f'Shaft{i+1}', g['shaft'], WO, a); new_object(f'Splinters{i+1}', g['raw'], arrow_wood('TornAsh', (.50, .36, .20), (.66, .51, .32)), a); continue
        g = arrow(vis); new_object(f'Shaft{i+1}', g['shaft'], WO, a); new_object(f'Fletching{i+1}', g['vane'], FE[i], a); new_object(f'Whipping{i+1}', g['wrap'], TW, a)
    return K


def hang_cords(K):
    """Crimson cords and strips. Returns a function that shapes them for a given time."""
    sim = cords.simulate(); red = cloth('Crimson', (.205, .010, .012), lo=1.6, sc_=1400); brass = steel('BrassTips', False, 1.4); first = cords.shapes(sim, -1); made = {k: new_object(f'Crimson_{k}', G.gild(g) if k == 'tips' else g, brass if k == 'tips' else red, K.root) for k, g in first.items()}

    def update(t):
        for k, g in cords.shapes(sim, round(t*FPS)).items(): me = made[k].data; me.vertices.foreach_set('co', g[0].astype(np.float32).ravel()); me.update()
    return update


def animate_knight(K):
    """Bake the solved skeleton onto the controls, one key per frame."""
    last = {}
    for fr in range(-1, FRAME_COUNT+1):
        t = fr/FPS; J = solve(round(t, 6))
        for name, e in K.joints.items():
            p, r = J[name]; q = Matrix(r.tolist()).to_quaternion(); q = -q if name in last and q.dot(last[name]) < 0 else q; last[name] = q
            e.location = p; e.rotation_quaternion = q; e.keyframe_insert('location', frame=fr); e.keyframe_insert('rotation_quaternion', frame=fr)
        for i, (a, q0) in enumerate(K.arrows):       # shafts sway with each breath and quiver after every blow
            knock = sum(C.ring(t, t0, .020*g, 7.5+i, 5) for t0, _, _, g in C.IMPACTS); a.rotation_quaternion = Quaternion((1, 0, 0), .010*float(breath(t))*(1+.3*i)+.0035*wander(t, 30+i, 5.)*np.clip(C.frailty(t), 0, 1)+knock)@Quaternion((0, 0, 1), .003*wander(t, 40+i, 4.))@q0
            a.keyframe_insert('rotation_quaternion', frame=fr)
