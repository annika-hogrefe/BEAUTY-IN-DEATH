"""Assembles everything of the knight that he can see of himself."""
import numpy as np
from mathutils import Quaternion, Vector
from animation.camera import BODY_YAW
from character import armour as G
from character.arrows import WOUNDS, arrow
from character.rigging import KnightRig, build_gauntlet
from scene.materials import arrow_wood, cloth, feather, leather, sinew, steel
from utils.geometry import tube
from utils.helpers import new_empty, new_object


def build_knight():
    """Create armour, clothing, arrows and gauntlet. Returns the rig."""
    body = new_empty('Body'); by = np.radians(-BODY_YAW); body.rotation_euler[2] = by; torso = new_empty('Torso', body)
    ST, STL, CL, LE = steel('PlateSteel', True, 1.06), steel('PlateSteelLimbs', False, 1.0), cloth('DarkWool', (.016, .018, .024)), leather(); STG = steel('GauntletSteel', False, 1.12); ML = steel('MailSteel', False, .95, .7)
    v, f, bl, wd = G.breastplate(); new_object('Breastplate', (v, f), ST, torso, attrs=dict(blood=bl, wound=wd))
    new_object('Rivets', G.plackart_rivets(), STL, torso); s = np.linspace(-1, 1, 120)*np.radians(104); x, n = G.chest(np.full(120, .002), s); lift = .035*np.abs(np.sin(s))**2*.96; new_object('NeckRoll', tube(G.body(.002-lift, x, n+.001), .0046, 12), STL, torso)
    new_object('Gambeson', G.torso_soft(), CL, torso); new_object('MailCollar', G.collar(), ML, torso)
    sh = G.shoulders(); new_object('Pauldrons', sh['steel'], STL, torso); new_object('Sleeves', sh['cloth'], CL, torso)
    lb = G.lower_body(); new_object('LegHarness', lb['steel'], STL, body); new_object('Hose', lb['cloth'], CL, body); new_object('TassetEdge', lb['edge'], STL, body); new_object('Straps', lb['straps'], LE, body)
    def skirt(u, v):
        a = (u-.5)*np.radians(190); w = .045+.12*v; return G.body(np.array(.50+.105*v), np.array((.185+.02*v)*np.sin(a)), np.array((.098+.012*v)*np.abs(np.cos(a))**.8-.085-.06*v+.007*np.sin(a*11)*v))
    new_object('MailSkirt', G.mail(skirt, 84, 17, .0050, .0008), ML, body)
    WO, FE = arrow_wood(), [feather('GooseGrey', (.42, .40, .38), (.13, .12, .12)), feather('GooseWhite', (.62, .60, .56), (.30, .28, .26)), feather('GooseRusset', (.34, .10, .065), (.12, .035, .028))]
    TW = sinew(); arrows = []
    for i, ((ws, wx), dr, vis) in enumerate(WOUNDS):
        p, nn = G.chest_at(ws, wx); d = Vector(dr).normalized(); a = new_empty(f'Arrow{i+1}', torso); a.location = Vector(p)-Vector(nn)*.002; a.rotation_mode = 'QUATERNION'; a.rotation_quaternion = d.to_track_quat('Z', 'Y')@Quaternion((0, 0, 1), i*1.3+.4); arrows.append((a, a.rotation_quaternion.copy()))
        g = arrow(vis); new_object(f'Shaft{i+1}', g['shaft'], WO, a); new_object(f'Fletching{i+1}', g['vane'], FE[i], a); new_object(f'Whipping{i+1}', g['wrap'], TW, a)
    hand, joints, tj = build_gauntlet(body, LE, STG)
    Rb = np.array([[np.cos(by), -np.sin(by), 0], [np.sin(by), np.cos(by), 0], [0, 0, 1]])
    return KnightRig(body, torso, arrows, hand, joints, tj, Rb)
