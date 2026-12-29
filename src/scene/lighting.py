"""Light: a low winter sun on the far mountains, cold open shade on the knight."""
import bpy, cv2
import numpy as np
from mathutils import Vector
from scene.layout import EYE_Z, PLATE_EL, PLATE_YAW, SUN
from animation.collapse import LIGHT_ARRIVES
from utils.helpers import FPS, cache_path, read_rgb, write_exr


def light_landscape(scene, quality):
    """Cloud-lit sky and low sun for the far landscape. Returns the sun object."""
    w = bpy.data.worlds.new('Sky'); scene.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value[2] = -np.pi/2
    et = nt.nodes.new('ShaderNodeTexEnvironment'); et.image = bpy.data.images.load(cache_path('sky.exr', quality)); et.image.colorspace_settings.name = 'Linear Rec.709'
    cool = nt.nodes.new('ShaderNodeMixRGB'); cool.blend_type = 'MULTIPLY'; cool.inputs[2].default_value = (.84, .97, 1.13, 1); lp_ = nt.nodes.new('ShaderNodeLightPath'); iv = nt.nodes.new('ShaderNodeMath'); iv.operation = 'SUBTRACT'; iv.inputs[0].default_value = 1
    bg = nt.nodes.new('ShaderNodeBackground'); wo = nt.nodes.new('ShaderNodeOutputWorld')
    for a, b in ((tc.outputs['Generated'], mp.inputs[0]), (mp.outputs[0], et.inputs[0]), (et.outputs[0], cool.inputs[1]), (cool.outputs[0], bg.inputs[0]), (lp_.outputs['Is Camera Ray'], iv.inputs[1]), (iv.outputs[0], cool.inputs[0]), (bg.outputs[0], wo.inputs[0])): nt.links.new(a, b)
    sl = bpy.data.lights.new('Sun', 'SUN'); sl.energy = 5.2; sl.color = (1, .54, .31); sl.angle = .02; so = bpy.data.objects.new('Sun', sl); scene.collection.objects.link(so)
    so.rotation_euler = Vector(SUN).to_track_quat('Z', 'Y').to_euler()

    # Cloud shadows. He lies in cold shade; beyond him a strip of last sun crosses the slope and catches the pines.
    up = np.array([0, 0, 1.]); u_ = np.cross(up, SUN); u_ /= np.linalg.norm(u_); v_ = np.cross(SUN, u_); a_ = np.linspace(0, 2*np.pi, 96, endpoint=False)
    for k, (y0, y1, half_height) in enumerate(((-700, 52, 260), (150, 760, 200))):
        yc, r = (y0+y1)/2, (y1-y0)/2; c_ = np.array([0, yc, EYE_Z-.33*max(yc, 0)])+SUN*2600; bm = bpy.data.meshes.new('CloudShadow')
        ragged = 1+.05*np.sin(7*a_+k)+.035*np.sin(13*a_+2*k)
        bm.from_pydata([tuple(c_+u_*np.sign(np.cos(q))*abs(np.cos(q))**.6*r*w_*np.sign(u_[1])+v_*np.sin(q)*half_height) for q, w_ in zip(a_, ragged)], [], [list(range(96))])
        bo = bpy.data.objects.new('CloudShadow', bm); scene.collection.objects.link(bo); bo.visible_camera = bo.visible_glossy = bo.visible_diffuse = False
    return so


def light_knight(scene, quality):
    """Surround the knight with sky and rendered landscape as one HDR environment. Returns the image."""
    pl = read_rgb(cache_path('panorama.exr', quality)); sk = read_rgb(cache_path('sky.exr', quality))
    EW = int(round(pl.shape[1]/(PLATE_YAW[1]-PLATE_YAW[0])*360/2)*2); EH = EW//2; env = cv2.resize(sk.astype(np.float32), (EW, EH), interpolation=cv2.INTER_LINEAR)
    x0, x1 = [int(round((q+180)/360*EW)) for q in PLATE_YAW]; y0, y1 = int(round((90-PLATE_EL[1])/180*EH)), int(round((90-PLATE_EL[0])/180*EH)); p = cv2.resize(pl.astype(np.float32), (x1-x0, y1-y0), interpolation=cv2.INTER_AREA if pl.shape[1] > x1-x0 else cv2.INTER_CUBIC)
    fw = 40; m = np.zeros(p.shape[:2], np.float32); m[1:-1, 1:-1] = 1; m = np.minimum(1, cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)/fw)[..., None]; env[y0:y1, x0:x1] = p*m+env[y0:y1, x0:x1]*(1-m); env = np.clip(env, 0, 60)
    ep = cache_path('environment.exr', quality); write_exr(ep, env); img = bpy.data.images.load(ep); img.colorspace_settings.name = 'Linear Rec.709'
    w = bpy.data.worlds.new('Winter'); scene.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear(); tc, mp, et, bg, wo = [nt.nodes.new('ShaderNode'+k) for k in ('TexCoord', 'Mapping', 'TexEnvironment', 'Background', 'OutputWorld')]; mp.inputs['Rotation'].default_value[2] = -np.pi/2; cool = nt.nodes.new('ShaderNodeMixRGB'); et.image = img; et.interpolation = 'Cubic'
    for a, b in ((tc.outputs['Generated'], mp.inputs[0]), (mp.outputs[0], et.inputs[0]), (et.outputs[0], cool.inputs[1]), (bg.outputs[0], wo.inputs[0])): nt.links.new(a, b)
    # the open shade he lies in is lit by blue sky: cool the light, never the visible picture
    cool.blend_type = 'MULTIPLY'; cool.inputs[2].default_value = (.80, .815, .84, 1); lp_ = nt.nodes.new('ShaderNodeLightPath'); iv = nt.nodes.new('ShaderNodeMath'); iv.operation = 'SUBTRACT'; iv.inputs[0].default_value = 1; nt.links.new(lp_.outputs['Is Camera Ray'], iv.inputs[1]); nt.links.new(iv.outputs[0], cool.inputs[0]); nt.links.new(cool.outputs[0], bg.inputs[0])
    w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024
    return img


def last_light(scene):
    """The cloud shadow slides off his slope: low sun reaches the snow around him as his breathing fades."""
    sl = bpy.data.lights.new('LastLight', 'SUN'); sl.color = (1, .56, .34); sl.angle = .03; so = bpy.data.objects.new('LastLight', sl); scene.collection.objects.link(so); so.rotation_euler = Vector(SUN).to_track_quat('Z', 'Y').to_euler()
    for t, e in ((0, 0.), (LIGHT_ARRIVES[0], 0.), (sum(LIGHT_ARRIVES)/2, 1.3), (LIGHT_ARRIVES[1], 3.4)): sl.energy = e; sl.keyframe_insert('energy', frame=round(t*FPS))


def veiled_sun(scene):
    """The low sun behind thin cloud: weak and soft, but it comes from one side, so plates and snow gain form and soft shadows."""
    sl = bpy.data.lights.new('VeiledSun', 'SUN'); sl.color = (1, .90, .78); sl.angle = .30; sl.energy = 1.15; so = bpy.data.objects.new('VeiledSun', sl); scene.collection.objects.link(so); so.rotation_euler = Vector((SUN[0], SUN[1], SUN[2]+.14)).to_track_quat('Z', 'Y').to_euler()
