"""Light: a low winter sun on the far mountains, cold open shade on the knight."""
import bpy, cv2
import numpy as np
from mathutils import Vector
from scene.layout import PLATE_EL, PLATE_YAW, SUN
from utils.helpers import cache_path, read_rgb, write_exr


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

    # a ridge outside the view keeps the knight's own slope in cold shade; the summits keep the last sun
    bm = bpy.data.meshes.new('Shade'); a_ = np.linspace(0, 2*np.pi, 48, endpoint=False); up = np.array([0, 0, 1.]); u_ = np.cross(up, SUN); u_ /= np.linalg.norm(u_); v_ = np.cross(SUN, u_)
    c_ = np.array([30, 330, 330.])+SUN*2600; bm.from_pydata([tuple(c_+u_*np.cos(q)*560+v_*np.sin(q)*230) for q in a_], [], [list(range(48))])
    bo = bpy.data.objects.new('Shade', bm); scene.collection.objects.link(bo)
    bo.visible_camera = bo.visible_glossy = bo.visible_diffuse = False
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
    cool.blend_type = 'MULTIPLY'; cool.inputs[2].default_value = (.84, .97, 1.13, 1); lp_ = nt.nodes.new('ShaderNodeLightPath'); iv = nt.nodes.new('ShaderNodeMath'); iv.operation = 'SUBTRACT'; iv.inputs[0].default_value = 1; nt.links.new(lp_.outputs['Is Camera Ray'], iv.inputs[1]); nt.links.new(iv.outputs[0], cool.inputs[0]); nt.links.new(cool.outputs[0], bg.inputs[0])
    w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 1024
    return img
