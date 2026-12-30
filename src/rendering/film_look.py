"""Film Look: a reusable Blender compositor setup that gives rendered frames the character of photographed film.

Every effect is one labelled block with its own switch and amount, exposed as inputs of the node group "Film Look".
Defaults come from `film_look` in project_config.json. Use it on any scene:

    import film_look; film_look.apply(bpy.context.scene)          # grades the render itself
    film_look.apply(scene, image=bpy.data.images['frame.exr'])    # grades an existing scene-linear picture
"""
import bpy

DEFAULTS = {
    'lens_distortion': {'enabled': True, 'amount': 0.012},
    'chromatic_aberration': {'enabled': True, 'amount': 0.0035},
    'bloom': {'enabled': True, 'amount': 0.10, 'threshold': 0.9, 'size': 0.55},
    'vignette': {'enabled': True, 'amount': 0.34},
    'exposure': {'enabled': True, 'stops': -0.95},
    'colour': {'enabled': True, 'saturation': 0.74, 'shadows': [0.92, 1.0, 1.06], 'highlights': [1.03, 1.0, 0.95]},
    'contrast': {'enabled': True, 'amount': 1.38, 'pivot': 0.18, 'toe': 0.018},
    'grain': {'enabled': True, 'amount': 0.028},
}

VIGNETTE_SHAPE, VIGNETTE_FROM, VIGNETTE_TO = 3., .45, 1.2          # as fractions of the way from the centre to an edge


def _settings(config):
    return {k: {**v, **(config or {}).get(k, {})} for k, v in DEFAULTS.items()}


def build(config=None):
    """Create (or replace) the node group. Order follows the light: lens, film halation, exposure, colour, contrast, grain."""
    s = _settings(config); old = bpy.data.node_groups.get('Film Look')
    if old: bpy.data.node_groups.remove(old)
    g = bpy.data.node_groups.new('Film Look', 'CompositorNodeTree'); I = g.interface
    I.new_socket('Image', in_out='INPUT', socket_type='NodeSocketColor'); I.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')

    def control(name, kind, value, lo=None, hi=None):
        k = I.new_socket(name, in_out='INPUT', socket_type='NodeSocket'+kind); k.default_value = value
        if lo is not None: k.min_value, k.max_value = lo, hi
    names = (('lens_distortion', 'Lens distortion', 'amount', 0, .2), ('chromatic_aberration', 'Chromatic aberration', 'amount', 0, .05), ('bloom', 'Bloom', 'amount', 0, 1), ('vignette', 'Vignette', 'amount', 0, 1),
             ('exposure', 'Exposure', 'stops', -5, 5), ('colour', 'Colour', 'saturation', 0, 2), ('contrast', 'Contrast', 'amount', .5, 2), ('grain', 'Film grain', 'amount', 0, .5))
    for key, label, field, lo, hi in names: control(label, 'Bool', s[key]['enabled']); control(f'{label} {field}', 'Float', s[key][field], lo, hi)

    x = [0]; N = g.nodes.new; L = g.links.new; gi = N('NodeGroupInput'); gi.location = (-300, 0); at = {o.name: o for o in gi.outputs}
    def frame(label): f = N('NodeFrame'); f.label = label; x[0] += 260; return f
    def node(kind, parent, y=0, **inputs):
        n = N(kind); n.parent = parent; n.location = (x[0], y); x[0] += 190
        for k, v in inputs.items(): _set(n.inputs[k.replace('_', ' ')], v)
        return n
    def _set(sock, v): L(v, sock) if isinstance(v, bpy.types.NodeSocket) else setattr(sock, 'default_value', v)
    def math(op, a, b, f, y=-300, c=None):
        n = N('ShaderNodeMath'); n.operation = op; n.parent = f; n.location = (x[0], y); x[0] += 170
        for i, v in enumerate((a, b)+(() if c is None else (c,))): _set(n.inputs[i], v)
        return n.outputs[0]
    def vec(op, a, b, f, y=-300):
        n = N('ShaderNodeVectorMath'); n.operation = op; n.parent = f; n.location = (x[0], y); x[0] += 170; _set(n.inputs[0], a)
        _set(n.inputs['Scale'] if op == 'SCALE' else n.inputs[1], b) if b is not None else None; return n.outputs['Value' if op in ('LENGTH', 'DOT_PRODUCT') else 'Vector']
    def switch(label, before, after, f):
        n = N('CompositorNodeSwitch'); n.parent = f; n.label = label+' on/off'; n.location = (x[0], 120); x[0] += 170; L(at[label], n.inputs[0]); L(before, n.inputs[1]); L(after, n.inputs[2]); return n.outputs[0]
    img = at['Image']

    f = frame('Lens distortion'); n = node('CompositorNodeLensdist', f, Image=img, Distortion=math('MULTIPLY', at['Lens distortion amount'], -1., f), Fit=True); img = switch('Lens distortion', img, n.outputs[0], f)
    f = frame('Chromatic aberration'); n = node('CompositorNodeLensdist', f, Image=img, Dispersion=at['Chromatic aberration amount'], Fit=True); img = switch('Chromatic aberration', img, n.outputs[0], f)
    f = frame('Bloom'); n = node('CompositorNodeGlare', f, Image=img, Type='Bloom', Quality='High', Threshold=s['bloom']['threshold'], Smoothness=.6, Clamp=True, Maximum=6., Strength=at['Bloom amount'], Size=s['bloom']['size'], Tint=(1., .93, .86, 1.)); img = switch('Bloom', img, n.outputs[0], f)
    f = frame('Vignette'); c = node('CompositorNodeImageCoordinates', f, -300, Image=img); xy = N('ShaderNodeSeparateXYZ'); xy.parent = f; xy.location = (x[0], -300); x[0] += 170; L(vec('ABSOLUTE', vec('MULTIPLY', vec('SUBTRACT', c.outputs['Normalized'], (.5, .5, 0), f), (2., 2., 0), f), None, f), xy.inputs[0])
    # a rounded frame, not a circle: 1 at the middle of all four edges, slightly more in the corners
    r = math('POWER', math('ADD', math('POWER', xy.outputs[0], VIGNETTE_SHAPE, f), math('POWER', xy.outputs[1], VIGNETTE_SHAPE, f), f), 1/VIGNETTE_SHAPE, f)
    fall = N('ShaderNodeMapRange'); fall.parent = f; fall.location = (x[0], -300); x[0] += 170; fall.interpolation_type = 'SMOOTHSTEP'; L(r, fall.inputs[0]); fall.inputs[1].default_value = VIGNETTE_FROM; fall.inputs[2].default_value = VIGNETTE_TO
    v = vec('SCALE', img, math('SUBTRACT', 1., math('MULTIPLY', fall.outputs[0], at['Vignette amount'], f), f), f); img = switch('Vignette', img, v, f)
    f = frame('Exposure'); n = node('CompositorNodeExposure', f, Image=img, Exposure=at['Exposure stops']); img = switch('Exposure', img, n.outputs[0], f)
    f = frame('Colour: cool shadows, slightly warm highlights'); b = node('CompositorNodeRGBToBW', f, -300, Image=img); w = N('ShaderNodeMapRange'); w.parent = f; w.location = (x[0], -300); x[0] += 170; w.interpolation_type = 'SMOOTHSTEP'; L(b.outputs[0], w.inputs[0]); w.inputs[1].default_value = .06; w.inputs[2].default_value = .95
    sat = node('CompositorNodeHueSat', f, Image=img, Saturation=at['Colour saturation']); m = N('ShaderNodeMix'); m.data_type = 'VECTOR'; m.parent = f; m.location = (x[0], -300); x[0] += 170; L(w.outputs[0], m.inputs[0]); m.inputs[4].default_value = s['colour']['shadows']; m.inputs[5].default_value = s['colour']['highlights']
    img = switch('Colour', img, vec('MULTIPLY', sat.outputs[0], m.outputs[1], f, 0), f)
    # contrast around middle grey with a film toe: pivot * ((x + toe) / (pivot + toe)) ^ amount. The toe keeps detail in dark armour
    f = frame('Contrast'); p, toe = s['contrast']['pivot'], s['contrast']['toe']; k = N('ShaderNodeCombineXYZ'); k.parent = f; k.location = (x[0], -300); x[0] += 170
    for i in range(3): L(at['Contrast amount'], k.inputs[i])
    img = switch('Contrast', img, vec('MULTIPLY', vec('POWER', vec('MAXIMUM', vec('SCALE', vec('ADD', img, (toe, toe, toe), f, 0), 1/(p+toe), f, 0), (0, 0, 0), f, 0), k.outputs[0], f, 0), (p, p, p), f, 0), f)
    # grain: denser in the mid-tones, never on a clean black, slightly soft so it reads as silver and not as pixels
    f = frame('Film grain'); c = node('CompositorNodeImageCoordinates', f, -300, Image=img); t = node('CompositorNodeSceneTime', f, -500); wn = node('ShaderNodeTexWhiteNoise', f, -300); wn.noise_dimensions = '4D'; L(c.outputs['Pixel'], wn.inputs[0]); L(math('MULTIPLY', t.outputs['Frame'], 1.618, f, -500), wn.inputs[1])
    bl = node('CompositorNodeBlur', f, -300, Image=wn.outputs['Color']); bl.inputs['Size'].default_value = (1.3, 1.3); mono = node('CompositorNodeHueSat', f, -300, Image=bl.outputs[0], Saturation=.35)
    gr = vec('SCALE', vec('SUBTRACT', mono.outputs[0], (.5, .5, .5), f), math('MULTIPLY', at['Film grain amount'], 7., f, -500), f); img = switch('Film grain', img, vec('MAXIMUM', vec('MULTIPLY', img, vec('ADD', gr, (1, 1, 1), f), f, 0), (0, 0, 0), f, 0), f)
    go = N('NodeGroupOutput'); go.location = (x[0]+200, 0); L(img, go.inputs[0]); return g


def apply(scene, config=None, image=None):
    """Put the Film Look on a scene's compositor. Without `image` it grades the scene's own render. Returns the control node."""
    g = build(config); t = bpy.data.node_groups.new('Film Look Compositor', 'CompositorNodeTree'); t.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor'); scene.compositing_node_group = t; scene.render.use_compositing = True
    src = t.nodes.new('CompositorNodeRLayers' if image is None else 'CompositorNodeImage'); src.location = (-300, 0)
    if image is not None: src.image = image
    look = t.nodes.new('CompositorNodeGroup'); look.node_tree = g; look.name = look.label = 'FILM LOOK CONTROLS'; look.width = 320; out = t.nodes.new('NodeGroupOutput'); out.location = (500, 0); view = t.nodes.new('CompositorNodeViewer'); view.location = (500, -200)
    t.links.new(src.outputs[0], look.inputs[0]); t.links.new(look.outputs[0], out.inputs[0]); t.links.new(look.outputs[0], view.inputs[0])
    v = scene.view_settings; v.view_transform = 'AgX'; v.look = 'None'; v.exposure = 0; v.gamma = 1; scene.display_settings.display_device = 'sRGB'; return look


class Grader:
    """Runs the compositor over finished scene-linear frames, one at a time."""
    def __init__(self, size, config, scratch):
        bpy.ops.wm.read_factory_settings(use_empty=True); self.scene = sc = bpy.context.scene; self.path = scratch; self.image = None; self.size = size; self.config = config
        sc.render.resolution_x, sc.render.resolution_y = size; sc.render.resolution_percentage = 100; sc.render.engine = 'CYCLES'; sc.cycles.samples = 1; sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_depth = '8'; sc.render.image_settings.color_mode = 'RGB'; sc.render.use_file_extension = False; sc.render.compositor_device = 'CPU'

    def __call__(self, rgb, frame):
        import cv2
        from utils.helpers import write_exr
        write_exr(self.path+'.exr', rgb)
        if self.image is None:
            self.image = bpy.data.images.load(self.path+'.exr'); self.image.colorspace_settings.name = 'Linear Rec.709'; apply(self.scene, self.config, self.image)
        else: self.image.reload()
        self.scene.frame_set(frame); self.scene.render.filepath = self.path+'.png'; bpy.ops.render.render(write_still=True); return cv2.imread(self.path+'.png')
