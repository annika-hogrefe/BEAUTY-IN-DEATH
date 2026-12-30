"""Every procedural material in the film: far landscape first, then the knight and the snow around him."""
import os
import bpy
from character.ornament import TILE, scrollwork
from scene.surface_maps import engraving_normal, snow_maps
from utils.helpers import new_material, project_path


# ---------------------------------------------------------------- far landscape
def terrain_material(rock_threshold):
    m, N = new_material('SnowRock'); P = N('NewGeometry').outputs['Position']; nz = N('SeparateXYZ', {0: N('NewGeometry').outputs['Normal']}).outputs[2]
    steep = N('Attribute', attribute_name='steep').outputs['Fac']; dist = N('Attribute', attribute_name='dist').outputs['Fac']
    def noise(scale, det, rough=.55, vec=P): return N('TexNoise', {'Vector': vec, 'Scale': scale, 'Detail': det, 'Roughness': rough}).outputs[0]
    def math(op, a, b=0., c=0.): return N('Math', {0: a, 1: b, 2: c}, operation=op).outputs[0]
    str_v = N('Mapping', {0: P, 3: (1, 1, .28)}).outputs[0]
    n1 = noise(.0065, 8, .62, str_v); n2 = noise(.035, 7, .65)
    k = math('ADD', steep, math('MULTIPLY', math('SUBTRACT', n1, .5), 1.7)); k = math('ADD', k, math('MULTIPLY', math('SUBTRACT', n2, .5), .9))
    rockf = N('MapRange', {0: k, 1: rock_threshold-.02, 2: rock_threshold+.22}, interpolation_type='SMOOTHSTEP').outputs[0]
    strata = noise(.02, 9, .7, N('Mapping', {0: P, 2: (.25, .12, 0), 3: (.35, .35, 2.2)}).outputs[0])
    rc = N('ValToRGB', {0: strata}).outputs[0]; e = rc.node.color_ramp.elements
    e[0].position = .32; e[0].color = (.018, .021, .027, 1); e[1].position = .72; e[1].color = (.125, .122, .125, 1)
    bump = N('Bump', {'Strength': .55, 'Distance': 9., 'Height': noise(.05, 8, .65)}).outputs[0]
    rock = N('BsdfPrincipled', {'Base Color': rc, 'Roughness': .82, 'Normal': bump})
    sb = N('Bump', {'Strength': .35, 'Distance': 2.5, 'Height': noise(.05, 6, .55, N('Mapping', {0: P, 3: (1, .45, 1)}).outputs[0])}).outputs[0]
    fb = N('Bump', {'Strength': .30, 'Distance': .12, 'Height': noise(1.1, 6, .55, N('Mapping', {0: P, 3: (1, .4, 1)}).outputs[0]), 'Normal': sb}).outputs[0]
    dust = N('MapRange', {0: math('ADD', noise(.11, 6, .7, N('Mapping', {0: P, 3: (.5, .5, 1.9)}).outputs[0]), math('MULTIPLY', math('SUBTRACT', n1, .5), .8)), 1: .47, 2: .60, 3: 0., 4: .8}).outputs[0]
    N.tree.links.new(N('MixRGB', {0: dust, 1: rc, 2: (.66, .70, .76, 1)}).outputs[0], rock.inputs['Base Color'])
    snow = N('BsdfPrincipled', {'Base Color': (.80, .845, .90, 1), 'Roughness': .62, 'Specular IOR Level': .25, 'Normal': fb})
    out = N('OutputMaterial', {0: N('MixShader', {0: rockf, 1: snow.outputs[0], 2: rock.outputs[0]}).outputs[0]}); return m


def ice_material():
    m, N = new_material('FrozenLake'); P = N('NewGeometry').outputs['Position']
    def noise(s, d, r=.55, v=P): return N('TexNoise', {'Vector': v, 'Scale': s, 'Detail': d, 'Roughness': r}).outputs[0]
    wind = N('Mapping', {0: P, 2: (0, 0, .5), 3: (1, .33, 1)}).outputs[0]
    cov = N('MapRange', {0: noise(.0046, 9, .62, wind), 1: .575, 2: .66}, interpolation_type='SMOOTHSTEP').outputs[0]
    warp = N('VectorMath', {0: P, 1: N('VectorMath', {0: N('TexNoise', {'Vector': P, 'Scale': .01, 'Detail': 4}).outputs[1], 1: (70, 70, 0)}, operation='MULTIPLY').outputs[0]}, operation='ADD').outputs[0]
    cr = N('TexVoronoi', {'Vector': warp, 'Scale': .0036}, feature='DISTANCE_TO_EDGE').outputs[0]
    cf = N('MapRange', {0: cr, 1: 0., 2: .010, 3: .42, 4: 0.}).outputs[0]
    f = N('Math', {0: cov, 1: cf}, operation='MAXIMUM').outputs[0]
    nr = N('Bump', {'Strength': .025, 'Distance': .3, 'Height': noise(.08, 4)}).outputs[0]
    ice = N('BsdfPrincipled', {'Base Color': (.030, .060, .080, 1), 'Roughness': .035, 'IOR': 1.40, 'Specular IOR Level': .9, 'Normal': nr})
    snow = N('BsdfPrincipled', {'Base Color': (.76, .81, .87, 1), 'Roughness': .6})
    N('OutputMaterial', {0: N('MixShader', {0: f, 1: ice.outputs[0], 2: snow.outputs[0]}).outputs[0]}); return m


def forest_material(name, col, rough):
    m, N = new_material(name)
    rnd = N('ObjectInfo').outputs['Random']; hsv = N('HueSaturation', {'Color': (*col, 1), 'Value': N('MapRange', {0: rnd, 3: .65, 4: 1.3}).outputs[0]}).outputs[0]
    N('OutputMaterial', {0: N('BsdfPrincipled', {'Base Color': hsv if name == 'Needles' else (*col, 1), 'Roughness': rough}).outputs[0]}); return m


# ---------------------------------------------------------------- knight and near snow
SNOW = (.80, .845, .90, 1)


def frost(N, base, P, lo=.80, amt=1.):
    """Rime and snow that settled while he stood. It follows the plate, so nothing appears or melts when a limb turns."""
    nz = N('SeparateXYZ', {0: N('TexCoord').outputs['Normal']}).outputs[2]
    k = N.math('ADD', N.math('MULTIPLY', nz, .55), N.math('ADD', N.math('MULTIPLY', N.noise(P, 62, 8, .70), .60), N.math('MULTIPLY', N.noise(P, 9, 3), .38)))
    f = N.math('MULTIPLY', N.step(k, lo, lo+.20), N.math('MULTIPLY', amt, .85))
    bmp = N('Bump', {'Strength': .8, 'Distance': .002, 'Height': N.noise(P, 420, 3)}).outputs[0]
    return N.shmix(f, base, N('BsdfPrincipled', {'Base Color': SNOW, 'Roughness': .7, 'Normal': bmp}).outputs[0])


def steel(name, wounds=False, lo=.93, dark=1., amt=1.):
    m, N = new_material(name); P = N('TexCoord').outputs['Object']
    big = N.noise(P, 14, 6, .6); mid = N.noise(P, 70, 6, .65); fine = N.noise(P, 600, 3)
    scr = 0.
    hs = []
    for i, (rot, s) in enumerate((((.3, .2, .5), 1.), ((1.1, .4, 2.1), 1.2), ((.2, 1.3, 1.2), .8))):
        q = N.noise(N.map(N.map(P, (1, 1, 1), rot), (900*s, 14, 260*s)), 1., 2, .5); hs.append(N.step(q, .665, .73))
    scr = N.math('MAXIMUM', N.math('MAXIMUM', hs[0], hs[1]), hs[2]); scr = N.math('MULTIPLY', scr, N.step(N.noise(P, 21, 3), .42, .6))
    cav = N('NewGeometry').outputs['Pointiness']; open_ = N.occlusion(.030)          # dirt collects and light dies where plates overlap
    grime = N.math('MAXIMUM', N.math('MULTIPLY', N.step(open_, .62, .22), .85), N.math('MAXIMUM', N.step(N.math('ADD', big, N.math('MULTIPLY', mid, .55)), .80, 1.02), N.step(cav, .497, .47)))
    burn = N.step(N.noise(P, 8, 4, .55), .36, .66); col = N.mix(burn, (.125*dark, .125*dark, .130*dark, 1), (.35*dark, .355*dark, .365*dark, 1)); col = N.mix(grime, col, (.050, .040, .034, 1)); col = N.mix(scr, col, (.68, .70, .73, 1))
    rust = N.step(N.math('ADD', N.math('MULTIPLY', grime, .4), N.noise(P, 46, 7, .7)), .86, 1.02); col = N.mix(N.math('MULTIPLY', rust, .75), col, (.115, .048, .022, 1))
    ro = N.math('ADD', N.math('ADD', .33, N.math('MULTIPLY', mid, .22)), N.math('MULTIPLY', grime, .26)); met = N.math('SUBTRACT', 1., N.math('MULTIPLY', rust, .8))
    ht = N.math('ADD', N.math('ADD', N.math('MULTIPLY', mid, .5), N.math('MULTIPLY', scr, -.35)), N.math('MULTIPLY', fine, .10)); bmp = N('Bump', {'Strength': .30, 'Distance': .0012, 'Height': ht}).outputs[0]
    # brass edges and blackened scrollwork (see character/ornament.py)
    at = lambda k: N('Attribute', attribute_name=k).outputs['Fac']; brass = N.step(at('trim'), 0., .0005); panel = N.step(at('orn'), 0., .0005)
    img = N('TexImage', {'Vector': N('CombineXYZ', {0: N.math('DIVIDE', at('ou'), TILE), 1: N.math('DIVIDE', at('ov'), TILE)}).outputs[0]}, interpolation='Cubic'); img.image = bpy.data.images.load(scrollwork(os.path.join(project_path('cache', 'ornament.png'))), check_existing=True); img.image.colorspace_settings.name = 'Non-Color'
    rel = img.outputs[0]; ground = N.math('MULTIPLY', panel, N.step(rel, .52, .22)); high = N.math('MULTIPLY', panel, N.step(rel, .55, .85))
    gold = N.mix(N.step(N.math('ADD', big, N.math('MULTIPLY', mid, .6)), .60, .95), (.50, .36, .17, 1), (.135, .085, .045, 1)); gold = N.mix(N.math('MULTIPLY', scr, .6), gold, (.86, .70, .38, 1))
    # handling: greasy smears, dried mud and meltwater break up the clean plate
    smear = N.noise(N.map(P, (30, 30, 7), (.4, .2, .9)), 1., 5, .62); film = N.step(N.noise(P, 5.5, 6, .68), .44, .66)
    col = N.mix(N.math('MULTIPLY', film, .34), col, (.085, .076, .066, 1)); gold = N.mix(N.math('MULTIPLY', film, .45), gold, (.115, .082, .050, 1))
    col = N.mix(brass, col, gold); col = N.mix(N.math('MULTIPLY', high, .28), col, N.mix(brass, (.62, .64, .68, 1), (.84, .66, .34, 1))); col = N.mix(N.math('MULTIPLY', ground, .70), col, (.034, .030, .028, 1))
    ro = N.math('ADD', ro, N.math('ADD', N.math('MULTIPLY', film, .16), N.math('MULTIPLY', N.math('SUBTRACT', smear, .5), .34)))
    ro = N.math('ADD', ro, N.math('SUBTRACT', N.math('MULTIPLY', ground, .30), N.math('MULTIPLY', high, .10)))
    carved = N.normal_map(engraving_normal(), N.math('MULTIPLY', panel, 1.6)); worn = N('VectorMath', {0: N('VectorMath', {0: bmp, 1: carved}, operation='ADD').outputs[0]}, operation='NORMALIZE').outputs[0]
    lift = N.math('ADD', N.math('MULTIPLY', brass, .0010), N.math('MULTIPLY', panel, .0006)); bmp = N('Bump', {'Strength': 1., 'Distance': 1., 'Height': lift, 'Normal': worn}).outputs[0]
    shade = N.step(open_, .10, .80, .42, 1.); col = N.mix(shade, (0, 0, 0, 1), col)
    b = N('BsdfPrincipled', {'Base Color': col, 'Metallic': met, 'Roughness': ro, 'Normal': bmp}); sh = frost(N, b.outputs[0], P, lo, amt)
    if wounds:
        w = N('Attribute', attribute_name='wound').outputs['Fac']; bl = N('Attribute', attribute_name='blood').outputs['Fac']; bf = N.step(N.math('ADD', bl, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, 160, 4), .5), .5)), .30, .62)
        blood = N('BsdfPrincipled', {'Base Color': N.mix(N.step(mid, .4, .6), (.105, .0045, .0035, 1), (.034, .0018, .0016, 1)), 'Roughness': .34, 'Specular IOR Level': .22, 'Normal': bmp})
        raw = N('BsdfPrincipled', {'Base Color': (.62, .64, .67, 1), 'Metallic': 1., 'Roughness': .33, 'Normal': bmp}); hole = N('BsdfDiffuse', {0: (.004, .002, .002, 1)})
        sh = N.shmix(N.math('MULTIPLY', N.step(w, .0125, .0095), .8), sh, raw.outputs[0]); sh = N.shmix(N.math('MULTIPLY', bf, .93), sh, blood.outputs[0]); sh = N.shmix(N.step(w, .0066, .0054), sh, hole.outputs[0])
    N.out(sh, ((.27, .28, .30), .9, .38)); return m


def cloth(name, col, lo=.86, sc_=900):
    m, N = new_material(name); P = N('TexCoord').outputs['Object']; a = N('TexWave', {'Vector': P, 'Scale': sc_*.3, 'Distortion': 1.5, 'Detail': 2.}, bands_direction='X').outputs[1]; b = N('TexWave', {'Vector': P, 'Scale': sc_*.3, 'Distortion': 1.5, 'Detail': 2.}, bands_direction='Z').outputs[1]
    h = N.math('ADD', N.math('ADD', N.math('MULTIPLY', a, .2), N.math('MULTIPLY', b, .2)), N.noise(P, 60, 6, .7)); bmp = N('Bump', {'Strength': .7, 'Distance': .003, 'Height': h}).outputs[0]
    c = N.mix(N.noise(P, 25, 5), tuple(.55*x for x in col)+(1,), tuple(1.5*x for x in col)+(1,)); N.out(frost(N, N('BsdfPrincipled', {'Base Color': c, 'Roughness': .92, 'Sheen Weight': .25, 'Normal': bmp}).outputs[0], P, lo), (col, 0., .9)); return m


def leather(name='GloveLeather', dark=(.020, .012, .008), light=(.060, .036, .022)):
    m, N = new_material(name); P = N('TexCoord').outputs['Object']; v = N('TexVoronoi', {'Vector': P, 'Scale': 620.}, feature='DISTANCE_TO_EDGE').outputs[0]
    bmp = N('Bump', {'Strength': .5, 'Distance': .0008, 'Height': N.math('ADD', N.step(v, 0, .12), N.noise(P, 90, 5))}).outputs[0]
    N.out(N('BsdfPrincipled', {'Base Color': N.mix(N.step(N.noise(P, 60, 7, .7), .30, .70), dark+(1,), light+(1,)), 'Roughness': .52, 'Normal': bmp}).outputs[0]); return m


def arrow_wood(name='AshShaft', dark=(.215, .128, .064), light=(.40, .262, .145)):
    m, N = new_material(name); P = N('TexCoord').outputs['Object']; g = N.noise(N.map(P, (1500, 1500, 13)), 1., 4, .55); d = N.noise(P, 30, 4)
    c = N.mix(N.step(g, .25, .78), dark+(1,), light+(1,)); c = N.mix(N.math('MULTIPLY', N.step(d, .5, .68), .6), c, (.075, .046, .028, 1))
    z = N('SeparateXYZ', {0: P}).outputs[2]; c = N.mix(N.step(N.math('ADD', z, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, 130, 3), .5), .05)), .040, .012), c, (.045, .004, .003, 1))
    N.out(N('BsdfPrincipled', {'Base Color': c, 'Roughness': .52, 'Normal': N('Bump', {'Strength': .18, 'Distance': .0003, 'Height': g}).outputs[0]}).outputs[0]); return m


def feather(name, a, b):
    m, N = new_material(name); P = N('TexCoord').outputs['Object']; X = N('SeparateXYZ', {0: P}); r = N('VectorMath', {0: N('CombineXYZ', {0: X.outputs[0], 1: X.outputs[1]}).outputs[0]}, operation='LENGTH').outputs['Value']; z = X.outputs[2]
    t = N.math('SUBTRACT', z, N.math('MULTIPLY', r, 1.15)); barb = N('TexNoise', {'W': N.math('MULTIPLY', t, 1500.), 'Scale': 1., 'Detail': 3.}, noise_dimensions='1D').outputs[0]
    band = N('TexNoise', {'W': N.math('MULTIPLY', t, 95.), 'Scale': 1., 'Detail': 2.}, noise_dimensions='1D').outputs[0]
    c = N.mix(N.step(band, .47, .58), a+(1,), b+(1,)); c = N.mix(N.math('MULTIPLY', N.step(barb, .4, .7), .45), c, tuple(.35*x for x in b)+(1,)); bmp = N('Bump', {'Strength': .8, 'Distance': .0006, 'Height': barb}).outputs[0]
    s = N('BsdfPrincipled', {'Base Color': c, 'Roughness': .68, 'Sheen Weight': .2, 'Normal': bmp}).outputs[0]; s = N.shmix(.28, s, N('BsdfTranslucent', {0: c}).outputs[0])
    gap = N.math('MULTIPLY', N.step(barb, .70, .76), N.step(r, .009, .019)); N.out(N.shmix(gap, s, N('BsdfTransparent').outputs[0])); return m


def near_snow(subsurface=True):
    normal, rough = snow_maps()
    m, N = new_material('NearSnow'); P = N('NewGeometry').outputs['Position']; d = N('Attribute', attribute_name='rad').outputs['Fac']; bl = N('Attribute', attribute_name='blood').outputs['Fac']
    h = N.math('ADD', N.math('MULTIPLY', N.noise(P, 26, 8, .62), .9), N.math('MULTIPLY', N.noise(P, 240, 4, .6), .22)); bmp = N('Bump', {'Strength': .60, 'Distance': .012, 'Height': h, 'Normal': N.normal_map(normal, 1.4)}).outputs[0]
    cr = N('TexVoronoi', {'Vector': P, 'Scale': 900.}, feature='F1'); sp = N.math('MULTIPLY', N.step(N('SeparateXYZ', {0: cr.outputs['Color']}).outputs[0], .93, .97), N.step(d, 3., .8))
    c = N.mix(N.math('MULTIPLY', N.noise(P, 5, 5), .30), SNOW, (.66, .73, .82, 1)); c = N.mix(N.step(N.math('ADD', bl, N.math('MULTIPLY', N.math('SUBTRACT', N.noise(P, 190, 4), .5), .7)), .35, .75), c, (.16, .008, .008, 1))
    c = N.mix(N.step(N.occlusion(.16), .15, .95), N('MixRGB', {0: 1., 1: c, 2: (.60, .68, .80, 1)}, blend_type='MULTIPLY').outputs[0], c)          # hollows and footprints: blue, darker
    grain = N.image(rough, N('UVMap', uv_map='UVMap').outputs[0]); s = N('BsdfPrincipled', {'Base Color': c, 'Roughness': N.math('ADD', N.math('MULTIPLY', sp, -.45), grain), 'Subsurface Weight': .35 if subsurface else 0., 'Subsurface Radius': (.012, .018, .026), 'Subsurface Scale': 1., 'Specular IOR Level': .35, 'Normal': bmp}).outputs[0]
    N.out(s, ((.76, .81, .87), 0., .7)); return m


def mail_steel():
    """Rust-browned rings."""
    m, N = new_material('MailSteel'); P = N('TexCoord').outputs['Object']; r = N.step(N.noise(P, 50, 6, .7), .38, .62); N.out(N('BsdfPrincipled', {'Base Color': N.mix(r, (.20, .165, .145, 1), (.105, .052, .032, 1)), 'Metallic': N.math('SUBTRACT', 1., N.math('MULTIPLY', r, .55)), 'Roughness': .46}).outputs[0], ((.12, .09, .075), .7, .5)); return m


def litter():
    m, N = new_material('Litter'); N.out(N('BsdfPrincipled', {'Base Color': (.045, .030, .018, 1), 'Roughness': .8}).outputs[0]); return m


def sinew():
    m, N = new_material('Sinew'); N.out(N('BsdfPrincipled', {'Base Color': (.09, .035, .022, 1), 'Roughness': .6}).outputs[0]); return m


def blood_in_snow():
    m, N = new_material('BloodInSnow'); N.out(N('BsdfPrincipled', {'Base Color': (.27, .010, .009, 1), 'Roughness': .5, 'Specular IOR Level': .2}).outputs[0]); return m
