"""Render configuration. All quality numbers come from project_config.json."""
import os, time
import bpy
import numpy as np
from animation.camera import HOLD_FRAME, HOLD_VFOV, shutter
from scene.layout import PLATE_EL, PLATE_YAW
from utils.helpers import CONFIG, FPS, FRAME_COUNT


def _common(scene):
    scene.render.engine = CONFIG['render_engine']
    cy = scene.cycles; cy.device = CONFIG['device']; cy.use_adaptive_sampling = True; cy.use_denoising = True; cy.denoiser = 'OPENIMAGEDENOISE'; cy.caustics_reflective = False
    scene.render.resolution_percentage = 100; scene.view_layers[0].use_pass_z = True
    s = scene.render.image_settings; s.media_type = 'MULTI_LAYER_IMAGE'; s.file_format = 'OPEN_EXR_MULTILAYER'
    return cy, s


def configure_panorama(scene, q):
    """Settings for the far-landscape panorama; `q` is a quality block from the config."""
    cy, s = _common(scene); ppd = q['panorama_pixels_per_degree']; s.color_depth = '32'
    cy.samples = q['panorama_samples']; cy.adaptive_threshold = .02; cy.max_bounces = 4; cy.diffuse_bounces = 3; cy.glossy_bounces = 2
    scene.render.resolution_x = int((PLATE_YAW[1]-PLATE_YAW[0])*ppd); scene.render.resolution_y = int((PLATE_EL[1]-PLATE_EL[0])*ppd)
    scene.render.use_persistent_data = False; scene.view_settings.view_transform = 'Raw'


def configure_knight(scene, q, hold=False):
    """Settings for the first-person frames, or for the one wide still the final hold is cut from."""
    cy, s = _common(scene); s.color_depth = '16'
    scene.render.fps = FPS; scene.frame_start = 0; scene.frame_end = FRAME_COUNT-1
    cy.samples = q['hold_samples' if hold else 'samples']; cy.adaptive_threshold = q['hold_noise_threshold' if hold else 'noise_threshold']; cy.adaptive_min_samples = 8
    cy.max_bounces = 5; cy.diffuse_bounces = 2; cy.glossy_bounces = 3; cy.transparent_max_bounces = 8; cy.sample_clamp_indirect = 4; cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; cy.caustics_refractive = False
    scene.render.resolution_x, scene.render.resolution_y = q['hold_size' if hold else 'render_size']
    scene.render.film_transparent = True       # the far view is composited in finishing.py, where its mist and clouds move
    scene.render.use_persistent_data = True; mb = CONFIG['camera_realism']['motion_blur']; scene.render.use_motion_blur = mb['enabled']; scene.render.motion_blur_shutter = mb['shutter']      # set per frame below; the far view gets the same in finishing.py
    if hold:
        scene.camera.data.lens = 18/np.tan(np.radians(HOLD_VFOV/2)); scene.camera.data.dof.use_dof = False


def render_to(scene, path):
    """Render the current frame; the file only appears under its real name once it is complete."""
    tmp = f'{path[:-4]}_tmp{os.getpid()}.exr'; scene.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, path)


def render_frames(scene, frames, folder, update):
    """Render frames that do not exist yet, so an interrupted render can be resumed."""
    os.makedirs(folder, exist_ok=True)
    for fr in frames:
        path = os.path.join(folder, f'{fr:04d}.exr')
        if os.path.exists(path): continue
        t = time.time(); scene.frame_set(fr); update(fr/FPS); scene.render.motion_blur_shutter = max(shutter(fr/FPS), .01); render_to(scene, path); print(f'frame {fr}: {time.time()-t:.1f} s', flush=True)


def render_hold(scene, path, update):
    scene.frame_set(HOLD_FRAME); update(HOLD_FRAME/FPS); render_to(scene, path)
