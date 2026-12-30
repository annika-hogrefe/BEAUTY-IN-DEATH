"""THREE ARROWS: builds the scene, renders it and assembles the film.

    python src/main.py preview                   quick low-resolution film
    python src/main.py final                     full quality
    python src/main.py preview --stage frames    one stage only
    python src/main.py preview --frames 24,150   selected frames, exported as PNG
    python src/main.py preview --blend           save an editable .blend to blender/

Stages run in order, each in its own process so memory is returned between them. Finished stages are reused from
output/cache/<quality>; add --rebuild to run them again.
"""
import argparse, os, shutil, subprocess, sys

from utils.helpers import CONFIG, FIRST_FRAME, FRAME_COUNT, ROOT, cache_path, project_path

# stage -> the file that shows it is finished (None: decides for itself)
STAGES = {'terrain': 'terrain.npz', 'sky': 'sky.exr', 'landscape': 'landscape.exr', 'distance': 'distance.exr', 'atmosphere': 'panorama.exr', 'sound': 'sound.wav', 'frames': None, 'hold': 'hold.exr', 'finish': None}


def knight_scene(quality, hold=False):
    """The complete first-person scene, ready to render, and the function that places flying snow, cords and cloth for a given time."""
    import bpy
    from animation.camera import animate_camera
    from character.knight import animate_knight, build_knight, hang_cords
    from rendering.render_setup import configure_knight
    from scene.lighting import last_light, light_knight, veiled_sun
    from scene.snow_bed import build_snow_bed
    q = CONFIG['quality'][quality]
    bpy.ops.wm.read_factory_settings(use_empty=True); scene = bpy.context.scene
    knight = build_knight(); snow = build_snow_bed(q['subsurface_snow']); drape = hang_cords(knight)

    def update(t): snow(t); drape(t)
    animate_camera(scene); animate_knight(knight); light_knight(scene, quality); last_light(scene); veiled_sun(scene); configure_knight(scene, q, hold)
    return scene, update


def run_stage(stage, quality, frames=None):
    q = CONFIG['quality'][quality]; folder = os.path.dirname(cache_path('frames/x', quality)); hold = cache_path('hold.exr', quality)
    if stage == 'terrain':
        from scene.terrain import build_terrain; build_terrain(quality)
    elif stage == 'sky':
        from scene.sky import build_sky; build_sky(quality)
    elif stage in ('landscape', 'distance'):
        from scene.environment import render_panorama; render_panorama(quality, stage == 'distance')
    elif stage == 'atmosphere':
        from scene.atmosphere import add_atmosphere; add_atmosphere(quality)
    elif stage == 'sound':
        from audio.soundscape import build_soundscape; build_soundscape(cache_path('sound.wav', quality))
    elif stage == 'frames':
        from animation.camera import HOLD_CUT
        from rendering.render_setup import render_frames
        last = HOLD_CUT+16 if q['separate_final_hold'] else FRAME_COUNT      # overlap for the invisible blend into the hold
        scene, update = knight_scene(quality); render_frames(scene, frames or range(FIRST_FRAME, last, q['frame_step']), folder, update)
    elif stage == 'hold':
        from rendering.render_setup import render_hold
        if q['separate_final_hold']: scene, update = knight_scene(quality, hold=True); render_hold(scene, hold, update)
    elif stage == 'finish':
        from rendering.finishing import finish
        still = hold if q['separate_final_hold'] and os.path.exists(hold) else None
        if frames:
            finish(quality, folder, None, q['output_size'], still, only=frames, png_dir=project_path('previews', f'stills_{quality}', ''))
        else:
            out = project_path('final' if quality == 'final' else 'previews', f'three_arrows_{quality}.mp4')
            finish(quality, folder, out, q['output_size'], still, cache_path('sound.wav', quality)); print('film:', out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('quality', choices=list(CONFIG['quality'])); p.add_argument('--stage', choices=list(STAGES)); p.add_argument('--frames', help='comma-separated frame numbers')
    p.add_argument('--rebuild', action='store_true', help='discard this quality\'s cached results first'); p.add_argument('--blend', action='store_true')
    a = p.parse_args(); frames = [int(f) for f in a.frames.split(',')] if a.frames else None
    if a.stage:
        return run_stage(a.stage, a.quality, frames)
    if a.rebuild:
        shutil.rmtree(os.path.dirname(cache_path('x', a.quality)))
    stages = ['terrain', 'sky', 'landscape', 'distance', 'atmosphere'] if a.blend else list(STAGES)
    for stage in stages:
        done = STAGES[stage]
        if (done and os.path.exists(cache_path(done, a.quality))) or (stage == 'hold' and (frames or not CONFIG['quality'][a.quality]['separate_final_hold'])): continue
        print(f'== {stage}', flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), a.quality, '--stage', stage]+(['--frames', a.frames] if frames else []), check=True)
    if a.blend:
        import bpy
        from rendering import film_look
        scene, _ = knight_scene(a.quality); scene.render.film_transparent = False; film_look.apply(scene, CONFIG['film_look']); bpy.data.worlds['Winter'].node_tree.nodes['Environment Texture'].image.pack()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'blender', f'three_arrows_{a.quality}.blend'), compress=True)


if __name__ == '__main__':
    main()
