# Technical notes

## Pipeline

`src/main.py` runs each stage in its own process, because Blender does not reliably return memory between large scenes.

| Stage | Module | Result |
|---|---|---|
| terrain | `scene/terrain.py` | Heightfield from uplift versus river erosion |
| sky | `scene/sky.py` | 360-degree HDR sky with ray-marched clouds |
| landscape | `scene/environment.py` | Panorama of snow, rock, ice and several hundred thousand pines (Cycles) |
| distance | `scene/environment.py` | How far away every pixel of that panorama is: ground calculated directly, trees rendered |
| atmosphere | `scene/atmosphere.py` | Mist and haze ray-marched through that panorama |
| sound | `audio/soundscape.py` | Stereo soundtrack |
| frames | `character/`, `animation/`, `scene/snow_bed.py` | First-person frames with a transparent far view (Cycles) |
| finish | `rendering/finishing.py` | Moving clouds and mist, fog, motion blur, snowfall, powder, grade, encode |

## Coordinates

Metres. World: +Y is the final view, +X is right. Body: origin on the snow between his feet, +Y the way he walks, which is 52
degrees right of the final view.

## The body

One solver, `solve(t)` in `animation/body.py`, returns every joint at any moment. Blender, snow, cords and finishing all use it,
so nothing can drift apart.

| Segment | Length |
|---|---|
| Thigh / shin | 0.430 / 0.405 m |
| Upper arm / forearm | 0.300 / 0.262 m |
| Total height | about 1.80 m |

- **Camera.** It has no animation of its own. It sits between the eyes of a head carried by pelvis, spine and neck. Eyes also roll
  in their sockets, so looking down does not need an impossible neck.
- **Arms and legs** use two-bone IK. Bones never stretch and the wrist is limited to 48 degrees.
- **Walking.** Feet are planted first, then the pelvis is carried from foot to foot, as low as the legs require. Planted feet do
  not slide.
- **Failing strength.** The tables in `collapse.py` are intentions. `strength.py` integrates them as heavy, damped body parts pulled by
  muscles whose strength fades, and simulates his balance as an unstable stick with reflexes that arrive 0.16 s late.
- **Falling.** `falls()` takes over at `FAIL`. Between contacts a body part speeds up towards the next one, and the snow stops it within
  about 0.13 s while giving way a few centimetres. Easing into a contact would look like a camera move, so nothing does.
- **Order.** Pelvis first, then torso, shoulders, arms and head, each a little later than the one that carries it.
- **Head.** `hang()` simulates it as a weight on the neck, about 1.6 Hz and slightly underdamped. During the fall its target is simply
  how it hangs from his chest, so lag and jolts come from the body. The camera has no keys of its own at any point.
- **Fingers** close joint by joint and stop where they would touch the breastplate or a shaft.
- `tests/check_body.py` measures clipping of both arms against chest, shafts and legs, and checks sliding feet, bone lengths, neck bend and speed.
  It also fails if the collapse is too soft for a falling body, or too violent: the limits are at its end.

## Snow

The solved body carves a height grid frame by frame. Displaced snow piles up around each hollow. The result is stored as shape
keys. Clumps are real geometry; powder and soft clouds of snow are added in finishing with a depth test.

## Armour

Each part is built in its joint's space. Vertices store their distance to brass edges and engraved panels, so the shader draws
crisp borders at any resolution. `character/ornament.py` generates the scrollwork as a seamless relief. Cords and strips are
position-based chains that collide with chest, legs, shafts and snow.

## View and atmosphere

- 60-degree vertical field of view, about 91 degrees horizontal. A wider lens stretched arms and arrows and pushed the chest away,
  which made the body look like a model in front of a camera.
- The mountains are kilometres away, so one panorama serves every frame. Clouds, and three states of mist, are blended over it.
- **Haze** between him and the mountains uses the real distance and height of every pixel, denser low down and in drifting banks.
- **One wind.** `animation/weather.py` drives snowfall, powder, ground drift, haze and the sound of the wind together.
- **Failing sight** is optical only: softer edges, drifting focus, a brief double image after a jolt (`animation/vision.py`). It is
  applied before the grade, and never hides the movement: switch `atmosphere` and `vision` off in the config to check the bare animation.
- Near snow is real geometry and melts into the panorama between about 9 and 17 m, softened by depth-aware ground fog.

## The twelve image techniques

`python tests/check_techniques.py` builds the scene and confirms that each one feeds the picture.

| | Technique | Where it shows | Code |
|---|---|---|---|
| 1 | Procedural noise | snow, steel, cloth, rock, clouds, mist | `scene/materials.py`, `utils/noise.py` |
| 2 | Normal maps | wind crust on the snow, engraving on the armour | `scene/surface_maps.py` |
| 3 | Roughness map | glossy crust against loose snow; worn and greasy steel | `scene/surface_maps.py`, `scene/materials.py` |
| 4 | Ambient occlusion | dirt and darkness where plates overlap, blue shade in hollows of the snow | `N.occlusion` in `utils/helpers.py` |
| 5 | HDRI sky | light and reflections come from the film's own 360-degree HDR sky and landscape | `scene/sky.py`, `scene/lighting.py` |
| 6 | Soft shadows | a wide, veiled sun | `veiled_sun` in `scene/lighting.py` |
| 7 | Planar reflection | the flat ice of the lake mirrors the peaks; ray-traced | `ice_material` in `scene/materials.py` |
| 8 | Subsurface scattering | light travels inside the snow | `near_snow` in `scene/materials.py` |
| 9 | Particles | snowfall, flurry, powder, clumps | `rendering/finishing.py`, `animation/spray.py` |
| 10 | Volumetric light | sunbeams through cloud gaps, crossing the valley at the end | `march` in `scene/atmosphere.py` |
| 11 | Motion blur | body, camera, far view and flakes | `shutter` in `animation/camera.py` |
| 12 | Colour grade | the whole picture | `rendering/film_look.py` |

## Good to know

- Flying snow, cords and cloth are shaped per frame by Python. An exported `.blend` shows them in their starting state. Snowfall,
  fog and moving clouds exist only in finishing.
- Final frames render at 1280 x 720 and are enlarged to 1920 x 1080 to keep CPU time practical. Change `render_size` in the config
  when a graphics card is available.
- An optional `hold` stage can replace the final seconds with one still. It is off, because the arrow in frame still moves with
  his breath.
