# Technical notes

## Pipeline

`src/main.py` runs each stage in its own process, because Blender does not reliably return memory between large scenes.

| Stage | Module | Result |
|---|---|---|
| terrain | `scene/terrain.py` | Heightfield from uplift versus river erosion |
| sky | `scene/sky.py` | 360-degree HDR sky with ray-marched clouds |
| landscape | `scene/environment.py` | Panorama of snow, rock, ice and several hundred thousand pines (Cycles) |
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
- **Sinking.** Each leg folds in its own time. The right knee carries him alone until the left one lands.
- **Lying down.** From `TOPPLE` on, his hips slide off his heels, one arm props him and folds, and hip, shoulder and helmet settle in
  turn. The camera only rides along: lying on his back is where the body ends up, not a new camera position.
- **Fingers** close joint by joint and stop where they would touch the breastplate or a shaft.
- **Contacts** pass on only a small, damped give. Deep snow takes most of it.
- `tests/check_body.py` measures clipping of both arms against chest, shafts and legs, and checks sliding feet, bone lengths, neck bend and speed.
  It also fails if the collapse becomes violent: limits for head speed, turn, jolt and hand speed are at its end.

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
- Near snow is real geometry and melts into the panorama between about 9 and 17 m, softened by depth-aware ground fog.

## Good to know

- Flying snow, cords and cloth are shaped per frame by Python. An exported `.blend` shows them in their starting state. Snowfall,
  fog and moving clouds exist only in finishing.
- Final frames render at 1280 x 720 and are enlarged to 1920 x 1080 to keep CPU time practical. Change `render_size` in the config
  when a graphics card is available.
- An optional `hold` stage can replace the final seconds with one still. It is off, because the arrow in frame still moves with
  his breath.
