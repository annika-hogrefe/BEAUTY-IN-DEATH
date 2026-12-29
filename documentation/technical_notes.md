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
| frames | `character/`, `animation/`, `scene/snow_bed.py` | First-person frames (Cycles) |
| hold | same scene | One wide, high-quality still for the final view (final quality only) |
| finish | `rendering/finishing.py` | Motion blur, snowfall, vapour, grade, encode |

Dependencies run one way: `utils` -> `scene/layout`, `animation/breathing` -> everything else. There are no circular imports.

## Coordinates

Metres. +Y is the final view and +X is right. In the knight scene the eye starts at the origin. In the landscape scene it
is at 450 m altitude. The body faces 38 degrees left of the final view.

## Camera

- 75-degree vertical field of view in portrait, about 47 degrees horizontal.
- `cam_matrix(t)` in `animation/camera.py` gives the head's orientation and offset. Snowfall, vapour and motion blur
  use the same function, so they stay locked to the picture.
- Focus pulls from about 0.5 m (arrows) to the far distance.

## Design decisions

- **One panorama for the far view.** The mountains are kilometres away, so small head movements show no parallax. This
  makes a detailed landscape affordable. *A standing-to-lying fall moves the head by more than a metre: harmless for the
  mountains, but the near snow and nearest trees must be checked for parallax.*
- **Near snow is real geometry** in the knight scene and dissolves into the panorama between about 11 and 20 m.
- **Snowfall is not a Blender particle system.** It is a 3D flake simulation projected through the same camera in finishing.
  It is not present in the exported `.blend`.
- **Final hold from one still.** Once the body is out of view, the picture is re-projected from one high-quality image.
  This relies on frame numbers `HOLD_CUT` and `HOLD_FRAME`, which must move when the timing changes.
- **Final frames render at 720 x 1280** and are enlarged to 1080 x 1920, to keep CPU render time practical. Change
  `render_size` in the config when a graphics card is available.

## Character: current state

There is **no skeleton**. Body parts are placed at fixed points and only the torso, arrows and right hand move.

| Segment | Length now |
|---|---|
| Hip to knee | 0.49 m |
| Knee to ankle | 0.49 m |
| Right shoulder to elbow | 0.27 m |
| Throat to hip | 0.53 m |
| Eye to throat | 0.27 m |

## Known problems for the next development phase

| Problem | Cause in the code |
|---|---|
| View feels detached from the body | The camera follows its own table of angles. No neck or spine links it to the torso, and its position moves only by millimetres. |
| Legs look wrong | Hip, knee and ankle are fixed points without a skeleton. Upper and lower leg are equally long, and strong foreshortening makes them look short. |
| Hand passes through the armour | The wrist is placed at a set distance from the chest surface, but fingers curl without any collision check. |
| Arm is not believable | The forearm is rigidly attached to the hand, the upper arm never moves, and there is no IK. |
| No collapse | Never built. The knight starts out already lying back in the snow. |

`src/animation/collapse.py` is deliberately absent until there is a real collapse to put in it. The planned order is:
skeleton, camera attached to the head, arm and leg IK with collision limits, collapse, then a new preview for review.
