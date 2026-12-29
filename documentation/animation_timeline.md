# Animation timeline

Target length: 20 to 25 seconds at 24 fps, one continuous take.

## Intended sequence

Timings are a starting point, to be settled in the next preview.

| Time (approx.) | Beat | What he sees and feels |
|---|---|---|
| 0-4 s | **The arrows** | Upright, looking down. Three arrows in his chest. A trembling hand tries to touch the wounds. Heavy breath. |
| 4-6 s | **Losing balance** | The hand weakens. He sways. His knees buckle and his legs come into the lower frame. |
| 6-8.5 s | **The collapse** | The body falls, weak and uncontrolled. One arm reaches out to catch himself. The view drops with his head. |
| 8.5-10 s | **Impact** | He hits the snow. Snow is thrown up and displaced. The view jolts, then settles. |
| 10-12 s | **Stillness** | He lies where he fell, trying to breathe. |
| 12-16 s | **Lifting his head** | A small, weak movement towards the sky. A tilted horizon slowly levels. |
| 16-22 s | **The last view** | Mountains, frozen lake, warm light. Breaths grow faint and far apart. The movement fades to stillness. |

Camera, head, arms and legs must all take part in the same physical movement. The camera never moves on its own.

## Currently in the code

An earlier 21-second version **without a collapse**. He is already lying back against the snow in the first frame.

| Time | What happens |
|---|---|
| 0-6 s | Looks down at the arrows, hand resting on his chest |
| 6-8 s | Hand slides off into the snow |
| 8-14.5 s | Gaze moves off the body and rises; horizon tilts and levels |
| 14.5-21 s | Final view; ten breaths in all, the last beginning at 18.1 s |

## Where timing lives

- Gaze: table `K` in `src/animation/camera.py`
- Breaths: table `BREATHS` in `src/animation/breathing.py` (picture and sound)
- Hand: `hand_poses` in `src/animation/body.py`
- Heartbeat, wind and armour sounds: `src/audio/soundscape.py`
- Total length: `duration_seconds` in `project_config.json`. The tables hold fixed times, so a new length also needs new
  key times.
