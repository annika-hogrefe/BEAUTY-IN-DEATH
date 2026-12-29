# Animation timeline

24 seconds at 24 fps, one continuous take.

| Time | Beat | What he sees |
|---|---|---|
| 0-4.7 s | **The arrows** | Upright, looking down. Three shafts in his chest, a trembling hand closed around one, a little blood in untouched snow (he came from behind). |
| 4.7-5.3 s | **Losing balance** | The hand lets go. One stumbling step. |
| 5.3-6.3 s | **The knees give way** | His legs fold into view, shaking. The left hand grips his thigh. |
| 6.3-6.9 s | **The fall** | He drops backwards to his right. He lands sitting at 6.78 s; the reaching hand strikes the snow at 6.86 s. |
| 6.9-7.7 s | **Collapse** | The arm gives way. Shoulder at 7.52 s, head jolt at 7.66 s. Snow flies, the horizon tilts. |
| 7.7-12 s | **Stillness** | He looks at his body and the arrows, and fights for breath. |
| 12-16 s | **Lifting his gaze** | A weak movement. The tilted horizon slowly levels. |
| 13.4-17.3 s | **Last light** | Low sun reaches the slope around him. |
| 16-24 s | **The last view** | Mountains, frozen lake, drifting fog. The last breath begins at 20.4 s. |

## Where timing lives

`src/animation/collapse.py` holds the whole performance: contact times, weight, lean, gaze, feet, breaths and light. Hand
poses are in `src/animation/body.py`. Camera, snow, cords, breath vapour and most sounds follow from these. Heartbeat, wind
and a few armour sounds have their own times in `src/audio/soundscape.py`.
