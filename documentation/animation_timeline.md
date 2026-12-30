# Animation timeline

19 seconds at 24 fps, one continuous take.

| Time | Beat | What he sees |
|---|---|---|
| 0-3.0 s | **Walking** | Three uneven steps through untouched snow. He looks down at three arrows in his breastplate, one hand closed around a shaft. |
| 3.0-4.4 s | **Losing balance** | His breath turns short and irregular. He sways, his legs shake, his knees buckle and sink into the snow at 4.40 s. |
| 4.4-4.85 s | **Kneeling** | He sags onto his heels. |
| 4.85-5.54 s | **Toppling** | His weight leaves his knees and he tips to his right, faster and faster. His right hand lets go of the shaft and shoots out; it hits the snow at 5.54 s. |
| 5.54-6.52 s | **Impact** | The arm folds. Hip (5.86 s), shoulder (6.14 s) and helmet (6.34 s) strike the snow, his body rolls onto its back and his left arm drops last. |
| 6.5-8.3 s | **Stillness** | Tilted sky, a ridge, an arrow. He does not move. |
| 8.3-12 s | **Finding the view** | A small, weak movement of the head, then it slowly rolls upright. |
| 8.8-12.8 s | **Last light** | Low sun reaches the slope around him. |
| 12-19 s | **The view** | Arrows against the peaks, pines on both sides, mist, snowfall. His gaze drifts up into the sky. The last breath begins at 15.75 s. |

## Where timing lives

`src/animation/collapse.py` holds the whole performance: steps, moments of contact, weight, lean, gaze, breaths and light. Hand
poses are in `src/animation/body.py`. Camera, snow, blood, cords, breath vapour and most sounds follow from these. Heartbeat,
wind and a few armour sounds have their own times in `src/audio/soundscape.py`.
