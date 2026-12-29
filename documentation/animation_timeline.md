# Animation timeline

24 seconds at 24 fps, one continuous take.

| Time | Beat | What he sees |
|---|---|---|
| 0-5.1 s | **Walking** | Five slow, uneven steps through untouched snow. He looks down at three arrows, one hand closed around a shaft. Blood falls as he goes. |
| 5.1-6.4 s | **The knees give way** | He sways, his legs shake and fold. Both knees sink into the snow at 6.42 s. |
| 6.4-7.5 s | **Kneeling** | He sags forward over his thighs. |
| 7.5-8.1 s | **Falling forward** | His left hand shoots out and digs into the snow at 7.94 s, the right follows at 8.10 s. |
| 8.1-10.2 s | **On hands and knees** | His head hangs. Between his arms: buried hands, arrows pointing at the snow, blood. |
| 10.2-15 s | **Looking sideways** | He turns his head to the left. The view enters steeply tilted and slowly levels, while he drags his hands closer and pushes himself up. |
| 13.6-17.6 s | **Last light** | Low sun reaches the slope around him. |
| 15-18.6 s | **The view** | Mountains, frozen lake, drifting fog. |
| 18.6-24 s | **Looking up** | His gaze rises to summits and sky. The last breath begins at 20.4 s. |

The movement follows a reference clip supplied by the director. The clip itself is not part of this repository.

## Where timing lives

`src/animation/collapse.py` holds the whole performance: steps, contact times, weight, lean, gaze, breaths and light. Hand
poses are in `src/animation/body.py`. Camera, snow, blood, cords, breath vapour and most sounds follow from these. Heartbeat,
wind and a few armour sounds have their own times in `src/audio/soundscape.py`.
