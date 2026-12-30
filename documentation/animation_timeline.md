# Animation timeline

One continuous take at 24 fps. The clock runs from 0 to 19.5 seconds, but the film opens at 0.7 s (`start_seconds` in
`project_config.json`), so it lasts 18.8 seconds. The stretch before that only gives him momentum. All times below are on that clock.

He does not perform a fall and he does not lie down carefully. His legs stop holding him, and from then on weight decides.

| Time | Beat | What happens |
|---|---|---|
| 0.7-2.4 s | **Looking down** | Two long, uneven steps (landing at 1.10 and 2.12 s); his knees give under each one and the second foot crosses in front of the first. Three arrows in his breastplate, one snapped off, his hand beside it. |
| 2.4-4.2 s | **Trying to stay up** | He lifts his head for something to steady himself by. A quick step thrown out to the right (2.86 s) buckles deeply; he sways back the other way and saves himself with one more (3.72 s). |
| 4.6-5.4 s | **The legs fail** | His head drops. He holds for a moment, then goes down all at once: the right knee hits the snow at 5.17 s, the left at 5.31 s, with a dull thud and a burst of snow. The torso follows and folds. |
| 5.4-6.1 s | **Tipping** | No pause on his knees: he slides off his heels to the right. The right hand reaches for the snow (5.92 s) and does not hold him. The left only lags behind. |
| 6.1-7.1 s | **Down** | Hip 6.08 s, shoulder 6.66 s, helmet 6.98 s, left hand 7.06 s. He rolls onto his back. |
| 7.1-9 s | **Disorientation** | Limbs settle, snow hangs in the air, sight is blurred and briefly doubled. |
| 9-13 s | **The view returns** | The flurry lets go. His head slowly rolls upright and the mountains come out of the haze. Low sun reaches the slope and sends beams across the valley. |
| 13-19.5 s | **Stillness** | The haze parts over the frozen lake, which mirrors the peaks. Thin snowfall. The last breath begins at 16.45 s. |

## Wind, haze and sight

| | Before | During the fall | After |
|---|---|---|---|
| Wind (`animation/weather.py`) | breeze, one short gust at 2.3 s | rises from 4.6 s, strongest 6.1-7 s | falls away until about 11 s |
| Air | haze over the far view | drifting powder hides the mountains | clears slowly until the end |
| Sight (`animation/vision.py`) | clear, edges soften from 3 s | focus lost at each contact | steadies; focus still drifts now and then |

## Where timing lives

`src/animation/collapse.py` holds the performance: steps, moments of contact, weight, lean, gaze, breaths and light.
`src/animation/strength.py` turns it into movement. While he can still act, joints follow late and weakly. After `FAIL`, pelvis and
torso speed up until the snow stops them, and the head is a weight on a passive neck: `LIMP` says how far it merely hangs.
Hand poses are in `src/animation/body.py`. Camera, snow, blood, cords, breath vapour and sound follow from these.

## Limits that keep it believable

`tests/check_body.py` measures his centre of mass, head and hands. It fails if the fall is too gentle to be a falling body as well as
if it is too violent: his weight must sink at 0.8-1.9 m/s, his head must be jolted by 0.5-1.8 g, and while he goes down his gaze may
not stray more than 50 degrees from his own chest. It also fails if a hand passes through an arrow, the armour or a leg.
