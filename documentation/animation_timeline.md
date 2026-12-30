# Animation timeline

19.5 seconds at 24 fps, one continuous take.

The knight does not perform a fall. He runs out of strength while trying to stay upright, and lies down more than he crashes.

| Time | Beat | What happens |
|---|---|---|
| 0-2.5 s | **Walking** | Two halting steps. He looks down at three arrows in his breastplate, one hand resting on a shaft. |
| 2.5-4.2 s | **Losing balance** | He sways further each time. At 3.1 s his left knee gives, he catches it, and saves himself with one short step. |
| 4.2-5.8 s | **Sinking** | His legs fold unevenly: a little, a brief hold, then further. The right knee reaches the snow at 5.2 s, the left at 5.8 s. |
| 5.8-6.9 s | **Kneeling** | He settles back onto his heels, head hanging. His hand slips off the shaft onto his thigh. |
| 6.9-7.9 s | **Listing** | His weight drifts to his right. The hand finds the snow close beside him. |
| 7.9-8.6 s | **Propped** | The arm holds him, trembling, and slowly folds. His hip slides off his heels into the snow. |
| 8.6-10 s | **Lying down** | He rolls back over the arm. Shoulder (9.4 s) and helmet (9.8 s) sink into the snow. |
| 10-14 s | **Finding the view** | Tilted sky. A weak movement of the head, then it slowly rolls upright towards the peaks. |
| 10.8-14.4 s | **Last light** | Low sun reaches the slope around him. |
| 14-19.5 s | **The view** | Arrows against the peaks, pines on both sides, mist, snowfall. The last breath begins at 16.55 s; then he is still. |

## Where timing lives

`src/animation/collapse.py` holds what he *tries* to do: steps, moments of contact, weight, lean, gaze, breaths and light.
`src/animation/strength.py` turns that into what his failing body *does*: joints follow late and weakly, carry past their mark, and
his balance is a simulated, delayed struggle against tipping over. Hand poses are in `src/animation/body.py`. Camera, snow, blood,
cords, breath vapour and most sounds follow from these. Wind and a few armour sounds have their own times in
`src/audio/soundscape.py`.

## Limits that keep it believable

`tests/check_body.py` fails if his head sinks faster than 1 m/s, turns faster than 110 degrees per second or is jolted by more than
0.6 g, or if a hand moves faster than 1.2 m/s.
