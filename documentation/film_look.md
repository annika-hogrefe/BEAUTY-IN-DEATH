# Film look

The aim is photographic realism: dark, cold and grounded, as if real medieval events had been filmed. All values live in
`project_config.json`. Every entry has `enabled` and an amount, so each effect can be switched off or tuned by itself.

## 1. `film_look`: Blender compositor

Built by `src/rendering/film_look.py` as one node group, **Film Look**, with a switch and a slider for each effect. In an
exported `.blend`, open the compositor and select the node *FILM LOOK CONTROLS*. The preview and the final film pass through the
same node group.

| Effect | Setting | Purpose |
|---|---|---|
| Lens distortion | 0.012 | Slight curvature of a real lens |
| Chromatic aberration | 0.0035 | Barely visible colour fringe at the edges |
| Bloom | 0.10, above 0.9 | Bright clouds and snow bleed a little |
| Vignette | 0.34 | Falls off smoothly and equally towards all four edges, slightly more in the corners |
| Exposure | -0.95 stops | Overcast, not bright |
| Colour | saturation 0.74 | Cool shadows, slightly warm highlights |
| Contrast | 1.38, toe 0.018 | Deep blacks. The toe keeps detail in dark armour |
| Film grain | 0.028 | Fine, moving, mostly in the mid-tones |

Highlight roll-off comes from Blender's AgX view transform.

## 2. `atmosphere`: placed in depth around him

| Effect | Setting | Purpose |
|---|---|---|
| Ground fog | 1.0 | Drifts over the slope, thicker with distance |
| Battle smoke | 0.65 | Thin, torn veils that clear before the last view |
| Snowfall | 1.0 | Real 3D flakes with motion streaks |
| Ash | 1.0 | A few dark flecks among the snow |
| Breath vapour | 1.0 | Follows his breathing |
| Aerial haze | 1.0 | Between him and the mountains, by true distance and height |
| Drifting snow | 1.0 | Loose snow streaming over the ground with the wind |
| Snowstorm | 1.0 | The flurry during the fall: powder, driven flakes, a few large ones close by |

There are no embers, because there is no fire in this scene.

## 3. `vision`: what his eyes still manage

| Effect | Setting | Purpose |
|---|---|---|
| Peripheral softness | 1.0 | Edges of sight blur as he weakens, and darken a little more around the fall |
| Focus drift | 1.0 | Focus wanders, is lost during the fall and steadies again |
| Disturbance | 1.0 | Short loss of focus and a faint double image after each jolt |

## 4. `camera_realism`

| Effect | Setting | Purpose |
|---|---|---|
| Motion blur | shutter 0.5 (180 degrees); 0.95 until he tips over (`shutter_while_falling`) | True blur of body and arrows; the far view turns with the same shutter |
| Head inertia | 1.0 | The head lags behind the gaze, then settles |
| Micro movement | 1.0 | Tiny irregular movement that fades with his strength |

Impacts are part of the performance in `src/animation/collapse.py`.

## Changing something

Compositor, atmosphere and vision values only need the finishing stage: `python src/main.py preview --stage finish`. Changes to
`camera_realism` need new frames.

`film_look.py` also works in other Blender 5 projects: `import film_look; film_look.apply(bpy.context.scene)`.

`python tests/check_film_look.py` confirms that each effect works on its own and that blacks are not crushed.
