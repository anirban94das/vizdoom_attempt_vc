# vizdoom_clone_project_vibecoded

A neural network that plays DOOM, trained with reinforcement learning on top of [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) — every single-player training scenario, plus full DOOM / DOOM II game levels.

[![Watch the video: a small neural network playing DOOM](https://img.youtube.com/vi/FZ8zofpBnDg/maxresdefault.jpg)](https://www.youtube.com/watch?v=FZ8zofpBnDg)

*Click the picture to watch the video on YouTube.*

## Approach

The agent is a CNN policy trained with **PPO** (via `stable-baselines3`) directly on preprocessed screen pixels — there is no LLM in the control loop. That was a deliberate choice: ViZDoom makes a decision roughly every 30ms, which is far faster than any local LLM can generate, and a text-only model can't see the screen without adding even more latency. A future phase may add an LLM as a *high-level* planner (issuing directives like `EXPLORE` / `RETREAT` every second or two) sitting on top of this policy, but that only makes sense once the low-level controller already works — so this repo focuses on that first.

## Status

All 12 single-player scenarios and full-game levels are **implemented**; training progress varies per scenario. The saved models on the development machine, next to players with no skill:

| Level | Model | Random | Best single button | Better than simple play? |
|---|---|---|---|---|
| `basic` | 87.8 | -59.8 | -84.1 (ATTACK) | **Yes** |
| `health_gathering` | 2081.8 | 405.9 | 311.2 (MOVE_FORWARD) | **Yes** |
| `health_gathering_supreme` | 1565.0 | 332.4 | 312.5 (MOVE_FORWARD) | **Yes** |
| `defend_the_line` | 19.6 | 7.6 | 10.5 (ATTACK) | **Yes** |
| `deadly_corridor` | 2231.0 | -41.3 | 1006.8 (MOVE_FORWARD) | **Yes** |
| `take_cover` | 1174.0 | 325.4 | 213.4 (MOVE_LEFT) | **Yes** |
| `defend_the_center` | 8.4 | 0.0 | 0.2 (ATTACK) | **Yes** |
| `simpler_basic` | 88.2 | -59.8 | -90.2 (ATTACK) | **Yes** |
| `rocket_basic` | 69.5 | -135.4 | -300.0 (ATTACK) | **Yes** |
| `basic_audio` | 82.5 | -59.8 | -84.1 (ATTACK) | **Yes** |
| `my_way_home` | 0.98 | -0.04 | -0.19 (MOVE_RIGHT) | **Yes** |

These are game scores without bonus rewards, over the same 100 episodes for every player. Numbers elsewhere in this file can differ a little because they come from other episodes: the `health_gathering_supreme` model scored 1664 on one set and 1565 on this one. `python results.py` prints the current table (see Usage). In more detail:

- **Trained and performing well:** `basic` (single room, one monster) and `health_gathering` (nearly always survives to the time limit: 2082 on average over 100 episodes, out of a maximum of 2100). Three 300k-step runs of `health_gathering` scored 2009, 2100 and 2100 over 20 episodes, using three changes together: paying only for medkits, reward normalization and an entropy bonus. The medkit reward hasn't been tested without the other two.
- **Trained, with caveats:**
  - `health_gathering_supreme`: clearly learned, not solved. Starting from the `health_gathering` model, three runs of 600k steps scored 1433, 1664 and 1351 (game score, 100 episodes each; 1442, 1256 and 944 after the first 300k). The 1664 model was picked as the one to keep. For comparison, over 20 episodes: the starting model 659, random actions 325, doing nothing 284. Surviving to the time limit scores about 2100, and even the best model manages that in only 14 of 100 episodes.
  - `defend_the_line`: **now does more than hold down fire.** Three 300k-step runs with an entropy bonus and reward normalization (now this level's defaults) scored 19.43, 17.73 and 19.61 (game score, 100 episodes each) and land about twice as many hits as only pressing ATTACK. With the old settings, all three runs scored 10.58, exactly what only pressing ATTACK gets; random actions get 7.36. The 19.61 model was picked as the one to keep.
  - `deadly_corridor`: **now fights its way down the corridor**, with about 5 kills per episode. Earlier agents never fired: one farmed kill bonuses from monsters killing each other (see Known gotchas), and the next just ran forward, because that paid best. Paying less for running and more for kills fixed it: see "Rewards that make it fight" below.
  - `defend_the_center`: scores 8.4, but only ever turns one way while firing. With extra inputs (`defend_the_center_extra`) it does far better: see "Extra inputs and memory" below. Three runs with an entropy bonus and reward normalization (now the defaults) scored 4.84, 6.51 and 8.40; without them 3.61, 2.88 and 3.79.
  - `take_cover`: survives far longer than random play, but runs differ a lot. With the same two changes (now the defaults): 1232, 589 and 662; without them 369, 240 and 244. The best one is the saved model.
  - `simpler_basic` and `rocket_basic`: solved in 100k steps on all three seeds with an entropy bonus and reward normalization (88.2, 88.2, 88.2 and 69.4, 69.4, 69.5 over 100 episodes). With the old settings, every run scored between -305 and -67. Those two settings are now the default for every level.
  - `basic_audio` (screen and sound): the monster is never drawn, so the agent finds it by ear. Solved by training longer. After 100k steps it only just beat random play; 300k more took the same agent from -13.8 to 84.1 over 100 episodes, with a kill in every one. That's a single run.
- **Extra inputs and memory (2026-12-17):** three runs each from scratch, scored over 100 episodes with the agent always taking its top choice. The best agent on each level is saved as its own level, next to the usual one.

  | Level | Usual agent | With the addition |
  |---|---|---|
  | `defend_the_center_extra` (300k steps) | 4.84, 6.51, 8.40 | **21.1, 23.0, 21.5** |
  | `defend_the_line_extra` (300k steps) | 19.43, 17.73, 19.61 | **30.6, 29.8, 29.1** |
  | `predict_position_extra` (300k steps) | 0.54, 0.53, 0.53 | **0.77, 0.79, 0.72** |
  | `deadly_corridor_extra` (300k steps) | 2016, 1282, 2200 | **2279, 2280, 2264** |
  | `health_gathering_supreme_memory` (600k steps) | 1582 (the saved model) | **1817**, 1771, 1302 |
  | `health_gathering_supreme_extra` (600k steps, 2026-12-18) | 1582 (the saved model) | **1924**, 1808, 1841 |
  | `health_gathering_supreme_extra_memory` (600k steps, 2026-12-18) | 1582 (the saved model) | 1536, **1865**, 1825 |

  The extra inputs won on all five levels where they were compared. On the first four, every run beat every usual agent; on `health_gathering_supreme`, one run with a memory added (1536) scored below the saved model (1582). In the corridor the agents now average 6 kills per episode on all three runs, and `predict_position` kills its monster in about 8 of 10 episodes instead of 6. These agents do get help: enemies and items are marked for them. Memory is promising but not proven: one of the three runs did worse. On `health_gathering_supreme`, extra inputs did better than memory on average (1858 against 1630), and adding a memory to them was steadier when the agent keeps its random choices (1712, 1688, 1734 against 1566, 1729, 1467) but no better on top choices. None of them is solved yet: surviving to the time limit scores about 2100.
- **Tried, no saved model of the usual agent:** `predict_position` kills its monster in about 58 of 100 episodes with either setup (300k steps, three runs each; score about 0.5; random play 11 of 100, score 0.04).
- **Solved with a person's help:** `my_way_home`, by copying a person first, then training with a small exploration bonus (random play -0.03; the person scored 0.97 over 41 rounds). Scores over 100 episodes:

  | Agent | Always its top choice | With its random choices |
  |---|---|---|
  | Best of six runs without a memory, exploration bonus 1.0 | 0.58 | 0.00 |
  | Three runs with a memory, exploration bonus 1.0 | -0.20, **0.68**, -0.15 | -0.04, -0.09, -0.13 |
  | Three agents that only copied a person, no training yet | -0.05, 0.64, 0.51 | 0.44, 0.50, 0.52 |
  | The same three after 300k steps, exploration bonus 1.0 | 0.48, -0.15, 0.47 | 0.08, -0.13, 0.02 |
  | **The same three after 300k steps, exploration bonus 0.01 (now the default)** | **0.98, 0.96, 0.97** | **0.98, 0.98, 0.97** |
  | Five runs from scratch, exploration bonus 0.01 | 0.87, 0.58, -0.17, 0.80, -0.11 | 0.94, 0.52, -0.09, 0.88, -0.07 |
  | Five runs from scratch with a memory, exploration bonus 0.01 | 0.49, -0.14, -0.14, 0.58, -0.17 | 0.84, -0.09, 0.86, 0.92, -0.13 |

  So the small bonus can work without a person, but only on some seeds, and a memory doesn't clearly help here. Training the four weakest of those runs for three times as long (900k steps) helped two of them, to 0.83 sampled (0.09 greedy) and 0.53 greedy (0.13 sampled); the other two stayed at 0.16 or below.
- **One agent for all 11 screen levels (2026-12-20):** one run of 3.3M steps. It comes close to the one-level agents on most levels, but is clearly weaker on `take_cover` (538 against 1174) and `health_gathering_supreme` (1113 against 1924). It also does a little worse on `my_way_home` (0.78 against 0.98) and `predict_position` (0.63 against 0.79). The full table is in the Usage section.
- **Full DOOM / DOOM II levels: not solved.** From its real start, `doom_E1M1` has one run, stopped at about 50k of 500k steps and not scored. Learning it backwards from the exit works up to the room before the exit room. Starting further back made the agents forget how to finish: stage 3 finished 4, 15 and 32 of 100 episodes, and stage 4 (2026-12-20, one run) none. See item 5 under "Future enhancements".

Full levels cover any map (`E1M1`..`E4M9`, `MAP01`..`MAP32`) at any skill via `train.py doom_<MAP>`. They work out of the box with the Freedoom WADs bundled with `vizdoom`, and use a real `doom.wad`/`doom2.wad` if you own the games and put one in `wads/` (see `wads/README.md`).

`python watch_all.py --list` shows which levels currently have a model. The scores above are for models on the development machine: `models/latest/` isn't in git, so a fresh clone has nothing to watch until you train a level or import a model. No models are in git at all: share one with `export_model.py`.

### Reward shaping

Most scenario `.cfg`s score only a sliver of what good play looks like (deadly_corridor: distance + death penalty; full game levels: literally just reaching the exit). Opt-in settings (`envs/reward_shaping.py`) add denser signal on top of any scenario's built-in reward; each level's entry in `levels.py` turns on the ones that match its objective:

| Bonus | What it rewards | Example defaults |
|---|---|---|
| `kill_reward_bonus` | Each kill the agent caused: a `KILLCOUNT` increment within ~1 s of the agent dealing damage (monster infighting doesn't count) | 20 (combat scenarios), 50 (`deadly_corridor`), 100 (`predict_position` — one shot/episode) |
| `hit_reward_bonus` | Each `HITCOUNT` increment (landing a shot, not just a kill) | 5, or 25 for `predict_position` |
| `exploration_bonus_per_cell` | First visit to each discretized position cell per episode | 1.0 (`deadly_corridor`, full levels), 0.01 (`my_way_home`) |
| `weapon_pickup_bonus` | First acquisition of each `WEAPON0`–`9` slot per episode | 15 (`deadly_corridor`, full levels) |
| `damage_dealt_bonus` | Each `DAMAGECOUNT` point (distinguishes solid hits from grazes) | off by default everywhere |
| `damage_taken_penalty` | Each `DAMAGE_TAKEN` point (subtracted) | 0.5 (`take_cover`) |
| `health_change_bonus` | Net `HEALTH` delta per step (medkits +, damage -) | 1.0 (full levels) |
| `armor_change_bonus` | Net `ARMOR` delta per step | 0.5 (full levels) |
| `health_pickup_bonus` | Each time health goes up (a medkit), whatever the amount; never negative | 1.0 (`health_gathering`, `health_gathering_supreme`) |
| `game_reward_scale` | (knob, not a bonus) multiplies the game's own reward; 0 leaves only the bonuses | 1; 0.1 for `deadly_corridor`, so fighting pays better than running past; 0 for `health_gathering` and `health_gathering_supreme`: pay for staying alive taught the first one to stand still |
| `exploration_cell_size` | (knob, not a bonus) size of an exploration grid cell in map units | 32 ≈ one Doom grid tile |

Scenarios with sufficient built-in reward (`basic` and its variants) leave everything off. Every level accepts the same override flags (`--kill-reward-bonus`, `--hit-reward-bonus`, `--exploration-bonus-per-cell`, `--exploration-cell-size`, `--weapon-pickup-bonus`, `--damage-dealt-bonus`, `--damage-taken-penalty`, `--health-change-bonus`, `--armor-change-bonus`, `--health-pickup-bonus`, `--game-reward-scale`), plus PPO stability guards `--ent-coef` / `--target-kl`, `--no-warm-start` (see Auto-resume), `--normalize-reward` (on by default, `--no-normalize-reward` turns it off: scales rewards to a steady size for PPO while reported scores stay raw; a resumed model keeps whatever it was trained with), and `--seed N` to make a fresh run repeatable (blank/omitted = random; also a **Seed** field in the desktop launcher). Two runs with the same seed track each other closely but not bit-for-bit (GPU + 12 parallel game processes), and a resumed run starts a new random stream. The seed is recorded on each line of `logs/training_history.jsonl`.

### Policy architecture

To see the network at work while it plays, use `watch.py --network` or `--brain` (see Usage). `train_ui.py`'s **Visualize Model** button renders the selected scenario's actual saved `CnnPolicy` actor branch (not a diagram of the code) via `visualtorch` — NatureCNN feature extractor feeding into PPO's action head, output written to the gitignored `viz_renders/`. The action count varies per scenario (4 for `basic`, 8 for `deadly_corridor`, 20 for full levels); the CNN trunk is the same. (`basic_audio` is the one exception to the pure-CNN setup — its policy is SB3's `MultiInputPolicy` over a screen+audio dict.)

### What the agent sees

Every 4 game tics (about 9 times a second) the agent gets a small grey picture and picks one action. The game draws 160x120 in colour; that's turned to greyscale and shrunk to 84x84. It sees the last 4 of these pictures at once, about a third of a second, so it can tell which way things move.

| Level name | What the agent gets | Network |
|---|---|---|
| `<level>` (the usual agent) | The last 4 pictures | `CnnPolicy` |
| `<level>_extra` | The same, plus a matching picture that marks enemies and their fireballs (bright) and things to pick up (half bright), and 13 numbers: health, armor, ammo and which weapon is out | `MultiInputPolicy` |
| `<level>_memory` | The last 4 pictures, plus its own memory: 256 numbers it carries from step to step and loses when the episode ends | `CnnLstmPolicy` |
| `<level>_extra_memory` | Both additions | `MultiInputLstmPolicy` |
| `basic_audio` | Only the newest picture, plus the sound since its last action | `MultiInputPolicy` |

It never gets its position on the map, the score, or the large picture you see when watching. Bonus rewards do use things it can't see, such as which parts of the map it has visited, but only to score it during training.

### What the CNN sees

Images of which parts of the screen an agent's decision depends on. They use the techniques from Zeiler & Fergus (2014) and Simonyan et al. (2013), described in [`VISUALIZING_WHAT_THE_CNN_SEES.md`](VISUALIZING_WHAT_THE_CNN_SEES.md). For each one, the **agent itself played** the level up to that frame, so it's a situation the agent actually reaches.

**Every button in one picture** (`deadly_corridor`): a chaingun gunner stands on the left. Each spot is covered in turn with a grey patch, and its colour shows **which button the agent then presses**. The labels name the colours.

<img src="docs/cnn_vision/deadly_corridor/actions.png" width="720">

| Colour | Button | Nothing hidden | Highest with a spot hidden |
|---|---|---|---|
| Blue | TURN_LEFT (towards the gunner) | 0.47 | 1.00 |
| Purple | MOVE_LEFT | 0.34 | 0.70 |
| Green | MOVE_FORWARD | 0.15 | 0.76 |
| Yellow | TURN_RIGHT | 0.02 | 1.00 |
| Red | ATTACK | 0.01 | 1.00 |

Across the middle, the colours run blue, red, yellow: patch on the left, turn left; in the center, fire; on the right, turn right. This agent takes the patch itself for an enemy (see `deadly_corridor` below), so those colours show how it aims, not what it was looking at. Covering the gunner doesn't make it lose him either: TURN_LEFT rises to 0.94.

How to read the other pictures:
- **Occlusion sensitivity:** a grey 12×12 patch is slid across the frame, and each panel shows how much one action's probability drops when that spot is hidden. **Red = hiding this spot lowers that action's probability**, i.e. the decision depends on it. **Blue = covering this spot makes that action more likely.** All buttons share one scale, from -1 to 1, so a pale spot is a small effect and a plain grey panel means nothing you hide changes that button. The last panel does the same for the reward the agent expects, on its own scale.
- **Saliency:** the gradient of the chosen action's probability with respect to each pixel. Bright pixels are the ones where a small change would move the decision most.

**basic** — the monster is right of center and the agent moves right (P=0.999). Hiding the monster, or the stretch of back wall to its left, is what removes that choice: it's lining up its shot from where the monster stands.

<img src="docs/cnn_vision/basic/occlusion.png" width="720">

**simpler_basic** — the monster is near the right wall and the agent moves right (P=0.999). Only the monster matters: hide it and MOVE_RIGHT falls to 0.48, about level with MOVE_LEFT (0.46), as if the agent no longer knew which way to go.

<img src="docs/cnn_vision/simpler_basic/occlusion.png" width="720">

**rocket_basic** — the agent has already fired, and its rocket is about to reach the monster straight ahead. No action stands out (ATTACK 0.31, MOVE_RIGHT 0.29, NOOP 0.25, MOVE_LEFT 0.15). Hide the rocket and the monster behind it and it picks MOVE_RIGHT instead (up to 0.78).

<img src="docs/cnn_vision/rocket_basic/occlusion.png" width="720">

**defend_the_line** — enemies stand in a row at the far end and the agent fires (ATTACK, P=0.81). The decision leans on the strip around and just above the enemies: hiding the most important spot drops ATTACK to 0.53, so no single spot settles it.

<img src="docs/cnn_vision/defend_the_line/occlusion.png" width="720">
<img src="docs/cnn_vision/defend_the_line/saliency_action.png" width="480">

**deadly_corridor** — a small bright figure, most likely an enemy, is straight ahead down the corridor, and the agent fires (ATTACK, P=0.74). The saliency map is brightest right around it.

<img src="docs/cnn_vision/deadly_corridor/occlusion.png" width="720">
<img src="docs/cnn_vision/deadly_corridor/saliency_action.png" width="480">

The grey patch does more than hide things here: the agent seems to **treat it like an enemy and aim at it**. Strong blue means that putting the patch there makes the action much more likely:

| Patch at eye level | What the agent then picks | Probability without the patch | With it |
|---|---|---|---|
| Left of center | TURN_LEFT | 0.00 | 0.98 |
| Center | ATTACK | 0.74 | 1.00 |
| Right of center | TURN_RIGHT | 0.02 | 1.00 |

The same thing happened in all five frames tested (after 8, 20, 35, 50 and 70 steps), with probabilities of 0.98 or more each time. So this agent turns towards things and shoots when they're in the middle. It also shows that a plain grey block can fool it. The `defend_the_line` agent doesn't show this pattern, but the `health_gathering_supreme` one below steers towards the patch too.

**defend_the_center** — a small dark figure, most likely an enemy, is just above the gun, and the agent fires (ATTACK, P=0.91). Hide that spot and ATTACK drops to 0.00 while TURN_LEFT rises to 0.99: with nothing to shoot at, it goes back to turning, always the same way.

<img src="docs/cnn_vision/defend_the_center/occlusion.png" width="720">

**my_way_home** — the agent faces a passage and walks into it (MOVE_FORWARD, P=0.98). Hide the floor at the far end of the passage and it turns right instead (P=0.99), so it seems to look for open floor to walk on. This is the first of the three agents that copied a person and then practised (see Status).

<img src="docs/cnn_vision/my_way_home/occlusion.png" width="720">

**health_gathering** — a medkit is almost straight ahead and the agent walks towards it (MOVE_FORWARD, P=0.96). Surprisingly, hiding the medkit itself changes little (0.91 or more). The top edge of the wall matters most: hiding part of it drops MOVE_FORWARD to 0.36. This is one frame, so it doesn't show that the agent ignores medkits.

<img src="docs/cnn_vision/health_gathering/occlusion.png" width="720">

**health_gathering_supreme** — a medkit is close by, just left of center, and the agent turns left (TURN_LEFT, P=0.92). Hiding the whole medkit changes nothing (still 0.92). The big red area on the wall is misleading: the agent **steers towards the grey patch itself**. At eye level, a patch left of center makes it turn left (0.99), one in the center makes it walk forward (0.91), and one right of center makes it turn right (1.00). A darker patch in those same three places leaves it turning left (0.79 or more). This is one frame, so it doesn't show that the agent ignores medkits.

<img src="docs/cnn_vision/health_gathering_supreme/occlusion.png" width="720">

**take_cover** — a bright spot, most likely a fireball, is at the right edge, and the agent moves left (P=0.69). The decision depends on the strip of floor to its left: cover that and it goes right instead (P=0.71).

<img src="docs/cnn_vision/take_cover/occlusion.png" width="720">

**deadly_corridor before the fix (an earlier, collapsed model)** — two enemies stand right in front of it, and the agent picks MOVE_FORWARD (P=0.997). ATTACK stays at 0.00 wherever the patch goes, so nothing on screen makes it shoot. The only thing that changes its mind is a patch to the right of center, which makes it turn right (up to 0.99). That's the reward hack described under Known gotchas, as a picture. (This is a model with about 2.06M training steps, from before 2026-12-11.)

<img src="docs/cnn_vision/deadly_corridor_collapsed/occlusion.png" width="720">
<img src="docs/cnn_vision/deadly_corridor_collapsed/saliency_action.png" width="480">

Each `docs/cnn_vision/<level>/` folder also holds a layer-3 deconvnet reconstruction (`deconv_layer2_ch*.png`). It shows which input pixels drive that layer's most active feature map.

To make new images from the models you have now, run `visualize_cnn_vision.py` from the repo root. This overwrites the images above, so update their captions too:

```powershell
python visualize_cnn_vision.py --scenario basic --warmup-steps 4
python visualize_cnn_vision.py --scenario simpler_basic --warmup-steps 4
python visualize_cnn_vision.py --scenario rocket_basic --warmup-steps 4
python visualize_cnn_vision.py --scenario defend_the_line --warmup-steps 30
python visualize_cnn_vision.py --scenario deadly_corridor --warmup-steps 20
python visualize_cnn_vision.py --scenario deadly_corridor --technique actions --warmup-steps 56 --seed 1
python visualize_cnn_vision.py --scenario defend_the_center --warmup-steps 40
python visualize_cnn_vision.py --scenario health_gathering --warmup-steps 60
python visualize_cnn_vision.py --scenario health_gathering_supreme --warmup-steps 60
python visualize_cnn_vision.py --scenario take_cover --warmup-steps 40
python visualize_cnn_vision.py --scenario my_way_home --warmup-steps 10
```

It writes to `docs/cnn_vision/<scenario>/` and prints which action the agent picks on that frame.
- **`--scenario`** takes any scenario key (`basic`, `defend_the_line`, `health_gathering`, ..., or `doom_<MAP>`), the same keys as `export_model.py`.
- **`--model`** uses another model file instead of the level's one in `models/latest/`.
- **`--technique actions`** makes the one-picture map of every button (`actions.png`). It isn't made by default.
- **`--warmup-steps`** sets how many steps the agent plays before the frame is captured.
- **Reproducibility:** with the same `--seed` (default 0) and the same model, a re-run gives the same frame. A newer model checkpoint plays differently, so it captures a different frame. Checked on 2026-12-20: the images above were made from the models saved on the development machine. The collapsed one comes from `models/backups/kept_from_git/ppo_deadly_corridor_shaped.zip`, passed with `--model`, `--warmup-steps 34` and its own `--out-dir`.

This works for the usual agent only: the script refuses `basic_audio` and any level with `_extra` or `_memory`, because their decisions depend on more than these pictures.

The techniques are implemented in `visualize_cnn_diagnostics.py`. `visualize_cnn_vision.py` adds the DOOM-specific parts on top: finding the scenario's model, letting the agent play to the frame, and naming the buttons. No extra setup is needed beyond `requirements.txt`.

## Research papers implemented here

New to these ideas? [`docs/reading_guide.html`](docs/reading_guide.html) explains each technique in plain words and says what to read first. It shows every level as you see it next to what the agent sees, follows one picture through the network, and tests which neurons shoot and which move. GitHub shows it as code, so open it from your copy of the project (it needs the pictures in `docs/`).

**Written in this repo:**

| Paper | What we use from it | Where |
|---|---|---|
| Zeiler & Fergus 2014, [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901) | Two ways to picture what a network responds to: occlusion sensitivity and the deconvnet | `visualize_cnn_diagnostics.py` |
| Simonyan, Vedaldi & Zisserman 2013, [Deep Inside Convolutional Networks](https://arxiv.org/abs/1312.6034) | Saliency maps: which pixels would change the decision most | `visualize_cnn_diagnostics.py` |
| Springenberg et al. 2014, [Striving for Simplicity: The All Convolutional Net](https://arxiv.org/abs/1412.6806) | Guided backpropagation, a cleaner-looking saliency map (`--technique guided`) | `visualize_cnn_diagnostics.py` |
| Pomerleau 1988, [ALVINN: An Autonomous Land Vehicle in a Neural Network](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html) | The idea of learning by copying a person (behavior cloning), not its network | `copy_human.py` |
| Pardo et al. 2018, [Time Limits in Reinforcement Learning](https://arxiv.org/abs/1712.00378) | Running out of time isn't treated as dying. Our part reports timeouts correctly; Stable-Baselines3 does the rest | `TimeoutAsTruncation` in `envs/common.py` |

**Used through a library** (Stable-Baselines3 and sb3-contrib contain the code; we choose the settings):

| Paper | What we use from it | Where |
|---|---|---|
| Schulman et al. 2017, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | PPO, the algorithm that trains every agent, with settings based on its Atari experiments | `train_common.py` |
| Schulman et al. 2015, [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) | How PPO judges whether an action turned out better than expected | PPO's defaults |
| Mnih et al. 2015, [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236) | The image network (NatureCNN), and the 84x84 grey, 4-picture, act-every-4-frames input. Not its learning algorithm, DQN | `CnnPolicy`, `envs/common.py` |
| Mnih et al. 2016, [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783) | The entropy bonus, which keeps an agent trying different actions. Not its algorithm, A3C | `ent_coef` in `levels.py` |
| Hochreiter & Schmidhuber 1997, [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) | The memory in `_memory` agents | `agent_memory.py` |
| Engstrom et al. 2020, [Implementation Matters in Deep Policy Gradients](https://arxiv.org/abs/2005.12729) | Reward scaling, one of the PPO details it studies | `reward_norm.py` |
| Kingma & Ba 2014, [Adam](https://arxiv.org/abs/1412.6980) | The optimizer that updates the network | PPO's default, `copy_human.py` |
| Saxe, McClelland & Ganguli 2013, [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120) | Orthogonal starting weights | The policies' default |

**The tools themselves:** Kempka et al. 2016, [ViZDoom](https://arxiv.org/abs/1605.02097), and Raffin et al. 2021, [Stable-Baselines3](https://jmlr.org/papers/v22/20-1364.html).

More papers on looking inside networks are described in [`VISUALIZING_WHAT_THE_CNN_SEES.md`](VISUALIZING_WHAT_THE_CNN_SEES.md), which marks the ones that aren't implemented.

## Setup

Requires a project-local virtual environment (do not use a global Python install for this).

```powershell
# Windows (PowerShell or cmd)
.\setup_env.bat
```
```bash
# Git Bash / WSL / any POSIX shell
./setup_env.sh
```

Both scripts resolve a Python 3.14 interpreter via the `py` launcher, create `.venv`, and `pip install -r requirements.txt` (which pins `torch==2.12.1+cu130` via `--extra-index-url`, plus `vizdoom`, `gymnasium`, `stable-baselines3`, `sb3-contrib`, `tensorboard`, `matplotlib`, and `visualtorch`) — re-runs skip the reinstall if `requirements.txt` hasn't changed since the last successful install. If both scripts break, fall back to manual setup:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Installed and verified on this machine: Python 3.14.6, `vizdoom` 1.3.0, `gymnasium` 1.3.0, `torch` 2.12.1+cu130, `stable-baselines3` 2.9.0, `sb3-contrib` 2.9.0, on an AMD Ryzen 7 5800H (8 cores / 16 threads) with an NVIDIA RTX 3060 (6GB).

## Usage

### Desktop launcher (recommended)

A small Tkinter UI wraps everything below — pick any of the 14 levels, tweak reward-shaping values, and start/stop training or live-watching without touching the terminal:

```powershell
.venv\Scripts\python.exe train_ui.py
```

Beyond Start/Stop Training and Watch Agent:

- **Watch All...** opens a checklist of the levels that have a trained model (all ticked by default; untrained levels are greyed out) and an "Episodes per level" field (default 3). It then plays each level in turn in its own window, printing a one-line score per episode to the log. **Next Level** skips ahead; **Stop Watching** ends the playlist. It only uses the watch slot, so it can run while training.
- **Auto-Train...** trains a checklist of levels back-to-back, one at a time, each with its own default reward shaping.
- **Run Ablation** / **Stop Ablation** (with a "Timesteps per knob-set" field, default 20000) runs `ablation.py`'s default `no_shaping` vs. `scenario_defaults` comparison for the selected level and prints the table to the log. Shares the Start Training / Stop slot — it also spawns `N_ENVS` `SubprocVecEnv` workers, so it can't run alongside a real training run (or another ablation run) from this window. Stop Ablation only enables during an ablation run (the top-row Stop button works for either).
- **Visualize Model** renders the selected level's saved policy architecture as a PNG and shows it inline next to the log.
- **Export Model** saves the selected level's current model to a file of your choosing — a normal SB3 `.zip` with scenario/timestamp/version metadata embedded, still directly loadable with `PPO.load`.
- **Import Model** installs an exported file as the selected level's active model (backing up the one it replaces to `models/backups/`). Importing a model exported from a *different* scenario prompts before forcing, since action/observation spaces can differ.

### Training recap

Every training run that finishes (CLI or via `train_ui.py`) ends with a printed recap: averages over the whole run, then the first ~20 episodes against the last ~20 — reward, kills, credited kills, hits, damage, cells explored, weapons picked up — e.g. (`kills` is the game's raw tally, including monsters killed by other monsters; `credited_kills` counts only kills the agent caused):

```
[recap] ppo_deadly_corridor_shaped - 19400 episodes this run (301056 cumulative timesteps):
  overall averages (this run):
    reward            :   145.34
    ...
  trend (first 20 vs last 20 episodes):
    reward            :   -87.92 ->   219.34
    kills             :     0.10 ->     0.25
    credited_kills    :     0.10 ->     0.00
    hits              :     0.10 ->     0.00
    damage_dealt      :     1.50 ->     0.00
    damage_taken      :   110.70 ->   108.30
    cells_explored    :     3.60 ->    10.90
    weapons_picked_up :     0.00 ->     0.00
```

This real example shows why the recap matters: reward went up while hits fell to zero, so the agent got better at scoring and stopped shooting.

The same numbers are appended as one JSON line to `logs/training_history.jsonl`, so past runs' recaps accumulate over time instead of only being visible in that run's console output. Stats are tracked for every scenario regardless of whether its reward-shaping bonuses are on (`RewardsAndStats` in `envs/reward_shaping.py`).

Every run also gets a second, more trustworthy signal for free: every 50k timesteps, `training_utils.UnshapedEvalCallback` plays 5 deterministic episodes with every reward-shaping bonus forced to 0.0 and logs the result (`eval/mean_reward_unshaped` + per-stat) to TensorBoard and as `"kind": "unshaped_eval"` lines in the same `training_history.jsonl` — unlike `ep_rew_mean`, tweaking a bonus doesn't move this number by itself (though 5 episodes is a small sample). It then replays the same episodes with the agent's random choices left in, as in training, and logs that as `eval/mean_reward_sampled`: if it's much higher, always taking the top choice may be getting the agent stuck. The best-scoring model so far is also kept in `models/best/`; a model only gets there by beating the old best over 20 episodes. See "Reward-shaping ablation" below for what uses it.

### Command line

Train — pick a level by its key. Run from the repo root, never more than one at a time; each run auto-resumes from `models/latest/` (see below):

```powershell
.venv\Scripts\Activate.ps1
python train.py basic
python train.py deadly_corridor --skill 2 --seed 0
```

Levels: `basic`, `simpler_basic`, `rocket_basic`, `basic_audio`, `deadly_corridor`, `defend_the_center`, `defend_the_line`, `health_gathering`, `health_gathering_supreme` (warm-starts from `health_gathering`), `my_way_home`, `predict_position`, `take_cover`.

Full game levels work the same way, with one model per map:

```powershell
python train.py doom_E1M1 --skill 3
python train.py doom_MAP01
```

An agent starting at the beginning of `E1M1` is very unlikely to find the exit by chance, so you can also teach it backwards. Stage 1 starts beside the exit switch. The door stage starts half the time right at the closed door to that room. Stage 2 starts half the time anywhere along the near side of the room before it. Each continues from the agent before it and has its own model. They only work on the bundled Freedoom map:

```powershell
python train.py doom_E1M1_stage1
python train.py doom_E1M1_door
python train.py doom_E1M1_stage2
python train.py doom_E1M1_stage3
python train.py doom_E1M1_stage4
```

Add `_extra` to any level except `basic_audio` to also give the agent markings for enemies and pickups, plus its health, armor, ammo and weapon as numbers. It trains its own separate model. It beat the usual agent on all five levels where the two were compared, and scored about three times as much on `defend_the_center` (see Status):

```powershell
python train.py defend_the_center_extra
python watch.py defend_the_center_extra
```

One agent can also learn all 11 screen levels at once, instead of one agent per level. It gets the extra inputs and the same 9 buttons everywhere, and isn't told which level it's on. By default `defend_the_line` is left out of training, to test it on a level it has never seen.

Trained on all 11 levels (3.3M steps, one run), it nearly matches the one-level agents on most of them. It's clearly weaker on two. Average scores over 100 episodes:

| Level | One agent for all | Best one-level agent | Random |
|---|---|---|---|
| `deadly_corridor` | 2279 | 2280 | -41 |
| `defend_the_center` | 20.7 | 23.0 | 0.0 |
| `defend_the_line` | 29.0 | 30.6 | 7.6 |
| `predict_position` | 0.63 | 0.79 | 0.04 |
| `my_way_home` | 0.78 | 0.98 | -0.04 |
| `health_gathering` | 2024 | 2082 | 406 |
| `health_gathering_supreme` | 1113 | 1924 | 332 |
| `take_cover` | 538 | 1174 | 325 |
| `basic` | 88.1 | 87.8 | -59.8 |
| `simpler_basic` | 88.2 | 88.2 | -59.8 |
| `rocket_basic` | 69.4 | 69.5 | -135.4 |

Some of the one-level scores come from different episodes, so ignore small gaps. It doesn't carry over to new levels yet: a second agent that never trained on `defend_the_line` scored 10.6 there, the same as only holding down fire.

`train` continues from `models/latest/ppo_all_levels.zip` if that file exists. To start fresh, give it a new file with `--model`:

```powershell
python all_levels.py train --seed 0 --model models/latest/my_all_levels.zip  # a fresh agent
python all_levels.py score                   # the saved agent: 100 episodes per level, next to the one-level agents
python all_levels.py watch defend_the_line
```

Add `_memory` to any level for an agent that remembers: an LSTM carries what it saw from step to step, for as long as the episode lasts (the usual agent only sees its last four frames). It also trains its own separate model, starting from scratch. It's meant for levels where the agent has to remember where it has been, like `my_way_home`. It shows no clear gain there, but looks promising on `health_gathering_supreme` (see Status). On `my_way_home`, learning from a person (below) worked much better:

```powershell
python train.py health_gathering_supreme_memory
python watch.py health_gathering_supreme_memory
```

Teach an agent by playing a level yourself. You play under the agent's rules (one button at a time), a new agent learns to copy you, and normal training takes over from there:

```powershell
python record_human.py my_way_home         # play; the keys are printed when it starts
python copy_human.py my_way_home           # a new agent copies you -> models/human/
python train.py my_way_home --from-human   # then it practises
```

This is what solved `my_way_home` (see Status). It works on levels where the agent only gets the screen, so not `basic_audio`, `_extra` or `_memory`, and `--from-human` needs a level with no model in `models/latest/`. `commands.md` has the details.

Watch training metrics live:

```powershell
tensorboard --logdir logs/tensorboard
# open http://localhost:6006
```

Watch the agent actually play, live, in a second terminal (reloads the latest saved model between episodes, so behavior updates as training progresses):

```powershell
python watch.py basic
python watch.py doom_E1M1 --skill 3
python watch.py defend_the_line --episodes 3   # stop after N episodes
python watch.py defend_the_line --episodes 3 --record   # also save what it sees, see below
python watch.py health_gathering --no-hd       # small picture, for a slower computer
python watch.py defend_the_line --network      # also draw its network, see below
python watch.py defend_the_line --brain        # the same, drawn as a brain
```

`--network` opens a second window with the agent's network, layer by layer, from the frames it sees on the left to the buttons on the right (in the UI: the "Game only" box next to Watch Agent). A big circle in the first three layers is one filter, with a small picture of its neurons inside; a dot in the other layers is one neuron, as bright as what it just put out; a button is as bright as its probability. The thin lines are each circle's strongest connections (there are too many to draw them all). The bright lines run from the pixels that mattered to the button it pressed: a neuron pushes the next one by its output times the weight between them, and the lines follow the hardest pushes back from the button. For agents with a memory they start at the memory.

`--brain` draws the same neurons and bright lines as a brain that you can turn with the mouse. The grey brain, and where each layer sits in it, are for looks only.

The `defend_the_line_extra` agent firing, with the brain below the game and its network on the right:

<img src="docs/network_view/network_and_brain.jpg" width="900">

Save that as a video (`videos/<level>.mp4`):

```powershell
python make_network_video.py defend_the_line_extra
```

Or film an agent learning: `train_snapshots.py` trains a new one from scratch and keeps copies on the way, and `--models` shows them side by side. Your saved models aren't touched:

```powershell
python train_snapshots.py defend_the_center_extra --keep 25000 --timesteps 100000
python make_network_video.py defend_the_center_extra --models models/snapshots/defend_the_center_extra/0.zip models/snapshots/defend_the_center_extra/25000.zip models/snapshots/defend_the_center_extra/100000.zip
```

<img src="docs/network_view/learning.jpg" width="900">

The untrained agent on the left gives every button the same 25% and does nothing. After 25,000 steps it turns to look for monsters, and after 100,000 it's surer of its choice.

The large game picture you see when watching comes from a second copy of the game with the same seed and actions, drawn on every tic at 1024x768, or smaller if your screen needs it. The agent still sees its own small picture, so it plays the same. This is the default here, in the UI and in `watch_all.py`, on every level except `basic_audio`.

Each episode prints a one-line score, e.g. `[episode 2/3] reward 357.0 (shaped) | kills 13 (credited 13) | hits 17 | dmg taken 105 | cells 2`.

Watch every trained level back-to-back (the same thing as the UI's **Watch All...**). Levels without a model are skipped, and a summary table prints at the end:

```powershell
python watch_all.py --episodes 3
python watch_all.py --levels basic,defend_the_line
python watch_all.py --list                        # which levels have a model
```

See how good each saved model is, next to doing nothing, holding one button and pressing random ones. A model that doesn't clearly beat those hasn't learned the level:

```powershell
python results.py                                  # show the table (instant)
python results.py --measure defend_the_line,basic  # play 100 episodes per player and update it
python results.py --measure all                    # every level except the full DOOM maps
```

Measuring starts the game, so don't do it while training. Scores are kept in `logs/scores.json`, and the table says so when a model has changed since it was measured.

Export / import a trained model (what the UI buttons run):

```powershell
python export_model.py deadly_corridor --out backups/corridor_v1.zip
python import_model.py backups/corridor_v1.zip --scenario deadly_corridor
python export_model.py doom_E1M1               # full levels use doom_<MAP> keys
```

Reward-shaping ablation — compare bonus settings on one scenario via short, fixed-seed, from-scratch runs, judged on the unshaped score above instead of the shaped training reward (never touches `models/latest/` or `logs/training_history.jsonl`). Also available as the desktop launcher's **Run Ablation** button, for the default no-`--knobs` comparison:

```powershell
python ablation.py --scenario deadly_corridor --timesteps 20000
python ablation.py --scenario health_gathering --knobs my_knobsets.json
```

Training uses the level's own entropy bonus and reward normalization, for every bonus setting compared; `--ent-coef` and `--normalize-reward` / `--no-normalize-reward` override them. Without `--knobs`, it compares `no_shaping` (every bonus off) against `scenario_defaults` (that scenario's own defaults) and prints a comparison table.

Run the tests (CPU only; one test starts a single ViZDoom engine):

```powershell
python -m unittest discover -s tests -t .
```

GitHub also runs them on every pull request and on `main` (`.github/workflows/tests.yml`).

### Auto-resume

`train.py` checks for the level's single fixed model file under `models/latest/` on startup and resumes from it with `PPO.load` if present, otherwise starts fresh (or from a configured warm-start — see below). There are no step-numbered checkpoints to manage — `training_utils.OverwriteCheckpointCallback` saves to that same fixed path roughly every 10k timesteps, replacing it atomically (written to a temporary file, then renamed), so exactly one file per scenario exists there, it's always current, and stopping mid-save can't corrupt it. The learning rate anneals afresh over each run, resumed or not. Separately, the model with the best unshaped eval score so far is kept at `models/best/<same name>.zip`; to go back to it after a collapse, run e.g. `python import_model.py models/best/ppo_basic.zip --scenario basic`. The first evaluation comes after ~50k steps, so a level has no best model until it has trained that long with the current code. Check the score in the matching `.json` before restoring one: on 2026-12-15 the only best model on the development machine was a `health_gathering` one scoring 284, which is the stand-still score, while `models/latest/` holds the 2100 one. That record came from 5 episodes, so the next `health_gathering` run's first evaluation renames it and starts a new 20-episode record. To force a from-scratch run, delete that scenario's file under `models/latest/` first. An imported model replaces that same file, so training and watching pick it up automatically.

Warm starts (used only when no checkpoint exists yet): `train.py deadly_corridor` starts from `models/ppo_deadly_corridor.zip` (its pre-shaping baseline run — it trains under the `ppo_deadly_corridor_shaped` identity since the reward function changed); `train.py health_gathering_supreme` starts from `models/latest/ppo_health_gathering.zip` (same task, harder maze). If that file is missing the script stops with an error instead of silently starting from random weights; pass `--no-warm-start` to train from scratch on purpose. (The `deadly_corridor` baseline file is currently missing from this machine, so a restart there needs `--no-warm-start`.) Both carry weights over but reset the timestep/TensorBoard counter — expect a jump/dip in the reward curve at the handoff.

## Project structure

```
constants.py                      Numbers several parts must agree on: game speed,
                                   frame skip, stacked frames, discount, seeds
reward_settings.py                The one list of reward settings: flag, UI text
                                   and "off" value of each
envs/common.py                    Creates the game every level trains on, as a
                                   stack of the pieces below
envs/snapshot.py                  Reads everything we need from the game, once
                                   per step
envs/reward_shaping.py            Opt-in reward bonuses + always-on episode
                                   stats
envs/agent_view.py                What the agent sees: gray 84x84 picture, plus
                                   extra inputs or sound on some levels
envs/actions.py                   Which button each action number presses
envs/extra_inputs.py              Optional enemy/item markings and status
                                   numbers for <level>_extra
agent_memory.py                   Agents with a memory (<level>_memory):
                                   picks PPO or RecurrentPPO, loads either
envs/hd_view.py                   The large second picture shown when watching
envs/doom_level_env.py            Full DOOM/DOOM II levels: picks the env id
                                   from the map, auto-detects wads/doom*.wad,
                                   falls back to bundled Freedoom, sets
                                   map_exit_reward=1000 / 10-min episodes /
                                   Discrete actions
train_common.py                   Shared runner: vec-env +
                                   callbacks + auto-resume/warm-start/fresh
                                   logic (run_training), learning-rate schedule,
                                   watch loop (run_watch)
game_workers.py, envs/worker.py   The 12 parallel training games, in processes
                                   that don't load PyTorch
record_human.py, copy_human.py    Play a level yourself and teach an agent to copy
                                   you; human_play.py holds the recordings code
reward_norm.py                    Optional reward normalization (--normalize-reward);
                                   its statistics are saved inside the model zip
levels.py                         Every level in one record each: game, rewards,
                                   training length, model file, description
train.py                          Trains one level: python train.py <level>
watch.py                          Watches one level live, reloading its model
                                   before each episode (--episodes N to stop)
network_view.py                   watch.py --network and --brain: reads the network
                                   while it plays
network_window.py                 The window that draws it layer by layer
brain_window.py, brain_shape.py   The window that draws it as a brain, and where
                                   each neuron sits
make_network_video.py             Films agents and their networks, one or several
                                   side by side (videos/, gitignored)
train_snapshots.py                Trains a new agent and keeps copies on the way,
                                   to film it learning (models/snapshots/, gitignored)
watch_all.py                      Watch playlist: every trained level in turn,
                                   N episodes each, summary table at the end
ui_window.py                      UI layout: menu, buttons, fields, log pane
ui_actions.py                     What each UI button does (launch, stop, queues)
train_ui.py                       Starting point of the Tkinter UI — all 14 levels,
                                   reward knobs, train/watch/visualize/exp/imp,
                                   network or brain while watching,
                                   Auto-Train and Watch All playlists
model_io.py                       Export/import logic: metadata embedded in
                                   the SB3 zip, scenario-tag validation,
                                   automatic backups to models/backups/
export_model.py / import_model.py CLI wrappers around model_io (the UI's
                                   Export/Import buttons run these)
training_utils.py                 OverwriteCheckpointCallback (single-file
                                   checkpointing) + EpisodeRecapCallback
                                   (start-vs-end-of-run behavior recap) +
                                   UnshapedEvalCallback / evaluate_unshaped
                                   (periodic all-bonuses-off eval score) ->
                                   both append to logs/training_history.jsonl.
                                   Also atomic_save + BestModelKeeper (models/best/)
envs/launch.py                    Starts game engines one at a time, with a
                                   timeout and automatic worker restart
.github/workflows/tests.yml       Runs the tests on GitHub for every pull request
tests/                            Tests for the training code, game launching,
                                   levels, rewards, reward normalization, memory,
                                   learning from recordings, extra
                                   inputs, the network view, its videos and the
                                   UI's buttons
ablation.py                       Reward-shaping ablation harness: runs one
                                   scenario from scratch per named knob set,
                                   short fixed-seed budget, compares on the
                                   unshaped eval score (models/ablation/,
                                   logs/ablation_history.jsonl - sandboxed
                                   away from real training state)
results.py                        Table of each model's score next to simple
                                   players (nothing, one button, random);
                                   --measure plays the game to update it
visualize_cnn_vision.py           "What the CNN sees" images (occlusion,
                                   saliency, deconvnet) for a trained model
visualize_cnn_diagnostics.py      The Zeiler & Fergus techniques used by the
                                   above (also runs standalone)
docs/reading_guide.html           How the network is built and learns, every level in
                                   pictures, and what to read (open it in a browser)
docs/guide/                       Its pictures, made by make_guide_pictures.py and
                                   find_neurons.py
all_levels.py                     One agent for all 11 screen levels: train,
                                   score, watch
trajectory_log.py                 What watch.py --record saves
docs/cnn_vision/                  Committed output of visualize_cnn_vision.py, shown
                                   in the "What the CNN sees" section
docs/network_view/                The two pictures of the network view above
viz_renders/                      Gitignored output of train_ui.py's
                                   Visualize Model button (regenerated on click)
setup_env.sh / setup_env.bat      Bootstrap .venv + pip install from scratch
wads/                             Drop doom.wad / doom2.wad here to train on
                                   the real levels (see wads/README.md);
                                   otherwise bundled Freedoom is used
models/latest/                    The single actively-trained model per
                                   scenario — what auto-resume, watching, and
                                   export read, and what import writes
models/best/                      Best unshaped-eval model per scenario + its score
                                   (.json); created by the first evaluation
models/backups/                   Timestamped copies of models replaced by an
                                   import, plus manual copies and the models from
                                   the 2026-12-16 tests (gitignored)
exports/                          Default destination for export_model.py
                                   (gitignored)
logs/tensorboard/                 TensorBoard logs (all scenarios side by side)
logs/scores.json                  Measured scores shown by results.py
logs/training_history.jsonl       One JSON line per completed run (recap) and per
                                   unshaped evaluation
configs/                          Auto-generated per-process ZDoom ini files
                                   (gitignored; safe to delete when idle)
```

## Running past the enemies pays (`deadly_corridor`)

Fixed policies, 20 episodes each, measured 2026-12-15 (skill 3 is the default):

| Policy | Skill | Game score | With bonuses | Hits |
|---|---|---|---|---|
| Only MOVE_FORWARD | 3 | 1038.9 | 1065.6 | 0 |
| Random actions | 3 | -42.6 | -15.6 | 0.8 |
| Any other single action | 3 | about -116 | about -115 | 0 |
| Only MOVE_FORWARD | 1 | 2282.0 | - | 0 |
| Only MOVE_FORWARD | 5 | 156.3 | - | 0 |

Measured again on 2026-12-16 over 100 episodes at skill 3: only MOVE_FORWARD and the saved model of that time both scored 1006.8, random actions -41.3.

With the bonuses of that time, a kill was worth 20 and a hit 5, so the distance reward dwarfed them and never shooting paid best. Scores at different skills can't be compared with each other.

### Rewards that make it fight

Tested on 2026-12-16, at skill 3: 300k steps from scratch, seeds 0-2, scored by the game over 100 episodes. Both setups use an entropy bonus and reward normalization.

| Rewards | Game scores | Kills per episode |
|---|---|---|
| Full game reward, 20 per kill (the old bonuses) | 1783, 1863, 1863 | 0, 0, 0 |
| A tenth of the game reward, 50 per kill (**now the default**) | 2031, 1269, 2231 | 4.3, 5.2, 5.0 |

Fighting also got two of the three agents further than running did. The third kills the most but scores lower when it always takes its top choice (1269, against 2098 with its random choices left in). A rerun on 100 other episodes gave 2016, 1282 and 2200. On those same episodes, each change was also tested alone (2026-12-17): only the smaller game reward gave 821, 1998 and 824 with 3 to 4 kills, and only the bigger kill bonus gave 1834, 1834 and 1090 with none. So the smaller game reward is what makes it fight, and both together score best on average.

The 2231 model is the saved one. Don't resume a model from before this change: it keeps its old habits. Move it out of `models/latest/` and pass `--no-warm-start`.

## Performance notes

- Envs run via `GameWorkers` in `game_workers.py`, a lighter `SubprocVecEnv` (one ViZDoom instance per OS process) rather than the sequential `DummyVecEnv` default — ViZDoom's engine step is CPU-bound (software rendering), so this is meant to parallelize it across cores (this relies on the 1 ms Windows timer fix; see Known gotchas). `N_ENVS = 12` (in `train_common.py`) on this machine's 8-core/16-thread CPU. Real training on `health_gathering` ran at about 775 steps/s with 8 games, 800 with 10 and 910 with 12 (2026-12-16, at least two runs each). 12 games now take about 2 GB of free memory (see `game_workers.py`). They took about 6 GB when that was measured, and 14 didn't fit. Throughput is capped more by physical cores than logical ones, and 14 hit a startup race.
- **Never run two training scripts at the same time** — each spawns its own `N_ENVS` `SubprocVecEnv` workers, and running two oversubscribes this machine's 8 physical cores.
- `frame_skip=4` — the policy acts once every 4 engine ticks rather than every tick, matching standard Atari/ViZDoom RL practice.
- Native render resolution is forced down to `RES_160X120` since the pipeline resizes to 84x84 anyway — no reason to make the software rasterizer draw 4x more pixels per step across every parallel worker.
- Frame-stacking happens at the vec-env level (`VecFrameStack` wrapping the already-parallel games), not per-env. Each worker ships one new `(84,84,1)` frame across its process pipe per step instead of a full `(84,84,4)` stack — a 4x cut in inter-process payload. (`basic_audio` skips stacking entirely; its audio buffer already spans the frame_skip window.)
- Training envs render headless (`render_mode=None`) for speed; use `watch.py` (or the UI's Watch Agent button) separately to see gameplay without slowing training down — it runs in a single process, so it can run alongside a training run. Its large picture needs a second game engine; add `--no-hd` if that's too much while training.

## Known gotchas (handled unless marked unfixed; documented so they don't get "fixed" twice)

- **`viz_instance_id is write protected`** — happens when multiple `SubprocVecEnv` workers launch simultaneously and all default to the same `_vizdoom.ini` in the working directory; they race on a ZDoom cvar used for shared-memory IPC naming. Fixed by giving each worker process a unique `doom_config_path` (`configs/vizdoom_<pid>.ini`) in `envs/common.py`.
- **`gymnasium.wrappers.ResizeObservation` silently drops a size-1 channel dim.** It *declares* an output shape of `(84, 84, 1)` but internally calls `cv2.resize`, which returns `(84, 84)` for single-channel input — the declared and actual shapes disagree, and this breaks `VecFrameStack` downstream. Fixed by not using it: `envs/agent_view.py` resizes the 2D gray image and adds the channel itself.
- **Some scenario cfgs declare `screen_format = GRAY8`** (`rocket_basic`, `simpler_basic`), whose gray differs from the one the agent is trained on. `envs/common.py` forces `RGB24` at `gym.make` time for every scenario (a no-op for the rest).
- **The full-game cfgs enable ViZDoom's audio buffer**, which requires a working OpenAL device and fails at `DoomGame.init()` without one. `envs/doom_level_env.py` disables audio (and automap) buffers; only `basic_audio` keeps audio on, intentionally.
- **Training speed with several workers (fixed 2026-12-15).** Steps used to stall for tens of milliseconds waiting on Windows' default ~15.6 ms timer. Each worker now asks for a 1 ms timer, which took 12-worker stepping from about 200 to 1,160-1,450 steps/s, and a 20k-step `basic` training run from 136 s to 49 s.
- **Training used to freeze at startup (fixed 2026-12-15).** Two game engines starting at the same moment could pick the same internal id, leaving one worker waiting forever. Engines now start one at a time, a launch stuck for 30 s is ended, and training restarts its workers automatically (up to 3 tries). The unshaped eval also plays the same fixed episodes every time now, so scores are comparable between runs, though 5 episodes is still a small sample. See `CLAUDE.md` → "Known gotchas".
- **`health_gathering` learned to stand still (fixed 2026-12-15).** The game pays +1 for every tic survived, so an agent that does nothing still earns 284. With the old settings, training usually settled on actions that earned little or nothing extra, and the full 300k-step run never recovered. Scores over 20 episodes, seeds 0-2:

  | Settings | Steps | Scores |
  |---|---|---|
  | Old settings | 100k | 313, 284, 284 |
  | Entropy bonus only | 100k | 284, 284, 284 |
  | Reward normalization only | 100k | 284, 284, 284 |
  | Entropy bonus + normalization | 100k | 1923, 284, 284 |
  | Entropy bonus + normalization | 300k | 284, 2100, 2100 |
  | Both + pay only for medkits (now the default) | 300k | 2009, 2100, 2100 |

  Three seeds is a small sample. To spot this failure early, check the unshaped eval: if it's still about 284 after 150k steps, stop and try another seed.
- **Scores on `health_gathering_supreme` swing a lot.** One model's 5-episode evals ranged from 1039 to 1671 within a single run, and 20 episodes were still too few to rank models reliably. Compare models there over about 100 episodes.
- **Doom's `KILLCOUNT` also counts monsters killed by other monsters (infighting).** The old kill bonus paid per `KILLCOUNT` increase, and in `deadly_corridor` the enemies shoot each other across the corridor, so the shaped agent learned to never fire (0% `ATTACK`) and still collect about one kill bonus per episode. Fixed by `KillCreditTracker` in `envs/reward_shaping.py`: a kill only counts if the agent dealt damage in the last 8 agent steps. Runs before 2026-12-10 were paid for raw kills.
- **Resumed runs trained at a fraction of the intended learning rate (fixed 2026-12-15).** SB3 measures the schedule over a model's whole lifetime, so a long-trained model resumed at a much lower rate. It now restarts for each run. Side effect: resuming an already-good model can dip early on.
- **Episode timeouts were treated as deaths (fixed 2026-12-15).** ViZDoom reports a timeout as both `terminated` and `truncated`, so PPO learned that running out of time was as final as dying. `TimeoutAsTruncation` in `envs/common.py` now reports truncation only.
- **ViZDoom crashes at 1280x960 and 1600x1200.** With version 1.3.0 on this machine, `DoomGame.init()` ends the whole process at those sizes, with no Python error. Watching uses at most 1024x768 (`envs/hd_view.py`).
- **Stopping mid-save could destroy the only checkpoint, and a collapsed policy overwrote the good one (fixed 2026-12-15).** Saves are now atomic, and `models/best/` keeps the best-scoring model separately.

## Future enhancements (1-3 and 9-13 done; 4, 6 and 8 built, 5 and 7 partly built)

Candidate next steps, roughly in value-per-effort order. See `CLAUDE.md` → "Future enhancements" for the fuller reasoning behind each.

| # | Idea | Why |
|---|---|---|
| 1 | ~~**Unshaped eval callback**~~ — **done**, see `training_utils.UnshapedEvalCallback` above | `ep_rew_mean` measures shaped reward, so changing a knob moves it even when behavior doesn't; this gives a stable yardstick |
| 2 | ~~**Shaping ablation harness**~~ — **done**, see `ablation.py` above | Replaces hand-tuning the knobs by trial and error |
| 3 | ~~**Atari-style PPO hyperparameters**~~ — **done**, see `train_common.PPO_HYPERPARAMS` | SB3 defaults are tuned for low-dim MuJoCo tasks; with 12 envs they meant ~24.6k steps per update; now ~1.5k |
| 4 | **Recurrent policy** (`sb3_contrib.RecurrentPPO`, `CnnLstmPolicy`) for `my_way_home`, `health_gathering_supreme`, full levels — **built, mixed results**: `<level>_memory` (see Usage). Promising on `health_gathering_supreme` (1817, 1771, 1302 against 1582), no clear gain on `my_way_home` (see Status); details in `CLAUDE.md` → "Design note for item 4" | Four stacked frames can't remember which corridor was already visited |
| 5 | **Curriculum for full levels** — start skill 1 / short timeout / near the exit, raise difficulty as eval success climbs. **Planned for `doom_E1M1`**: learn it backwards, from beside the exit switch to the real start. **Stage 1 works** (`doom_E1M1_stage1`): three of three agents press the switch every time. With a stage in between that starts at the exit room's door (`doom_E1M1_door`), stage 2 (`doom_E1M1_stage2`) works too: from the room before the exit room, three agents finish 45, 31 and 48 of 52 tries, against 2, 17 and 2 without it. Stage 3 (`doom_E1M1_stage3`), which starts two rooms before the exit room, doesn't work yet: training on it made the agents forget stage 2. Stage 4 (`doom_E1M1_stage4`), one room further back, continues from a stage 3 agent and finished 0 of 100 tries, so stage 3 has to be fixed first. The plan is in `CLAUDE.md` → "Design note for item 5" | A from-scratch agent never sees the +1000 exit reward on E1M1 otherwise |
| 6 | **Game-variable HUD vector alongside pixels** — **built, clear gain on all five levels compared**: `<level>_extra` adds health, armor, ammo, weapon and enemy/pickup markings (see Usage and Status) | Stops the CNN having to learn to read on-screen numbers |
| 7 | **Option B groundwork: log text state summaries + screenshots** — **recording built**: `watch.py --record` saves health, ammo, position, recent actions, what's on screen and a picture every second, to `logs/trajectories/`. Not built yet: trying a local language model on them | Lets LLM-planner prompts and latency be prototyped offline before anything touches the control loop |
| 8 | **Learn from a human first** — **built, solved `my_way_home`**: six minutes of a person's play, then 300k steps of training (see Status). It didn't work on `deadly_corridor` (14 rounds) or `predict_position` (10 hits), where the copies only ran forward or did nothing. `record_human.py` (you play), `copy_human.py` (a new agent learns to press your buttons), then `train.py <level> --from-human` | Skips the random-wandering phase; most useful where the goal is hard to find by chance, like `my_way_home` |
| 9 | **Experiment hygiene** — ~~episode videos~~ (**done**: `make_network_video.py`, run by hand rather than after each eval), ~~`--seed` flag~~ (**done**), ~~results table~~ (**done**: `results.py`) | Keeps many experiments comparable |
| 10 | ~~**Fix multi-worker stalls**~~ — done with a 1 ms Windows timer; a fresh benchmark confirmed `N_ENVS = 12` (14 didn't fit in memory) | About 2.8x faster training on `basic` |
| 11 | ~~**Fix the multi-worker startup freeze**~~ — **done**: engines launch one at a time, with a timeout and automatic restart | A multi-worker run could hang before its first step |
| 12 | ~~**Seed the unshaped eval**~~ — **done** | Makes scores comparable between checkpoints and runs |
| 13 | ~~**Slim worker processes**~~ — **done**: the game processes no longer load PyTorch (`game_workers.py`) | Training takes about 2 GB of free memory instead of about 6 GB |

1, 2, and 3 are implemented. 2 ran end-to-end once (2026-12-14, `--scenario basic --timesteps 20000`) and works mechanically, but that comparison was uninformative: `basic` has no shaping to ablate, 20k steps is too short to learn, and the eval was still unseeded then (since fixed, item 12). Use a scenario with non-zero shaping defaults and ≥100k steps. 3 (the new PPO hyperparameters) takes effect automatically on the next real `python train.py <level>` run — nothing extra to do to try it. `defend_the_line` was the first real run under the new hyperparameters; at first it only learned to fire constantly, until an entropy bonus and reward normalization fixed that (see Status). Suggested next move: start `doom_E1M1` further back from the exit (item 5), now that its first stages work. `deadly_corridor` now has rewards that make it fight (see "Rewards that make it fight").

## Related workspace projects

- [`ViZDoom`](../ViZDoom) — the game environment this project depends on.
- [`Claude_Cowork/gemma-web-agent`](../Claude_Cowork/gemma-web-agent) — existing local LLM (LM Studio) integration pattern, earmarked for a future high-level planner layer on top of this policy.

See `CLAUDE.md` for the fuller architecture writeup and session-to-session context.
