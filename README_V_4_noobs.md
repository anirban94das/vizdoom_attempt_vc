# vizdoom_clone_project_vibecoded — explained for newcomers

## What this project is

A neural network that learns to play DOOM. Specifically: a CNN (convolutional neural network) trained with **PPO** (Proximal Policy Optimization, a reinforcement-learning algorithm) to look at raw game-screen pixels and decide what action to take — move, turn, shoot — the same way a human would, just from what's on screen. It's built on top of [ViZDoom](https://github.com/Farama-Foundation/ViZDoom), a research platform that wraps the original Doom engine and exposes it as a Gymnasium (the standard Python RL-environment API) environment.

## Why RL and not an LLM

This came up early in the project and was deliberately ruled out: ViZDoom needs a decision roughly every 30ms. No local LLM can generate a response that fast, and a text-only model can't even see the screen without adding a vision step on top — more latency on an already-too-slow path. So the "brain" here is a small, fast, purpose-built CNN policy instead. (There's a possible future phase — see below — where an LLM sits *above* this as a slow strategic layer, but that's explicitly deferred.)

## Food for thought
    Can I build a custom LLM for this? Can I build a bunch of LLMs, models/layers/nueral pathways talking to each other, planning actions? I say LLM as LLMS 4 me is the easiest measure of intelligence. 

## The core training loop, conceptually

1. ViZDoom renders a frame → it's converted to grayscale, resized to 84×84 pixels, and stacked with the previous 3 frames (so the network can perceive motion, not just a static image).
2. The CNN looks at that stack and outputs an action.
3. The game advances 4 engine ticks per action (`frame_skip=4` — the network doesn't need to react every single tick).
4. The scenario's built-in reward (plus optional bonus shaping — see below) tells the network whether that was good or bad.
5. PPO uses thousands of these steps, run across parallel game instances, to gradually improve the policy.

## Food for thought
    I want to build a prettier UI so that this can look better. Think a window application, that can visualize the run, or even give the network a test level to run/play in. 
    When I want the take the latest model to play a level. I want it to view the complete game(full res), something I can stream ideally. 
    
## The levels

Every single-player ViZDoom training scenario is implemented, each with its own model:

- **Trained and working:** `basic` (one room, one monster — it scores about 88, while mashing random buttons scores about -60) and `health_gathering` (grab medkits, survive an acid floor — it averages about 2,082 points, and the most possible is 2,100).
- **Trained, and past its one trick:** `defend_the_line` (stand your ground and shoot what comes at you). The first agent only ever held down the fire button and got about 11 kills per round. With two of the changes that helped `health_gathering` (staying curious and shrinking the numbers), three fresh agents learned to turn as well and got about 19 to 21 kills. Those settings are now the default, and the best of the three is the saved agent.
- **Trained, and now it fights:** `deadly_corridor` (corridor full of enemies). Its built-in reward is topped up with **reward shaping**: bonus points for hits, kills, exploring and picking up weapons. The first agents never fired a shot (see "A lesson in reward hacking" below). With better-balanced rewards, it now kills about five enemies per round on its way through.
- **Trained, with room to improve:** `defend_the_center` (stand your ground, turn and shoot) gets about 9 kills per round but only ever turns one way. `take_cover` (pure dodging) survives more than three times as long as mashing random buttons.
- **Trained and working:** `simpler_basic` and `rocket_basic` (easier and rocket-launcher versions of `basic`). With staying curious and shrinking the numbers, all three test agents solved each level. Without them, none did.
- **Trained and working:** `basic_audio` (the network gets *sound* as well as pixels). The monster is invisible here, so the agent has to find it by ear. It just needed more practice: after four times the usual training it kills the monster every time and scores about 84.
- **Learning, not finished:** `health_gathering_supreme` (the same medkit hunt in a harder maze). After twice the usual training, three runs averaged about 1,350 to 1,660, and the best one was picked to keep. Standing still scores 284, the agent from the easier level scores 659 here without extra practice, and surviving to the time limit scores about 2,100. Even the best agent only manages that in 14 of 100 games: it keeps moving, but often runs out of health before it finds the next medkit.
- **Works better with extra help:** `predict_position` (lead a moving target with one rocket). The usual agent gets its monster in about 58 of 100 rounds, and random button mashing manages 11. With enemies marked for it (`predict_position_extra`), it gets about 8 in 10, and that's the saved one.
- **Solved with a person's help:** `my_way_home` (find your way through a maze). Agents that first copied a person playing, and then practised, now find the goal nearly every time. The best one is the saved agent.
- **One agent for (almost) everything:** every agent above knows only its own level. `all_levels.py` trains a single agent on 11 levels at once, all except `basic_audio`. It gets the extra help (`_extra`) and isn't told which level it's on. It comes close to the specialists on most of them. It's much weaker at dodging in `take_cover` (538 points against 1,174) and at the medkit maze `health_gathering_supreme` (1,113 against 1,924). It also can't handle a level it has never seen: a second agent that never practised `defend_the_line` did no better there than holding down the fire button.
- **Actual DOOM levels (not solved yet, see item 5 below):** `train.py doom_E1M1` (or any map up to `E4M9` / `MAP32`) trains on real game maps. Out of the box it uses Freedoom (free, bundled with vizdoom); if you own DOOM/DOOM II, drop `doom.wad`/`doom2.wad` into `wads/` and they're used automatically.

Reward shaping is per-level: each level's entry in `levels.py` turns on only the bonuses that match its objective (e.g. exploration bonus for the maze levels, pay only for medkits in the two `health_gathering` levels, nothing at all for `basic`). Every knob is editable in the UI or via CLI flags.

### A lesson in reward hacking

The `deadly_corridor` agent was given +20 bonus points per kill, and it seemed to be getting about one kill per round. Watching it play showed something odd: it **never pressed fire, not once**. It just ran straight down the corridor.

What was going on: the game's kill counter counts *every* monster that dies, including monsters that die from friendly fire. The corridor has enemies on both sides shooting across it, so when the agent ran through the middle, they hit each other. The agent found that running through the crossfire earned kill points without the risk of stopping to aim. It wasn't wrong — it got exactly what the reward said to get. That's called **reward hacking**, and it's one of the classic RL pitfalls: the agent optimises the number you wrote down, not the thing you meant.

The fix: a kill now only counts if the agent itself damaged something in the second before it. The training logs show both numbers — `kills` (everything that died) and `credited_kills` (what the agent actually did) — so a gap between them is easy to spot.

Closing the loophole wasn't enough, though. Retrained from scratch in December 2026, the agent again ended up never shooting. So we tested a "player" that does nothing but hold the forward key: it scores about 1,039 points, while pressing random buttons scores about -43. A kill was only worth 20. In other words, running past everyone was the best-paid strategy we had offered. So we changed the rewards: running forward now pays a tenth as much, and a kill pays 50. Three fresh agents trained that way killed four or five enemies per round, and two of them also got further down the corridor than any agent that only ran. Paying for the right thing fixed it.

### A lesson in doing nothing

`health_gathering` drops the agent on an acid floor and pays one point for every moment it stays alive. The first version learned to **stand perfectly still**. Doing nothing still earned 284 points, and once the agent settled on that, it stopped trying anything else.

Three changes fixed it together:

- **Pay only for medkits.** Standing still now earns nothing.
- **Reward staying curious.** A small bonus for not always picking the same action keeps the agent experimenting for longer.
- **Shrink the numbers.** Big rewards made the "how well am I doing?" part of the network drown out the "what should I do?" part, so rewards are now scaled down during training.

The last two weren't enough by themselves: one run in three still ended up standing still. With all three, every one of our three test runs got the top score or close to it.

### Stopping and continuing

Every scenario **auto-resumes**: each training script checks for a single model file under `models/latest/` on startup and continues from it if present, otherwise starts fresh. Training periodically overwrites that same file (~every 10k steps) rather than keeping numbered checkpoints — so there's always exactly one "current" model per scenario. As a safety net, the best-scoring model so far is kept separately in `models/best/`, in case later training makes the agent worse (it appears after about 50k steps of training).

## What the agent actually sees

Far less than you do. About nine times a second it gets a tiny grey picture, 84 by 84 dots, together with the three before it. That covers about a third of a second, enough to tell which way something is moving. It doesn't know where it is on the map, what its score is, or what the game looks like in colour. The big picture you get when watching is only for you.

You can give it more by adding to the level's name:

- **`_extra`**: a second picture where enemies and useful items are highlighted, plus its health, armor, ammo and weapon as numbers.
- **`_memory`**: a memory, so it can use things it saw earlier in the round.
- **`basic_audio`** is a level of its own, where the agent also *hears* the game.

### Looking through its eyes

We can find out which parts of the picture matter by covering one small patch at a time and checking whether the agent changes its mind. **Red** means "hide this and it becomes less likely to press that button". **Blue** means the opposite. The stronger the colour, the bigger the effect. There's one panel per button, and the last one shows how well the agent thinks it's doing.

**`defend_the_center`:** the small dark figure above the gun is most likely an enemy. The agent is 91% sure it should fire. Cover the figure, and it stops firing and turns left to look for another one.

<img src="docs/cnn_vision/defend_the_center/occlusion.png" width="720">

**`my_way_home`:** the agent is 98% sure it should walk into the passage. Cover the floor at the end of it, and it turns right instead, as if the way were blocked.

<img src="docs/cnn_vision/my_way_home/occlusion.png" width="720">

`README.md` → "What the CNN sees" has more of these heat maps, for ten levels. One finding: put a plain grey square anywhere near eye level, and the `deadly_corridor` agent turns towards it and shoots, as if it were an enemy. In the picture below, look at the strong blue spots at eye level in the TURN_LEFT and TURN_RIGHT panels: a square on the left makes the agent turn left, and one on the right makes it turn right.

<img src="docs/cnn_vision/deadly_corridor/occlusion.png" width="720">

The same idea in one colourful picture: each colour is the button the agent presses when that spot is covered. The enemy is the figure on the left.

<img src="docs/cnn_vision/deadly_corridor/actions.png" width="720">

The `health_gathering_supreme` agent does something similar: it walks towards the grey square. A darker square in the same place hardly affects it.

<img src="docs/cnn_vision/health_gathering_supreme/occlusion.png" width="720">

### Does it have kill neurons?

Yes, but they're mixed with the moving ones. We switched off the 150 neurons in the `deadly_corridor` agent that push hardest for shooting, and its kills dropped from 5 per round to almost none. Switching off 150 random ones barely mattered. But 84 of those 150 also help it move, so it has one brain for both jobs rather than two. `python find_neurons.py` repeats the test.

`VISUALIZING_WHAT_THE_CNN_SEES.md` explains how the heat maps are made.

## What the network actually looks like

A stack of convolution layers that turns the 4 most recent stacked game frames into a decision. Click **Visualize Model** in the desktop UI (below) to render the real, currently-trained network for the selected scenario — no static picture is checked into the repo, it's regenerated from the actual saved model each time.

### Watch it think

You can also watch the network work while the agent plays, in a second window:

<img src="docs/network_view/network_and_brain.jpg" width="900">

- **As layers** (`python watch.py defend_the_line --network`, on the right in the picture): what the agent sees goes in on the left and passes from layer to layer to the buttons on the right. Every dot is a neuron, and in the first three layers every circle is a whole group of them. Bright means busy. The bright lines show what led to the button it pressed.
- **As a brain** (`python watch.py defend_the_line --brain`, bottom left): the same neurons, placed in a brain you can turn with the mouse. The brain shape is only for looks.

And you can film an agent learning. Here is `defend_the_center` with no training, 25,000 steps and 100,000 steps:

<img src="docs/network_view/learning.jpg" width="900">

The untrained one gives every button the same 25%, so it has no idea what to do. The trained ones have made up their minds.

## How you'd actually use it

Easiest path — a small desktop UI:
```powershell
.venv\Scripts\python.exe train_ui.py
```
Pick any of the 14 levels, tweak reward-bonus values if you want, hit Start Training / Watch Agent. Watching shows a large, smooth picture. The agent itself still sees only its own tiny one, so it plays exactly the same. More buttons:

- **The box next to Watch Agent** — pick "Game + network" or "Game + brain" to see the network light up while the agent plays.
- **Watch All...** — a "highlight reel": tick the levels you want (only ones with a trained model can be picked), say how many rounds each, and it plays them one after another in a game window, writing a one-line score for every round into the log. **Next Level** skips ahead, **Stop Watching** ends it. Fine to run while something is training.
- **Auto-Train...** — same idea for training: tick some levels and it trains them one after another while you're away.

- **Run Ablation** — runs that "try the knobs" script from Future enhancement #2 below for the selected level, right from the UI (enter how many timesteps per knob-set first). Can't run at the same time as Start Training — they both need the whole machine's worth of parallel game instances, so it's the same Stop button for either. A **Stop Ablation** button sits right next to it too, in case the top Stop button isn't obvious from here — both do the exact same thing, Stop Ablation just only lights up while an ablation run is actually going.
- **Visualize Model** — draws a picture of the neural network itself (what layers it has, how big) from that level's saved model, right there next to the log.
- **Export Model** — saves the current model to a single file you can back up or share.
- **Import Model** — loads such a file back in as that level's active model (the old one is backed up automatically, and it warns you if the file came from a different level).

Or from the command line:
```powershell
.venv\Scripts\Activate.ps1
python train.py basic                     # or any other level name — never two at once
python train.py doom_E1M1                 # a real DOOM level
python all_levels.py watch take_cover     # the one agent that plays 11 levels, on a level you pick
python watch.py basic                     # separate terminal, see it actually play, live
python watch.py basic --network           # the same, plus its network lighting up (or --brain)
python make_network_video.py basic        # save that as a video, in videos/
python watch_all.py --episodes 3          # watch every trained level, 3 rounds each, with a score table at the end
tensorboard --logdir logs/tensorboard     # reward/loss curves over time
python results.py                         # is each agent better than mashing buttons?
python record_human.py my_way_home        # play a level yourself, so an agent can copy you (item 8 below)
python export_model.py basic              # / import_model.py <file> --scenario basic
python ablation.py --scenario basic --timesteps 20000   # see "Future enhancements" #1/#2 below
```

## Where things live

- `envs/` — the Gymnasium environment setup: `common.py` puts the game together, `snapshot.py` reads what is happening in it, `reward_shaping.py` pays the bonuses, `agent_view.py` makes the picture the agent sees, and `doom_level_env.py` handles the full DOOM levels
- `train.py` and `watch.py` — train or watch one level: `python train.py basic`. The shared machinery lives in `train_common.py`
- `watch_all.py` — the "highlight reel": watches every trained level in turn (what the UI's Watch All button does)
- `levels.py` — everything that differs between levels, one entry each: rewards, training length, model file, description. To change or add a level, edit this file
- `train_ui.py` — the file you run to open the GUI, a wrapper around all of the above. Its code is in `ui_window.py` (what the window looks like) and `ui_actions.py` (what each button does)
- `model_io.py` + `export_model.py` / `import_model.py` — save a trained model to one file / load one back in (what the UI's Export/Import buttons run)
- `all_levels.py` — trains, scores or watches the one agent that plays 11 levels
- `ablation.py` — runs one level several times from scratch with different bonus settings and prints a table comparing them, using the "fair scorecard" from Future enhancement #1 below (already built)
- `train_ui.py`'s "Visualize Model" button draws a picture of the network's architecture (layers/shapes) straight from the trained model, not part of training itself
- `visualize_cnn_vision.py` — makes pictures of which parts of the screen the network pays attention to (see "What the CNN sees" in `README.md`)
- `network_view.py`, `network_window.py`, `brain_window.py` and `brain_shape.py` — draw the network as layers or as a brain while the agent plays
- `make_network_video.py` and `train_snapshots.py` — save that as a video, and train a new agent that keeps copies of itself, to film it learning
- `record_human.py` and `copy_human.py` — play a level yourself, then teach a new agent to copy you
- `results.py` — a table comparing each agent with players that have no skill at all
- `tests/` — automatic checks for the training code: `python -m unittest discover -s tests -t .`. GitHub also runs them on every pull request
- `models/latest/` — the one live model file per level (not included when you download the project from GitHub, so train a level or import a model first); `models/best/` — the best-scoring one so far; `models/backups/` — what Import replaced; `exports/` — default Export destination
- `wads/` — where to put `doom.wad` / `doom2.wad` if you own them (Freedoom is the built-in fallback)
- `CLAUDE.md` — much deeper technical writeup (gotchas already solved, performance tuning already applied, exact file responsibilities) if you want to go further

## The research behind it

**Want to learn how this works?** Open [`docs/reading_guide.html`](docs/reading_guide.html) in your browser. It shows what you see next to what the agent sees, on every level, and says what to read first. The short version:

This project is built on published research. In plain words, these are the papers we use:

- **How it learns:** [PPO](https://arxiv.org/abs/1707.06347) (2017) improves the agent in small, careful steps. [GAE](https://arxiv.org/abs/1506.02438) (2015) helps it work out which actions were better than expected. The "staying curious" bonus is used in a [2016 paper](https://arxiv.org/abs/1602.01783) from DeepMind, and "shrinking the numbers" is studied in [this one](https://arxiv.org/abs/2005.12729) from 2020.
- **How it sees:** the image network and the "four small grey pictures" idea come from DeepMind's [Atari agent](https://doi.org/10.1038/nature14236) (2015).
- **How it remembers:** [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (1997), used by the `_memory` agents.
- **How it copies you:** the idea goes back to [ALVINN](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html) (1988), a van that learned to steer by watching a person drive.
- **Why running out of time isn't dying:** [Time Limits in Reinforcement Learning](https://arxiv.org/abs/1712.00378) (2018).
- **How we look inside it:** hiding parts of the picture and tracing a signal backwards ([Zeiler & Fergus](https://arxiv.org/abs/1311.2901), 2014), finding the pixels that matter most ([Simonyan et al.](https://arxiv.org/abs/1312.6034), 2013), and a cleaner version of that ([Springenberg et al.](https://arxiv.org/abs/1412.6806), 2014).

The looking-inside and copying parts are written in this project. Most of the rest comes ready-made from the training library. `README.md` → "Research papers implemented here" has the full list and says where each one is used.

## What's next on the roadmap

Every level except the full DOOM maps has now had at least one try. Two changes, staying curious and shrinking the numbers, helped on most of them, so they're now switched on everywhere. Marking enemies and items for the agent (`_extra`) helped on all five levels where we compared it, and copying a person solved the maze in `my_way_home`. `python results.py` checks that each agent beats simple play. Now comes the big one: full DOOM levels. On `E1M1`, agents can already finish from the room before the exit room (see item 5 below), but starting further back made them forget what they'd learned. The latest try, one room further back again, finished 0 of 100 rounds. So that's the next thing to fix. Full levels are also where the deferred LLM-as-strategic-planner idea would slot in if revisited.

## Future enhancements (ideas on the shelf)

Things that could make the agent learn better or make experimenting easier, in plain terms. Items 1, 2, 3 and 9 to 13 are built. Item 4 is built with mixed results, item 6 is built and clearly helps, item 8 is built and solved one level, and items 5 and 7 are partly built.

1. **A fair scorecard. ✅ Built.** Right now the reward curve mixes the game's own score with the bonus points we add for hits, kills, exploring, etc. Change a bonus and the curve moves even if the agent plays exactly the same. Every training run now periodically plays a few test episodes with all bonuses switched off and records just the game's own score — like a standardised exam next to the homework marks (`training_utils.py`'s `UnshapedEvalCallback`, logged to TensorBoard and `logs/training_history.jsonl`).
2. **A "try the knobs" script. ✅ Built.** Instead of guessing bonus values one run at a time, `ablation.py` runs the same level several times with different bonus settings and prints a table comparing them on the fair scorecard above (`python ablation.py --scenario <level>`). It has now run start-to-finish once (on `basic`) and works, but that first test couldn't show anything: `basic` has no bonuses to compare and the run was far too short to learn. Try it on a level that actually uses bonuses, with at least 100k steps.
3. **Better default settings for PPO. ✅ Built.** The training library's defaults were designed for robot-simulation tasks, not pixel games. Training now uses the well-known "Atari recipe" instead (`train_common.PPO_HYPERPARAMS`): collect fewer frames per update, learn in bigger batches, do fewer passes over each batch, and slowly lower the learning rate over the course of training. Takes effect automatically the next time any level trains — nothing to turn on. It's called "Atari-style" because that's the benchmark suite (pixel screen → CNN → pick-one-of-a-few-buttons) these settings were originally tuned for in the PPO paper, and this project has that exact same shape.
4. **A memory for the maze levels.** The network sees only the last 4 frames — less than half a second of play. In `my_way_home` or `health_gathering_supreme` it needs to remember "I already checked that corridor." Adding a small memory unit (an LSTM) to the network could fix that. **Built, mixed first results:** add `_memory` to a level name (`python train.py my_way_home_memory`). One of three test agents reached the goal most of the time (0.68) and needed its memory to do it. The other two almost never got there. Copying a person first (item 8) has since worked much better, without any memory. On `health_gathering_supreme` a memory looks more promising: two of three agents beat the saved one.
   - **How it works:** the memory is a list of a few hundred numbers that the agent updates at every step and passes on to its next step. It's wiped when a new round starts. Nobody tells it what to store; training should strengthen whatever helps it find the goal (a green vest).
   - **Why try it:** without a memory, only one of six test agents that started from nothing did well in `my_way_home` (0.58), and the other five did worse than random button mashing (-0.03). It's a good guess rather than a sure thing, because the agent may also just find the goal too rarely to learn from it.
   - **What it costs:** slower training, one extra package (`sb3-contrib`), and starting from scratch, since agents without a memory can't be converted.
   - **How we'll know it worked:** three fresh agents, and all three have to clearly beat random button mashing.
5. **Start easy, get harder (curriculum).** A brand-new agent will never reach the exit of a full DOOM level, so it never learns that reaching the exit is the goal. Start at the lowest skill with short episodes (maybe near the exit), and raise the difficulty as it starts succeeding. **The first stages work on `doom_E1M1`.**
   - **How it works:** the agent learns the level backwards. First it starts right beside the exit switch and only has to press it. Then it starts in the room before, then further and further back, until it plays from the real start. After that, the monsters get harder.
   - **What could go wrong:** the map has a key and locked doors, and an agent that starts past a door never learns to fetch the key. It may also need a memory to find its way.
   - **How it's going:** starting beside the switch, all three test agents press it every time. Starting in the room before, they first got stuck at the door, so we added a stage that starts right at it. Now they finish from that room in 45, 31 and 48 of 52 tries, against 2, 17 and 2 before. Starting two rooms back didn't work yet: the agents finished only 4, 15 and 32 of 100 tries and forgot much of what they knew. Far from the exit, they rarely see the big reward for finishing, while fighting still pays. We then continued the best of those agents from one more room back, and it finished 0 of 100, even when it started in the exit room. So starting two rooms back has to work first.
6. **Show the network the HUD numbers directly. ✅ Built, and it clearly helps.** Add `_extra` to a level name (`python train.py health_gathering_extra`) and the network also gets its health, armor, ammo and weapon as numbers, plus markings showing where enemies and pickups are. That way it doesn't have to learn to read the on-screen digits from pixels. It beat the usual agent on all five levels where we compared them. On `defend_the_center` it scored about three times as much. We haven't tested the numbers and the markings separately, so we don't know which helps more.
7. **Groundwork for the LLM planner idea. 🔧 Partly built.** `python watch.py defend_the_line --episodes 3 --record` now saves these notes and pictures while you watch. Nothing reads them yet. The idea: before putting an LLM anywhere near the controls, just log a short text description of the game state (health, ammo, enemies in view, how much has been explored) plus a screenshot about every second while an agent plays. That gives real data to test planner prompts against offline, with no risk to training.
8. **Let a human show it the ropes first. ✅ Built, and it solved `my_way_home`:** three agents copied six minutes of a person playing, then practised, and now score 0.96 to 0.98 (the person: 0.97). That needed one more fix: exploring used to pay far more than reaching the goal, so agents wandered around instead. It didn't work for `deadly_corridor` and `predict_position` yet, where there was much less play to learn from. You play a level for 10–15 minutes (`record_human.py`), a new agent learns to press the buttons you pressed (`copy_human.py`), and *then* normal training takes over. Skips the long phase where the agent wanders into walls. You play under the agent's rules, one button at a time, so it can do everything you show it.
9. **Housekeeping for experiments. ✅ Built.** Short video clips of test episodes, a `--seed` option so runs are repeatable, and a simple results table. **The `--seed` part is built:** `python train.py basic --seed 0` (or the **Seed** box in the launcher) makes a fresh run repeatable — run it twice and the reward curves line up closely. Leave it blank for a random run. **The results table is built too:** `python results.py` shows each model's score next to players with no skill at all: one that does nothing, one that holds a single button, and one that mashes buttons at random. If a model can't beat those, it hasn't really learned. **And so are the videos:** `python make_network_video.py basic` films an agent together with its network.

10. **Make training faster. ✅ Built.** Training runs several copies of the game side by side, but the copies used to spend most of their time *waiting* — like a team where everyone pauses for a few hundredths of a second before each move. The cause was Windows' default timer, which only ticks about 64 times a second, so even a tiny wait could last a whole tick. Each copy now asks Windows for a faster timer. In a short test on Basic, the same training run took 49 seconds instead of 136. Nothing to turn on.
11. **Stop the startup freeze. ✅ Built.** Now and then a training run got stuck before it began, because two game copies starting at the same moment could pick the same secret name and get their messages mixed up. The copies now start one at a time. If one still gets stuck, training notices after 30 seconds and starts them all again.
12. **Make the fair scorecard really fair. ✅ Built.** The test episodes from item 1 used to have random monster placement, so the score jumped around. Now every test plays the same episodes, so scores can be compared. It's still only 5 episodes, so treat small differences with care. A model now has to beat the old best over 20 episodes before it's saved as the new best, so one lucky test isn't enough.
13. **Use less memory. ✅ Built.** Each of the 12 game copies used to load the whole machine-learning library, though it only needs the game. Now only the main training program loads it, so training takes about 2 GB of free memory instead of about 6 GB.

Items 6, 7 and 8 were flagged as the most interesting ones. 6 and 8 are now built, and the first part of 7 is too.
