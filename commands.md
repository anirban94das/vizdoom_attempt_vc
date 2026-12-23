# Commands: how to run this project

A short guide to running this project on Windows from PowerShell. Run every command
from the repo root (the folder that holds this file). The scripts use
relative paths such as `models/`, `logs/` and `configs/`, so they break if you start
them from another folder.

## 1. One-time setup

```powershell
.\setup_env.bat
```
This creates `.venv` with Python 3.14 (through the `py` launcher) and installs
`requirements.txt`, which holds vizdoom, gymnasium, stable-baselines3, CUDA torch,
tensorboard and the other dependencies. If `requirements.txt` hasn't changed since the
last successful install, it skips reinstalling. From Git Bash or WSL, run `./setup_env.sh`.

To install by hand instead:
```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Activate the venv (once per terminal)

```powershell
.venv\Scripts\Activate.ps1
```
Once the venv is active, `python` means the project's Python 3.14 and its packages,
not your global install. If PowerShell refuses with "running scripts is disabled", run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

## 3. The easy way: the desktop launcher

```powershell
python train_ui.py
```
This opens a window where you pick one of 14 levels, edit the reward-shaping values and click
buttons to start or stop training, watch the agent, visualize the model, or export and
import models. Behind each button it runs the same scripts listed below.

## 4. Train an agent

```powershell
python train.py basic
```
This trains a PPO agent with a CNN policy on `basic.wad`, the simplest scenario: shoot
the one monster. It runs 12 game copies in parallel and trains for 100k steps. It
saves to `models/latest/ppo_basic.zip` about every 10k steps.

- **It resumes automatically.** If that model file already exists, training continues
  from it and adds another 100k steps. To start over, move or delete the file first.
- **The best model is kept too.** Every 50k steps the agent is scored without bonus
  rewards, and the best one so far is saved in `models/best/` (see section 7 to restore it).
- **Run only one training script at a time.** Each one starts 12 worker processes, and
  two at once fight over the 8 CPU cores.
- **Have about 3 GB of memory free first.** Training takes about 2 GB of it.
- If a game engine gets stuck while starting, the run prints an error after 30 seconds and
  restarts its workers by itself, up to 3 times. You don't need to do anything.

Every other level works the same way; only the name changes:
```powershell
python train.py defend_the_line
python train.py health_gathering
```
The levels are `basic`, `simpler_basic`, `rocket_basic`, `basic_audio`, `deadly_corridor`,
`defend_the_center`, `defend_the_line`, `health_gathering`, `health_gathering_supreme`,
`my_way_home`, `predict_position` and `take_cover`.

Before training `rocket_basic`, move `models/latest/ppo_rocket_basic.zip` away if you
have one from before 2026-12-16: it's a copy of the `simpler_basic` model, and training would
continue from it.

`deadly_corridor` and `health_gathering_supreme` start from another trained model when
they have no model of their own. If that file is missing, they stop with an error. Add
`--no-warm-start` to train from scratch instead. A `deadly_corridor`
model from before 2026-12-16 only runs forward. The rewards now pay for fighting, so to
train one that shoots, move the old one out of `models/latest/` first:
```powershell
python train.py deadly_corridor --no-warm-start
```

Full DOOM levels are named after their map, `doom_E1M1` to `doom_E4M9` and `doom_MAP01` to `doom_MAP32`:
```powershell
python train.py doom_E1M1 --skill 3
```

`doom_E1M1` can also be learned backwards from its exit, in this order. Each stage continues from
the model of the one before it. This only works with the bundled Freedoom map:
```powershell
python train.py doom_E1M1_stage1
python train.py doom_E1M1_door
python train.py doom_E1M1_stage2
```
`doom_E1M1_stage3` and `doom_E1M1_stage4` start further back, but training on them made the
agents worse, so stop at stage 2 for now.

One agent can also play all 11 screen levels. `train` keeps `defend_the_line` aside to test it on
(`--hold-out ""` trains on all 11) and continues from the saved agent if there is one; give a new
file with `--model` to start fresh:
```powershell
python all_levels.py train --seed 0 --model models/latest/my_all_levels.zip  # a fresh agent
python all_levels.py score
python all_levels.py watch defend_the_line
```

Any level can also train an agent that gets more than the plain screen. Each one is a separate
model, and the same name works for `watch.py` and the other scripts unless noted:
```powershell
python train.py health_gathering_extra   # enemies and pickups marked, plus health, armor, ammo and weapon
python train.py my_way_home_memory       # remembers what it saw earlier in the episode
```
`_extra` doesn't work with `basic_audio`. README.md → "What the agent sees" compares them.

Useful flags:
```powershell
python train.py basic --seed 0                        # a repeatable run
python train.py deadly_corridor --kill-reward-bonus 30  # change a reward-shaping value
```
Every level trains with an entropy bonus and reward normalization, which helped on most levels.
To go without them, add `--ent-coef 0 --no-normalize-reward`. A model you
continue keeps the reward scaling it was trained with, so the second flag only affects new models.

### Teach an agent by playing yourself
Play the level for 10 to 15 minutes. The keys are printed when it starts; `R` restarts an
episode without saving it and `Esc` stops:
```powershell
python record_human.py my_way_home
```
Then let a new agent copy you, watch it, and train it further:
```powershell
python copy_human.py my_way_home
python watch.py my_way_home --model models/human/ppo_my_way_home.zip
python train.py my_way_home --from-human
```
`--from-human` only works while the level has no trained model in `models/latest/`. Recordings
add up in `recordings/my_way_home/`, so you can play in several sessions. Delete a file to
remove that episode.

How much you play matters. 41 good rounds (6 minutes) were enough for `my_way_home`, but 14 rounds
of `deadly_corridor` and 10 hits in `predict_position` weren't. `--min-score` leaves out bad rounds:
```powershell
python copy_human.py deadly_corridor --min-score 2000
```

## 5. Watch training progress (TensorBoard)

In a second terminal, with the venv activated:
```powershell
tensorboard --logdir logs/tensorboard
```
Then open http://localhost:6006. Check `rollout/ep_rew_mean` (the reward per episode,
which should go up) and `eval/mean_reward_unshaped` (the game's own score without the
bonus rewards, which is the fairer number). Past runs are summarized in
`logs/training_history.jsonl`.

## 6. Watch the agent play

```powershell
python watch.py basic
python watch.py defend_the_line
python watch.py doom_E1M1
```
This opens a game window and plays with the saved model. Before each episode it loads
the newest checkpoint again, so you can leave it running next to training and watch
the agent improve. Add `--episodes 3` to stop after 3 episodes. Without it, it runs
until you press Ctrl+C.

The picture is large and smooth, except on `basic_audio`. That takes a second copy of the
game, so if your computer struggles, go back to the small picture:
```powershell
python watch.py health_gathering --no-hd
```

To also see the agent's network light up while it plays, in a second window (in the UI: the
"Game only" box next to Watch Agent). `--network` draws it layer by layer, `--brain` as a brain that
you can turn with the mouse:
```powershell
python watch.py defend_the_line --network
python watch.py defend_the_line --brain
```

To save that as a video (`videos/<level>.mp4`; takes several seconds per second of video):
```powershell
python make_network_video.py defend_the_line
```

To film an agent learning, train a new one that keeps copies on the way, then show them side by
side. Your saved models aren't touched, but don't run it next to other training:
```powershell
python train_snapshots.py basic --keep 25000 --timesteps 100000
python make_network_video.py basic --models models/snapshots/basic/0.zip models/snapshots/basic/25000.zip models/snapshots/basic/100000.zip
```

To also save what the agent sees and does, about once a second, to `logs/trajectories/`:
```powershell
python watch.py defend_the_line --episodes 3 --record
```

Then ask a small local language model what it would order at each moment, and
how long it takes (needs Ollama, or LM Studio with `--url http://localhost:1234/v1`):
```powershell
ollama pull qwen2.5:1.5b
python llm_planner.py --model qwen2.5:1.5b    # the newest recording
python llm_planner.py --rules-only            # no model, only the simple rules
```

To play every level that has a trained model, one after another, and print a final
score table:
```powershell
python watch_all.py --list          # show which levels have a model
python watch_all.py --episodes 3
python watch_all.py --levels deadly_corridor,take_cover   # only these levels
```

## 7. Extras

```powershell
# How good is each model, compared with doing nothing, holding one button or random play?
python results.py
python results.py --measure basic    # play the game to update a level (not while training)

# Save a trained model as one shareable file, or load one back
# (the old model is backed up to models/backups/)
python export_model.py basic --out exports/basic_v1.zip
python import_model.py exports/basic_v1.zip --scenario basic

# Go back to the best-scoring model if later training made the agent worse
python import_model.py models/best/ppo_basic.zip --scenario basic

# See which parts of the screen the CNN pays attention to
# (writes images to docs/cnn_vision/<scenario>/, replacing the ones README.md shows;
# add --out-dir some_folder to keep those)
# (not for basic_audio, _extra or _memory)
python visualize_cnn_vision.py --scenario basic --warmup-steps 4
# one colourful picture with every button (actions.png)
python visualize_cnn_vision.py --scenario deadly_corridor --technique actions --warmup-steps 56 --seed 1

# Take the pictures in docs/reading_guide.html again (all levels, or the ones you name)
python make_guide_pictures.py

# Which neurons shoot and which move? Switches them off to find out (about a minute)
python find_neurons.py

# Compare reward-shaping settings with short training runs from scratch
# (never touches models/latest/)
python ablation.py --scenario deadly_corridor --timesteps 20000

# Run the tests (GitHub also runs them on every pull request)
python -m unittest discover -s tests -t .
```

CLAUDE.md and README.md have the full details for each script.
