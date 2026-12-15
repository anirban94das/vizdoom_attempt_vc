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
This opens a window where you pick a level, edit the reward-shaping values and click
buttons to start or stop training, watch the agent, visualize the model, or export and
import models. Behind each button it runs the same scripts listed below.

## 4. Train an agent

```powershell
python scenarios/train_basic.py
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
- If a game engine gets stuck while starting, the run prints an error after 30 seconds and
  restarts its workers by itself, up to 3 times. You don't need to do anything.

Other scenarios work the same way. Each one has its own script in `scenarios/`:
```powershell
python scenarios/train_defend_the_line.py
python scenarios/train_deadly_corridor.py
python scenarios/train_health_gathering.py
# ...and so on: one train_*.py for each scenario in scenarios/
```
`deadly_corridor` and `health_gathering_supreme` start from another trained model when
they have no model of their own. If that file is missing, they stop with an error. Add
`--no-warm-start` to train from scratch instead. The saved `deadly_corridor` model only
runs forward, and with the current rewards a new one may too (see "Running past the
enemies pays" in README.md). If you still want to retrain it, move the old one out of
`models/latest/` first:
```powershell
python scenarios/train_deadly_corridor.py --no-warm-start
```

Full DOOM levels use one script with the map as a parameter:
```powershell
python scenarios/train_doom_level.py --map E1M1 --skill 3
```

Useful flags that every train script accepts:
```powershell
python scenarios/train_basic.py --seed 0                        # a repeatable run
python scenarios/train_deadly_corridor.py --kill-reward-bonus 30  # change a reward-shaping value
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
python scenarios/watch_agent.py                   # basic.wad
python scenarios/watch_agent_defend_the_line.py   # same name pattern for each scenario
python scenarios/watch_agent_doom_level.py --map E1M1
```
This opens a game window and plays with the saved model. Before each episode it loads
the newest checkpoint again, so you can leave it running next to training and watch
the agent improve. Add `--episodes 3` to stop after 3 episodes. Without it, it runs
until you press Ctrl+C.

To play every level that has a trained model, one after another, and print a final
score table:
```powershell
python scenarios/watch_all.py --list          # show which levels have a model
python scenarios/watch_all.py --episodes 3
```

## 7. Extras

```powershell
# Save a trained model as one shareable file, or load one back
# (the old model is backed up to models/backups/)
python export_model.py basic --out exports/basic_v1.zip
python import_model.py exports/basic_v1.zip --scenario basic

# Go back to the best-scoring model if later training made the agent worse
python import_model.py models/best/ppo_basic.zip --scenario basic

# See which parts of the screen the CNN pays attention to
# (writes images to docs/cnn_vision/<scenario>/)
python visualize_cnn_vision.py --scenario basic --warmup-steps 4

# Compare reward-shaping settings with short training runs from scratch
# (never touches models/latest/)
python ablation.py --scenario deadly_corridor --timesteps 20000

# Run the tests
python -m unittest discover -s tests -t .
```

CLAUDE.md and README.md have the full details for each script.
