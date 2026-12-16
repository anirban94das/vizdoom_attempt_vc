# Visualizing what the CNN sees

How to look inside the DOOM-playing network and produce images of what it responds to. It's built around the paper that started this line of work, followed by the methods that came after it and how each maps onto this project's network.

---

## The paper: Zeiler & Fergus (2014)

**Matthew D. Zeiler and Rob Fergus, "Visualizing and Understanding Convolutional Networks", ECCV 2014.** [arXiv:1311.2901](https://arxiv.org/abs/1311.2901)

### Why it mattered
In 2012 AlexNet won ImageNet by a huge margin, and nobody could say *why* it worked. CNNs were a black box: you could measure accuracy but not see what any layer had learned. Zeiler & Fergus built a way to take any neuron deep in the network and **project its activation back into pixel space**, producing an image of the input pattern that excites it. They used those pictures to find flaws in AlexNet, fixed them, and the fixed network (later called **ZFNet**) won ImageNet 2013. That's the paper's main point: visualization isn't decoration, it's a debugging tool.

### Technique 1: the deconvnet (the famous images)
To see what one feature-map unit responds to:
1. Run an image forward and pick one strong activation in some layer.
2. Zero every other activation in that layer.
3. Run it **backwards** down to the input, undoing each layer approximately:
   - **Unpool:** max-pooling throws away *where* the max was. During the forward pass they record "switches" (the location of each max) and put the value back there.
   - **Rectify:** pass the signal through a ReLU again, keeping only positive evidence.
   - **Filter:** apply the layer's **transposed** filters (the same learned weights, flipped), mapping from feature space back toward pixel space.
4. The result is an image-sized pattern: the parts of the input that unit "cares about".

What they found: **layer 1** learns edge and colour-blob detectors; **layer 2** corners and simple textures; **layer 3** more complex textures and repeated patterns (mesh, text); **layers 4–5** whole object parts (dog faces, wheels, legs), and those are fairly invariant to pose.

### Technique 2: occlusion sensitivity
They slid a grey square across the image and recorded, at each position, how much the correct class's probability dropped. That produces a heatmap showing which region the decision depends on. It answers a different question from the deconvnet. The deconvnet asks "what does this neuron like?"; occlusion asks "what does the *output* rely on?". It's how they showed the network really was looking at the dog, not the background.

### Other experiments in the paper
- **Feature evolution during training:** visualizing the same units at several training epochs showed that lower layers converge within a few epochs, while upper layers only settle after much more training.
- **Invariance:** they translated, scaled and rotated inputs and measured how features changed. Lower layers change a lot; upper layers are far more stable.
- **Architecture fix:** the layer-1 visualizations showed AlexNet's 11×11 stride-4 first layer producing "dead" filters and aliasing artifacts. Switching to 7×7 stride 2 fixed it. That one change was ZFNet.

---

## Mapping it onto this project's network

The policy is SB3's `CnnPolicy`, which uses **NatureCNN** (the DQN Atari network, Mnih et al. 2015):

| Layer | Op | Output | Receptive field on the 84×84 input |
|---|---|---|---|
| input | 4 stacked grayscale frames | 4×84×84 | — |
| conv1 | 32 filters, 8×8, stride 4, ReLU | 32×20×20 | 8×8 px |
| conv2 | 64 filters, 4×4, stride 2, ReLU | 64×9×9 | 20×20 px |
| conv3 | 64 filters, 3×3, stride 1, ReLU | 64×7×7 | 36×36 px |
| fc | linear → 512, ReLU | 512 | whole frame |
| heads | `action_net` (one logit per button combo) and `value_net` (one number) | — | — |

The paper's methods need three adaptations here:
1. **No max-pooling.** NatureCNN downsamples with strides, not pooling, so the deconvnet's "unpool with switches" step disappears. Reversing each layer becomes *rectify → transposed conv*, which is simpler than the paper's version.
2. **No classes.** "How much did the class probability drop?" becomes **"how much did this action's probability drop?"** (actor) and **"how much did the value estimate drop?"** (critic). The two answer different questions: the actor map shows what it reacts to, the value map shows what it thinks predicts reward.
3. **The input is 4 frames, not one image.** Every visualization has a separate channel per frame. Looking only at the newest frame hides the motion cues the network uses. Show all four frames, or at least the newest and oldest.

Also note the low resolution: 84×84 grayscale after downscaling from 160×120. Deconvnet reconstructions on a network this small and shallow look much blurrier than the crisp ImageNet figures in the paper. That's expected, not a bug.

---

## The methods that came after (and which to use)

| Method | Paper | Question it answers | Notes for this project |
|---|---|---|---|
| **Deconvnet** | Zeiler & Fergus 2014, [1311.2901](https://arxiv.org/abs/1311.2901) | What input pattern drives *this unit*? | Good for conv1/conv2 filters; less informative for the decision itself |
| **Occlusion sensitivity** | Zeiler & Fergus 2014 | Which *region* does the output depend on? | Slow (one forward pass per patch position) but model-agnostic and easy to trust |
| **Vanilla saliency (gradients)** | Simonyan, Vedaldi & Zisserman 2013, [1312.6034](https://arxiv.org/abs/1312.6034) | Which *pixels*, nudged slightly, change the output most? | One backward pass; noisy |
| **Guided backprop** | Springenberg et al. 2014, [1412.6806](https://arxiv.org/abs/1412.6806) | Same, but only positive evidence | Sharper pictures; see the sanity-check warning below |
| **Grad-CAM** | Selvaraju et al. 2016, [1610.02391](https://arxiv.org/abs/1610.02391) | Coarse class/action-specific heatmap from the last conv layer | Cheap; on conv3 it's a 7×7 map, so very coarse here |
| **Perturbation saliency for RL agents** | Greydanus et al. 2018, "Visualizing and Understanding Atari Agents", [1711.00138](https://arxiv.org/abs/1711.00138) | Where does the agent look, frame by frame, for actor and critic separately? | **The most directly relevant paper.** Same NatureCNN-style network on pixel games; blurs regions instead of greying them; produced videos of agents' attention and caught agents relying on the wrong cues |
| **t-SNE of the 512-d features** | Zahavy, Ben-Zrihem & Mannor 2016, "Graying the black box", [1602.02658](https://arxiv.org/abs/1602.02658) | How does the agent internally group game situations? | Collect fc activations over many frames, embed in 2D, colour by value or action |
| **Feature visualization (optimize the input)** | Olah, Mordvintsev & Schubert 2017, [Distill](https://distill.pub/2017/feature-visualization/) | What *ideal* input maximally excites a unit? | Synthesizes images from scratch instead of using real frames; needs regularization to look like anything |
| **Sanity checks** | Adebayo et al. 2018, "Sanity Checks for Saliency Maps", [1810.03292](https://arxiv.org/abs/1810.03292) | Is the map actually explaining the model? | Showed guided backprop barely changes when the weights are randomized, i.e. it often shows image edges, not model reasoning. Always compare against a randomly-initialized network. |

**Recommendation for this project:** start with **occlusion / perturbation saliency** (Zeiler & Fergus §4.2, Greydanus et al.) on the actor and critic separately. It's the easiest to trust and answers the most useful question: *what is the agent actually looking at when it chooses an action?*

---

## What it could show about our agents

These were predictions, written before any images were made. For the first two levels, see "First results" below:

- **`deadly_corridor` (collapsed policy):** this agent learned never to shoot and to run through the monsters' crossfire (see "A lesson in reward hacking" in `README_V_4_noobs.md`). If it isn't aiming, its actor saliency should sit on **corridor geometry** (walls, the vanishing point) rather than on enemies. Comparing it against a retrained agent that does shoot would make the reward hack visible in a picture. Such an agent exists since 2026-12-16 (about 5 kills per episode), but its images haven't been made yet.
- **`defend_the_line`:** an agent that kills ~11 enemies per round (the model at the time) should show actor saliency **on approaching enemies**, and the ATTACK probability should collapse when an enemy is occluded.
- **`health_gathering`:** the value map should light up around **medkits**, and possibly the health number on the HUD. That would be a sign the network has learned to read the status bar, which is exactly what Future enhancement #6 (the HUD vector) would make unnecessary.
- **Feature evolution (Zeiler & Fergus's training-time experiment):** run the same visualizations on exported snapshots from early and late in training (`export_model.py`) to see when enemy detectors appear.

---

## Tools

Both scripts are in this repo.

**The techniques** are in `visualize_cnn_diagnostics.py`: deconvnet reconstruction (incl. top-k strongest activations), occlusion sensitivity for each action's probability and the value estimate, and vanilla/guided saliency, for an SB3 NatureCNN `CnnPolicy`.

**The DOOM side** is `visualize_cnn_vision.py`. It imports `visualize_cnn_diagnostics.py` and calls its functions:
- `build_from_saved_model`
- `deconv_reconstruct` / `plot_deconv`
- `occlusion_sensitivity` / `plot_occlusion`
- `saliency_map` / `plot_saliency`

It adds the DOOM-specific parts:
- **Scenario lookup:** any scenario key, or `doom_<MAP>`, resolves to its env and its `models/latest/` file.
- **The agent plays to the frame:** for `--warmup-steps N` steps, so the frame is a situation it actually reaches rather than a random one.
- **Button names:** `ATTACK`, `MOVE_LEFT`, ... in the plots instead of "action 3".

```powershell
python visualize_cnn_vision.py --scenario defend_the_line --warmup-steps 30          # -> docs/cnn_vision/defend_the_line/
python visualize_cnn_vision.py --scenario basic --technique occlusion saliency guided
```

With the same seed and model, the captured frame is reproducible. Verified 2026-12-11: the occlusion and deconv images it produces are pixel-identical to an earlier run on the same frames.

### First results

The generated images are in `docs/cnn_vision/<level>/` and explained in `README.md` → "What the CNN sees". In short:
- **basic:** the decision to move depends on the monster's position.
- **defend_the_line** (the earlier model that only fired, not the one retrained on 2026-12-16)**:** ATTACK depends on the band where enemies stand.
- **The collapsed deadly_corridor model:** outputs MOVE_FORWARD with P=1.000, and hiding any part of the frame barely changes it. The prediction above (that it would look at walls instead of enemies) turned out to be an understatement: it barely looks at anything. (This is the ~2M-step model from before the 2026-12-11 retrain, which also ended up never shooting. The model saved since 2026-12-16 does shoot.)

---

## Further reading, in order

1. Zeiler & Fergus 2014: the original; read §2.1 (deconvnet), §4 (visualizations) and §4.2 (occlusion).
2. Greydanus et al. 2018: the same ideas applied to RL agents on pixel games, which is the closest match to this project.
3. Adebayo et al. 2018: read before trusting any gradient-based map.
4. Olah et al. 2017 (Distill), plus the follow-up "The Building Blocks of Interpretability" (Distill 2018): the most readable modern overview, with interactive figures.
