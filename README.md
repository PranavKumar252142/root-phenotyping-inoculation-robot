# Root phenotyping and inoculation robot

Measure the primary root of every seedling on a Petri dish photo, find its root tip, and steer a pipette robot
to drop an inoculum on each tip. This repository is the public version of a project I did in my second year of
Applied Data Science & AI at Breda University of Applied Sciences (Block B, Computer Vision & Robotics, 2026-27).

![One synthetic plate through the pipeline](docs/pipeline_example.png)

## The problem

Plant scientists grow thousands of seedlings on agar plates in automated phenotyping systems and photograph
them every day. Two jobs around those photos are slow by hand:

- **Measuring the primary root.** Its length is a phenotype: it shows how a plant's genotype and its
  environment (nutrients, stress, microbes) affect growth.
- **Inoculating the roots.** To study plant–microbe interactions, a drop of a microbial suspension goes on
  each root tip, precisely and for hundreds of plants.

My system does both: a computer vision pipeline measures the primary root of each of the five seedlings on a
plate and finds its tip, and a controller drives a pipette robot to every tip to drop the inoculum.

## What is not in this repository, on purpose

The original project used a client's plate photos and labels. To protect them, this repository contains
**none** of the client's images, labels, metadata or sample identifiers, no screenshots or outputs that show
them, **no model weights trained on them**, and none of the course's own code or its robot simulator. Every
image and every model here comes from synthetic plates that the code draws itself. The only exception the
course allows are the two GIFs of my robot inoculating root tips in the course simulation (see Results); they show
the simulation only.

## Approach

**Computer vision** (`src/rootpheno/`), the same steps as my course pipeline, simplified:

1. `dish.py`: find the Petri dish with classical computer vision (Otsu threshold, opening, largest bright
   region) and crop it to a square.
2. `model.py`, `train.py`: a U-Net predicts root, shoot and seed masks; trained with BCE + Dice loss on
   256 px patches, three in four centred on a plant so the thin roots are not drowned out.
3. `measure.py`: find the five plants (shoot or seed blobs near the sowing row, matched to the five sowing
   positions), thin the root mask to a skeleton and bridge small gaps, give every skeleton pixel to the plant
   whose root start is nearest along the skeleton, and measure each primary root as the longest shortest path
   from its start (Dijkstra). The far end of that path is the root tip.
4. `pipeline.py`: a folder of photos in, one CSV row per plant out: length in pixels and the tip's position.

**Robot control** (`src/rootpheno/robot/`):

1. `inoculate.py`: convert each root tip from photo pixels to robot coordinates with a plate calibration.
2. `pid.py`: my PID controller from the course, one PID per axis with the gains I tuned there: the D term on
   the measured velocity, anti-windup on the integral, and a feed-forward that holds the z axis up.
3. `gantry.py`: a small 3-axis gantry simulator I wrote for this demo, with motor dynamics of the same order
   as the ones I measured on the course's digital twin (top speed 0.5 m/s, breakaway voltage about 0.6 V).
4. The pipette drops when it is within 0.3 mm of the tip and slower than 1 mm/s.

## Results

### This repository (synthetic plates)

| | Result |
|---|---|
| Root F1 on 24 synthetic validation plates (best epoch) | 0.968 |
| Primary root length on 12 synthetic test plates (60 plants), mean sMAPE | 8.7 % |
| ... roots of 100 px or longer / shorter than 100 px | 4.7 % / 13.0 % |
| Root tip, median distance to the true tip | 0.6 px |
| Inoculation of 57 root tips with the PID controller: mean drop error / 90th percentile | 0.28 mm / 0.30 mm |
| Mean time per root tip, settled within the limits | 0.76 s, 57 of 57 |

The young seedlings are the hardest, as in the real project: one tiny seedling is missed completely, which
costs a 200 % error on its own.

<p><img src="docs/lengths.png" alt="Measured against true primary root length" width="380">
<img src="docs/robot_path.png" alt="Top view of the pipette's path to 57 root tips" width="380"></p>

### The original course project (client data, numbers only)

| | Result |
|---|---|
| Root segmentation (U-Net, ResNet-18), mean F1 on 4 hidden test images | 0.896 |
| Final pipeline: 12 U-Nets with an EfficientNet-B4 encoder, a learned root start and a model for young seedlings; sMAPE on 722 local plants, weighted by growth stage like the test plates | 4.83 % |
| Same pipeline, public Kaggle leaderboard (15 plants) | 6.79 % |
| PID controller, positioning error (90th percentile) and median settling time | 0.060 mm, 0.52 s |
| Reinforcement learning controller (PPO), same measures | 0.148 mm, 0.67 s |
| Integrated system in simulation: mean drop error with PID / RL, root tips missed | 0.19 mm / 0.13 mm, 0 of 44 |

I recommended the PID controller, approaching each tip from above: its landing did not depend on when the
robot decided to drop, and it never overshot the way the RL controller sometimes did (up to 14.5 mm).

| PID controller | RL controller |
|---|---|
| ![PID inoculation in the course simulation](docs/pid_inoculation.gif) | ![RL inoculation in the course simulation](docs/rl_inoculation.gif) |

## How to run it

You need [uv](https://docs.astral.sh/uv/). A GPU is optional: the demo runs on a CPU in about a minute.

```bash
uv sync                      # create the environment from uv.lock
uv run rootpheno demo        # make 12 synthetic test plates, measure them with models/root_unet.pt,
                             # score the lengths and inoculate the root tips (results/ and docs/)
```

To train the model from scratch:

```bash
uv run rootpheno data        # 160 training, 24 validation and 12 test plates in data/synthetic
uv run rootpheno train       # 30 epochs; 3 to 6 minutes on a laptop GPU, well over half an hour on a CPU
uv run rootpheno measure     # measure the test plates and score them against the true lengths
uv run rootpheno inoculate   # drive the simulated pipette to every measured root tip
```

`uv run rootpheno measure --images <folder> --out <csv>` measures any folder of plate photos (PNG).

Training overwrites `models/root_unet.pt` (use `--model` for another file), and a new run gives somewhat different
scores than the table above, which belongs to the committed model. On Windows, `uv sync` installs the CPU version of
PyTorch; to train on an NVIDIA GPU there, install a CUDA build in the environment
([pytorch.org](https://pytorch.org/get-started/locally/)) and add `--no-sync` to `uv run`.

## Data

All data is synthetic, drawn by `src/rootpheno/synthetic.py` from fixed random seeds, so `uv run rootpheno
data` recreates exactly the same plates. Each plate has a dish on a dark background, five seedlings in a row
(seed, shoot, a primary root that grows down with gravity, lateral roots on older plants), condensation
drops, blur and sensor noise, three masks (root, shoot, seed) and a table of true root lengths and tips. The
data falls under the same MIT licence as the code. `data/` and `results/` are not committed; the trained
model `models/root_unet.pt` (trained on synthetic plates only) and its training log are.

## Limitations

- Synthetic plates are simpler than real photos: real roots are fainter, condensation is heavier, and the
  plants vary more. The scores above show that the code works, not how well it would work on real plates.
- The pipeline assumes five plants in fixed sowing positions and roots that grow down; it does not separate
  two roots that cross, and very young seedlings are measured least accurately.
- `gantry.py` is a simple model of a pipette robot, not a real one: a real robot needs a calibration of the
  plate's position on the deck before its droplets land where the photo says.

## Repository layout

```
src/rootpheno/            the package (dish, model, train, measure, pipeline, synthetic, figures, cli)
src/rootpheno/robot/      gantry simulator, PID controller, inoculation loop
models/root_unet.pt       U-Net trained on synthetic plates, and root_unet.csv (its training log)
docs/                     figures and GIFs used in this README
```

## AI use

I used Claude (Anthropic) to help write the code and this README, in the way my course allows (full AI use
with human oversight). I ran and checked everything, and the design follows my own course work.

## Licence

MIT, see [LICENSE](LICENSE).
