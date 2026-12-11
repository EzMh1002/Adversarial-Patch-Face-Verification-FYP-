# Running the pipeline

Implementation of the experiment in Chapter 4 of the thesis: a pre-trained
FaceNet verification pipeline, adversarial-style patches applied under 27
controlled conditions, two training-free patch localisers, two generative
inpainting backends, and the four defense combinations C1 to C4.

Nothing here is trained. FaceNet, LaMa and DeepFill v2 run from fixed public
checkpoints, and both localisers are image-analysis procedures with no fitted
parameters. That is the basis of the argument in Section 3.7.1 that the
evaluation is not circular.

## Run it in VS Code

Open this folder in VS Code (`File > Open Folder`), install the recommended
Python extension when prompted, then use **Terminal > Run Task**:

| Task | What it does |
|---|---|
| **1: Set up environment** | creates `.venv` and installs everything. Run once, first. |
| **2: Check environment** | reports what is present and what is missing |
| **3: Run everything** | all nine stages. This is the default build task, so **Ctrl+Shift+B** runs it. |
| Run a single stage... | pick one stage from a dropdown |
| Quick run (small subset) | fewer pairs, to confirm things work before a full run |
| Run tests | the 17 unit tests |

The Run and Debug panel (**Ctrl+Shift+D**) has the same entries with the
debugger attached, so you can set a breakpoint anywhere in `src\fyp_ums\` and
step through a stage. `.vscode\settings.json` already points the interpreter at
`.venv` and puts `src` on the path, so `import fyp_ums` resolves in the editor
and in any terminal VS Code opens.

## Run it without VS Code

Double-click **`run_all.bat`**. It creates the environment if needed, checks it,
runs all nine stages, and writes everything to `outputs\run.log`, which you can
open while the run is in progress.

The equivalent by hand:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.venv\Scripts\python.exe scripts\check_environment.py
.venv\Scripts\python.exe -m fyp_ums.cli all
```

`check_environment.py` names anything missing and the command that fixes it, so
run it first whenever something fails.

## Models and data

Download LFW deep-funneled and point `LFW_ROOT` (or `data\lfw_root.txt`) at it. `scripts\download_models.py` fetches the FaceNet and LaMa checkpoints. Clone the DeepFill v2 PyTorch source into `external\deepfillv2-pytorch`; its checkpoint needs one manual download:

### DeepFill v2 checkpoint

The checkpoint is hosted on Google Drive rather than at a direct
URL, so it cannot be scripted.

1. Open <https://drive.google.com/u/0/uc?id=1fTQVSKWwWcKYnmeemxKWImhVtFQpESmm&export=download>
2. Save the file as
   `external\deepfillv2-pytorch\pretrained\states_tf_celebahq.pth`
3. Re-run, or just the affected combinations:
   `.venv\Scripts\python.exe -m fyp_ums.cli reconstruct --combinations C1,C3`

That is the CelebA-HQ checkpoint, which suits face images. The Places2
checkpoint on the same page is for general scenes and is the wrong choice here.

Either checkpoint layout works: the loader inspects the weight names and picks
the matching network class, because the TensorFlow-converted weights
(`states_tf_*.pth`) fit a different class from the fine-tuned ones
(`states_*.pth`).

Until the file is there, **C1 and C3 are skipped and the run still completes**
with C2 and C4. The comparison table reports what ran and the log names what
did not.

## Pipeline stages

Use `all`, or run one at a time. Each stage reads the previous stage's files
from disk, so any stage can be re-run on its own.

| Stage | What it does | Main output |
|---|---|---|
| `make-pairs` | identity-disjoint 70/15/15 split, balanced pairs | `data\pairs\*.csv` |
| `baseline` | clean verification, threshold selected on validation | `clean_*.csv`, `threshold.json` |
| `make-patches` | renders the nine patch files | `patches\*.png` |
| `tune` | selects detector constants on the validation split | `detector_params.json` |
| `apply-patches` | pastes patches, writes ground-truth masks | `outputs\patched_images\`, `outputs\masks\ground_truth\` |
| `optimise-patches` | optimises a patch against FaceNet for each pair (9 more conditions) | `optimised_attack.csv`, rows added to `patched_index.csv` |
| `attacked` | verification on patched pairs | `attacked_pairs.csv` |
| `detect` | entropy-inspired and PAD-inspired localisation | `outputs\masks\predicted\`, `detection.csv` |
| `reconstruct` | inpainting for C1 to C4 | `outputs\reconstructed\`, `reconstruction.csv` |
| `defended` | verification on reconstructed pairs | `defended_pairs.csv` |
| `compare` | final comparison table, overall and per patch family | `final_comparison.csv`, `final_comparison_by_family.csv` |

### The optimised patch attack

`optimise-patches` adds a fourth patch family, `optimised`, at the same three
sizes and three positions. For every selected pair it optimises the patch pixels
by gradient descent through FaceNet (white box): genuine pairs are attacked by
dodging (push the distance above the threshold), impostor pairs by
impersonation (pull it below). Settings are `ATTACK` in `config.py`: Adam,
learning rate 0.05, at most 200 steps, a margin of 0.10 beyond the threshold,
2-pixel jitter of the face crop, and a check with the real verification
pipeline every 10 steps that stops as soon as the decision has changed.

The detector constants are still tuned on the three simulated families only,
so for the detectors the optimised family is a held-out patch family.

Each finished optimisation is written to `optimised_attack.csv` straight away.
If the run stops, starting it again reuses those patches instead of optimising
them again (pass `--fresh-attack` to redo them all).

Smaller run while testing:

```powershell
.venv\Scripts\python.exe -m fyp_ums.cli baseline --limit-val 500 --limit-test 500
.venv\Scripts\python.exe -m fyp_ums.cli apply-patches --pairs-per-condition 5
```

`--reconstructor opencv_debug` swaps in classical inpainting to smoke-test the
plumbing. It is never reported as a defense result: classical inpainting was
rejected as insufficient at the proposal stage.

## Parameters

Every constant lives in `src\fyp_ums\config.py` — split ratios, patch variables,
both detectors' starting parameters, mask dilation, the random seed. This is the
file Table 4.10 is transcribed from. Nothing is hard-coded elsewhere, and the
full parameter set is written into `outputs\results\threshold.json` on every run.

### Which constants are chosen, and on what

Two different things happen here and Section 4.6 depends on the difference.

The **verification threshold** is chosen by the `baseline` stage as the value
that maximises accuracy on the clean validation pairs. It is then frozen and
applied to the test split.

The **detector constants** — the threshold percentile, the entropy radius and
quantisation, the four fusion weights — are chosen by the `tune` stage. It
builds its own patched set from *validation* pairs, sweeps both localisers over
it, and writes the winner to `outputs\results\detector_params.json`. The
`detect` stage reads that file and applies the frozen values to the test split.
The test split is never read during tuning and no test output is written.

The dataclass defaults in `config.py` are the starting values from the two
source methods, not the operating values. If `detector_params.json` is absent
the defaults are used and `config.PARAMS_ARE_TUNED` is False, so any run says
plainly which of the two it was. Delete the file to go back to the defaults.

Selection maximises **the worst patch type's IoU**, not the mean. A defense is
only as strong as its weakest case, and maximising the mean lets a configuration
win by being excellent on noise patches and useless on the other two — which is
exactly the failure this experiment exists to expose.

### What the tuning found

The sweep also records an ablation of the four PAD proxies, each run alone
through the same thresholding. The JPEG recompression residual is the only one
of the four that responds to all three patch types; local variance, edge
inconsistency and neighbouring contrast each respond to at most one. Equal
weighting therefore helps on noise patches and dilutes the useful signal on the
others, which is why the weights are selected rather than assumed.

The entropy-inspired localiser is a different matter, and no parameter fixes
it. Measured against the entropy distribution of the face region, noise patches
sit at the 96th–97th percentile, naturalistic patches at the 47th–76th, and
face-like patches at the 26th–59th. Only the first is an outlier. A threshold
on local entropy — high, low, or two-sided — cannot isolate something sitting
in the middle of the distribution it is thresholding. Entropy-based
localisation works against high-frequency patches and is blind to smooth ones,
and that is a property of the cue rather than of the parameters.

## Implementation notes

**The dataset is LFW deep-funneled**, the aligned variant, not the original
`lfw.tgz`. Same identities and images, pre-aligned.

**Localisation searches inside the face box.** A patch covering 30% of the face
width is only about 1.5% of a 250x250 image, so a percentile threshold over the
whole image is dominated by hair and background. The search is restricted to the
MTCNN face box, which uses no information the pipeline does not already have.
Set `restrict_to_face = False` in `config.py` to search the whole image.

**Patches are rescaled with nearest-neighbour resampling.** Bicubic downscaling
averages a noise patch into a flat grey block, silently turning a
high-frequency patch into a smooth one. A unit test covers this.

**Reconstruction is composited back over the original.** Both inpainting models
resize internally and return an image whose unmasked pixels differ from the
input. A defense should only repair the region it identified. Without the
composite, SSIM against the clean reference measures resizing artefacts: on a
test image it reads 0.62 uncomposited and 0.998 composited.

## Confidence intervals

The clean baseline is 8,350 independent test pairs. The patched evaluation is
not: it applies all 27 conditions to the same small set of source pairs, so 540
rows come from 20 pairs. A Wilson interval on the row count would treat those
repeats as independent evidence and report an interval roughly five times too
narrow.

`final_comparison.csv` therefore carries both `n_rows` and `n_distinct_pairs`,
and its interval is a cluster bootstrap that resamples whole source pairs. With
one row per pair this reduces to an ordinary bootstrap, so the clean baseline is
treated consistently with everything else.

Raise `PAIRS_PER_CONDITION` in `config.py` to widen the design rather than the
interval. The cost is linear in the reconstruction stage, which is the slow one.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

Tests over the metric arithmetic, patch placement and mask geometry, the
localisation post-processing, the embedding cache, the clustered interval, the
tuning sweep and the decision logic of the optimised attack. They need no dataset, no FaceNet weights and no inpainting
models.

## Layout

```
.vscode/               tasks, launch configs, interpreter and path settings
run_all.bat            one-click alternative: set up, check, run
src/fyp_ums/
  config.py            every tunable constant
  data.py              dataset scan, identity-disjoint split, pairs
  facenet.py           MTCNN alignment, InceptionResnetV1 embeddings
  patches.py           patch rendering and application, ground-truth masks
  detectors.py         entropy-inspired and PAD-inspired localisation
  reconstruct.py       LaMa, DeepFill v2, and the debug baseline
  tuning.py            the validation sweep that selects detector constants
  metrics.py           verification, localisation, reconstruction metrics
  pipeline.py          the nine stages
  cli.py               command line entry point
scripts/
  setup.ps1            creates .venv and installs everything
  check_environment.py diagnoses a broken setup
  download_models.py   re-fetches the checkpoints if they go missing
external/              DeepFill v2 source
models/                FaceNet and LaMa weights
data/lfw_root.txt      where the dataset lives
outputs/               results, written by the run
```
