# Implementation

Run commands from the repository root in Bash. [Source commits](../configs/sources/commits.json) identify the original collections. The [artifact index](../artifacts/index.jsonl) records the repository, revision and destination for downloads. Private assets require the reader's own GitHub access.

## Data

| Collection | Unit and use |
|---|---|
| Native critic | Each saved state has four candidate five-step prefixes. The released fit used 826 natural starts from 348 families, plus 29 C and 56 E controlled groups. Checkpoint selection used 168 natural states. The wider catalog also contains seven later training starts, 11 inspected development starts, 260 historical validation groups and 36 historical E test groups. |
| Direct motor | 28 single-gap E demonstrations supply 14,852 overlapping ten-step windows. Another 2,032 natural windows come from 588 starts in 308 families. The reader excludes close-stage and controlled windows by default. Supervision uses applied commands. |
| Residual motion correction | The imitation fit used 441 commands from eight training families. Outcome refinement added 30 commands from matched interventions. The 224 validation commands come from three separate families. Each manifest links the tuples to their original episode and outcome. |
| Pickup and carry | The continuation studies used 96 pickup and 72 carry demonstrations, each across 24 training families. Their archives include actions, reset states, recordings and a separate evaluation partition. Preprocessed RGB tensors and the original continuation trainer are absent from these releases. |
| Historical insertion and restocking | Earlier controller conventions and TTG v1/v2 tensors have separate entries in the [data index](../training_data/manifest.jsonl). The motor seed uses 84-pixel images and absolute actions. The second demonstration batch supplies qualification records for 63 training and 13 validation successes. |

Use the [fit membership](../training_data/native_critic/recipes/joint_fit.jsonl), [selection membership](../training_data/native_critic/recipes/joint_selection.jsonl) and [source ordering](../training_data/native_critic/recipes/source_order.jsonl) for the joint critic. Keep a parent trajectory, retries, and same-state candidate branches in the same split. Unknown predicates carry a mask. The native data reader returns inputs and supervision separately.

```bash
python tools/dataset.py validation
python tools/benchmark.py list --split test
python tools/fetch_artifacts.py show motor-aft
python tools/fetch_artifacts.py fetch pickup-rollouts carry-rollouts
```

Historical raw arrays can be retrieved by batch, for example `python tools/fetch_artifacts.py fetch historical-round3-insertion-01-collection`. The [member manifests](../training_data/historical/sources) retain original paths. Collection and diagnostic downloads have separate destinations. The [TTG collectors](../data_generation/historical/restocking) use their own Panda setup.

## Model environments

The simulator uses Python 3.8, MuJoCo 3.2.3, robosuite 1.4.1 and a pinned LIBERO revision. Build the [simulator image](../configs/simulator/Dockerfile.sim) on Linux. OpenPI runs separately on a GPU. The Windows critic used Python 3.11, PyTorch 2.7.1 with CUDA 12.6, and Transformers 4.53.2. See the [recorded environment](../configs/model-environment.json).

```bash
docker build -t mahjong-abcd:sim configs/simulator
git clone https://github.com/Physical-Intelligence/openpi.git ../openpi
export O="$(cd ../openpi && pwd)"
git -C "$O" checkout 215abfb217dbac7d5f1273282331b9b1866c0479
(cd "$O" && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . && uv pip install imageio imageio-ffmpeg pillow)
```

Use the OpenPI interpreter for motor training. Use a separate PyTorch environment with NumPy, Transformers, safetensors, Pillow and huggingface_hub for the critic. In that environment `python tools/fetch_artifacts.py fetch siglip2 dinov2` installs the pinned backbones. The checked-in dual critic contains 3,867,078 trainable parameters, including the prediction head and rank-8 LoRA adapters (epoch 9). Its normalizer comes from the original 3M checkpoint. The stage-matched small critic was selected at epoch 12 and the single-stage dual initializer at epoch 40. [Configurations and training curves](../weights/critic/metadata)

Download IDs accept `--cache DIR` to reuse original archives and `--root DIR` to choose an installation tree. Motor adapters restore against the frozen OpenPI base and the released LIBERO normalization. The Windows release also provides optimizer states. TTG checkpoints use the [historical network definitions](../training/historical/ttg/models.py). [Model-to-loader index](../weights/index.jsonl) · [Archive weight members](../artifacts/weight_members.jsonl)

## Generation and training

- [Native collector](../data_generation/windows/multistage_joint_critic_v1) branches four proposals from a saved state. Earlier Windows batches retain their own collectors under the same parent directory. [Layout generation](../data_generation/layouts) defines physical geometry independently of the two orders.
- [Motor exporters](../data_generation/motor) join the Windows, GCP and markerless F sources to the original applied-action logs. The prepared inputs are under [motor/direct](../training_data/motor/direct). [Multistage collection](../data_generation/multistage) and [motion correction collection](../data_generation/residual_motion_correction) contain the original GCP controllers.
- [Critic training](../training/critic/fit.py) fits progress and active predicate events. [Residual motion correction](../src/mahjong_steering/residual_motion_correction/residual_motion_correction.py) predicts a horizontal command adjustment from eight pre-action features. The guided runner caps its physical magnitude at 25 mm.

Motor training uses equal sampling from teacher and natural branch windows. The released A-FT checkpoint was saved at index 2999 after 3,000 updates with batch size one. Preparing the camera cache decodes the original recordings once.

```bash
export CACHE="$PWD/.work/teacher-rgb"
"$O/.venv/bin/python" training/motor/motor_data.py --source teachers --cache "$CACHE" --prepare
"$O/.venv/bin/python" training/motor/train_motor.py --openpi "$O" --cache "$CACHE" \
  --output "$PWD/.work/checkpoints" --exp mahjong-aft --steps 3000 --batch-size 1
```

For a fresh critic fit, select an empty run directory before sourcing the environment. The joint fit initializes from the checked-in single-stage checkpoint. It caches frozen encoder prefixes and samples families within stages. For the motion corrector, the outcome fit initializes from the matching-width imitation fit.

```bash
source tools/environment.sh
python tools/fetch_artifacts.py fetch siglip2 dinov2
python training/critic/prefix_build.py B D A G En Ec F
python training/critic/fit.py dual_joint

DATA="$PWD/training_data/residual_motion_correction"
python training/residual_motion_correction/fit.py fit --dataset "$DATA/geometry_fit_manifest.json" \
  --output "$RUN_ROOT/imitation" --mode imitation --widths 0
python training/residual_motion_correction/fit.py fit --dataset "$DATA/geometry_fit_manifest.json" "$DATA/outcome_all_manifest.json" \
  --output "$RUN_ROOT/outcome" --init-dir "$RUN_ROOT/imitation" --mode outcome --widths 0
```

## Evaluation

The [evaluation protocol](../evaluation/locked/protocol/locked.json) selects nine validation and 15 test orders from the larger native fixture pool. The guided methods share positioning, a frozen motor, and residual motion correction. B and D rank the raw five-step prefixes of four candidates by predicted progress minus 0.020 m times predicted protection risk. They correct the selected motion, execute its prefix, and observe again. The motor budget is 240 active policy steps. D can withhold an opening command in transit and consult the VLM.

Launch the frozen actor, ranker and evaluation driver in separate terminals on the same Linux host. The ranked methods use a filesystem socket. The ranker and simulator must use the same socket path. The driver reads `OPENAI_API_KEY` for B, C and D. Arm A does not call the VLM.

```bash
mkdir -p .work
"$O/.venv/bin/python" src/mahjong_steering/two_slot/runtime/openpi_actor.py --port 8036 --metadata .work/actor.json
# Ranker terminal, after fetching the backbones
python evaluation/locked/dual_rank.py --device cuda
# Driver terminal
python evaluation/locked/run_test.py --arms A --cases org1-test-004-b
```

For A-FT, fetch `motor-aft`, replace the actor on port 8036 with the following server, and select `--arms A-FT`. The pickup and carry checkpoints have separate follow-up evaluations.

```bash
python tools/fetch_artifacts.py fetch motor-aft
"$O/.venv/bin/python" training/motor/serve_adapter.py weights/motor/aft --steps 3000 --batch-size 1
```

The [program runner](../evaluation/program/run_validation.py) calls a VLM at reset and gives its program sensor feedback at every step. One arm keeps the initial controller. The other may replace it at steps 100 and 200. Each has up to 1,000 active steps and a 20-step terminal hold. The host model bridge and the network-isolated simulator run separately. The captured run used a signed-in macOS model bridge with access to the registered model. Each condition's [programs and per-step records](../results/locked/program/episodes) can be read offline.

[Pickup and carry](../results/followup/pickup-carry) cover 16 validation layouts. [Gap routing](../results/followup/gap-selection) covers eight layouts, two requested gaps and four controllers after a shared scripted lift. Its endpoint is the first gap reached within 50 mm. The release includes 64 runs, their reset fixtures, and the [routing script](../evaluation/followup/gap_study.py). Regenerating the shared lift requires the original training-workspace module `carry_study.py`, which is absent from the published archives.

```bash
python tools/fetch_artifacts.py fetch locked-rollouts aft-recordings program-rollouts gap-rollouts
```

The [21-state risk comparison](../results/development/native_critic/serving_F_choices.csv) and [stage coverage](../results/development/native_critic/stage_coverage.csv) use saved candidate branches. In the 21-state comparison the risk penalty changed zero selections. The [recording index](../results/recordings.csv) gives the case, controller, archive ID and video location for each test run.
