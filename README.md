# Insert Without Breaking the Row:<br>Comparing VLM Roles for Constraint-Preserving Manipulation

A simulated Franka Panda must insert an upright tile into the gap named in a work order, withdraw, and preserve the surrounding row. Some orders also require moving and returning a blocker. The robot receives fixed and wrist RGB views. The simulator executes seven-dimensional commands at 20 Hz.

<p align="center">
  <a href="results/highlights/once-005-b-2x.mp4"><img src="results/highlights/once-005-b-2x.webp" width="31%" alt="Code as Policies, program once, order 005-b"></a>
  <a href="results/highlights/review-023-b-2x.mp4"><img src="results/highlights/review-023-b-2x.webp" width="31%" alt="Code as Policies, program with review, order 023-b"></a>
  <a href="results/highlights/tracking-029-b-2x.mp4"><img src="results/highlights/tracking-029-b-2x.webp" width="31%" alt="Tracking and help, order 029-b"></a>
  <br>
  <a href="results/highlights/review-032-b-2x.mp4"><img src="results/highlights/review-032-b-2x.webp" width="31%" alt="Code as Policies, program with review, order 032-b"></a>
  <a href="results/highlights/once-010-a-2x.mp4"><img src="results/highlights/once-010-a-2x.webp" width="31%" alt="Code as Policies, program once, order 010-a"></a>
  <a href="results/highlights/once-004-b-2x.mp4"><img src="results/highlights/once-004-b-2x.webp" width="31%" alt="Code as Policies, program once, order 004-b"></a>
  <br>
  <sub>2x speed</sub>
</p>

## Tests

All seven controllers received the same 15 work orders. Stable insertion counts a placement milestone. A complete order also requires the active protections and terminal conditions.

| Controller | How it selects motion | Stable insertion | Complete order |
|---|---|---:|---:|
| A · Frozen motor | OpenPI π₀.₅-LIBERO with the full instruction | 0/15 | 0/15 |
| A-FT · Direct imitation | Same motor with mahjong LoRA weights | 0/15 | 0/15 |
| C · Guided first | VLM grounding, shared positioning, first proposal, residual motion correction | 3/15 | 2/15 |
| B · Guided ranking | C with four proposals ranked by predicted progress and protection risk | 3/15 | 3/15 |
| D · Tracking and help | B with gap tracking and a VLM check before an in-transit release | 8/15 | 7/15 |
| Program once | VLM writes a sensor-feedback controller at reset | 11/15 | 11/15 |
| Program with review | Same initial program, with reviews at steps 100 and 200 | 13/15 | 13/15 |

The [method configurations](configs/methods.json) identify each controller, checkpoint and ledger. The two program arms share their first model response on each layout. Their scorer requires terminal hand clearance. The [implementation guide](docs/implementation.md) gives the action budgets and endpoint differences. The [test scores](results/locked), [recording index](results/recordings.csv), and [follow-up results](results/followup) retain the original cohorts.

## Use the release

From the repository root, with Python 3 and NumPy installed:

```bash
python tools/dataset.py train --uid B:B002-none-entry
python training/motor/motor_data.py --source branches
python tools/fetch_artifacts.py list
```

| Contents | Entry point |
|---|---|
| Demonstrations, candidate actions, labels and split manifests | [Training data](training_data/manifest.jsonl) |
| Checkpoints, loaders and download IDs | [Model index](weights/index.jsonl) |
| Layouts, scripted teachers, branch collection and conversion | [Data generation](data_generation) |
| Motor, critic and residual motion correction training | [Training](training) |
| Task implementation, controllers and observation processing | [Source](src/mahjong_steering) |
| Registered orders, runners and scorers | [Evaluation](evaluation) |
| Setup, training and evaluation commands | [Implementation](docs/implementation.md) |
