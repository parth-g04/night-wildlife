# RT-DETR-L pilot diagnosis and longer training

## Evidence to inspect on DGX

The repository config sets eight pilot epochs, batch 8, image size 640, AdamW, base LR `0.0001` and AMP disabled. The adapter uses `RTDETR`, pretrained local weights, the native validator, and `deterministic=False`. It supplies `lr0` and the optimizer explicitly and forwards additional Ultralytics arguments from the detector's `augmentation` mapping. Without schedule overrides, the effective schedule comes from the installed backend. The checked-in config and pinned source establish a candidate mechanism. The local checkout has no DGX pilot history or native log, so the observed epoch-by-epoch trajectory and the cause of poor convergence still need verification against the saved DGX artifacts. [Detector config](../configs/detector_experiments.yaml) · [Detector adapter](../src/detector_experiments/adapters.py) · [Pinned backend defaults](https://github.com/ultralytics/ultralytics/blob/v8.4.229/ultralytics/cfg/default.yaml)

The pinned backend can default to three warmup epochs and an initial bias-group LR of `0.1`. For an eight-epoch schedule with base LR `0.0001`, those defaults would spend three eighths of training in warmup and start the bias group at 1,000 times the base LR. With the pinned explicit AdamW path, the bias group uses that configured starting value during interpolation. Check the saved `warmup_epochs`, `warmup_bias_lr`, and `lr/pg*` columns and use the pinned backend’s optimizer group labels to interpret them. CSV learning rates are epoch snapshots. They cannot recover the first batch's actual values. Epoch-wise losses and mAP can help distinguish early instability from steady improvement with a short run, but neither proves the cause. [Pinned trainer warmup and optimizer implementation](https://github.com/ultralytics/ultralytics/blob/v8.4.229/ultralytics/engine/trainer.py)

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
OUT="results/report_evidence/rtdetr_audit_$(date -u +%Y%m%dT%H%M%SZ)"
python -m src.report_evidence --results results --output "$OUT" --samples-per-stage 0
if test -f "$OUT/rtdetr_diagnostics.json"; then
  python -m json.tool "$OUT/rtdetr_diagnostics.json"
else
  printf '%s\n' 'No published RT-DETR history was discovered. Check evidence_manifest.json and the saved run path.'
fi
find results/detector_experiments -path '*/pilot/rtdetr_l/training/_complete.json' -print
```

Compare each saved loss term and mAP at epoch 1, near the end of warmup, and at the final epoch. If the pilot's saved bias warmup is already zero, drop the excessive-bias-warmup hypothesis. Check that the native CSV agrees with the published history, that training and validation contain positive instances in the expected classes, and that the same-prepared-set standalone validation supports the trainer trend. The final test remains reserved for reporting the frozen choice.

## Matched-inventory 30-epoch follow-up

Proposed starting configuration for one controlled DGX run. Keep local pretrained initialization, AdamW, batch 8, 640 px, FP32 and base LR `0.0001`. Use one warmup epoch, bias warmup starting at zero, and cosine decay to a final LR factor of `0.1`. Keep the original seed, arm and pilot sampling profile to isolate the schedule and duration from dataset changes. This is a corrective experiment. Its effect on validation needs measurement. If the old publication used materially different settings, reconcile the discrepancy before treating the run as a matched follow-up. Use an approved real-data arm such as D while E scene decisions are pending.

Run these commands in Bash from the DGX checkout. Set `PILOT_ROOT` and `ARM` to the original registered root and arm printed above. If the old pilot used a different config file, set `BASE_CFG` to that saved config.

```bash
set -euo pipefail
PILOT_ROOT=results/detector_experiments/v1
BASE_CFG=configs/detector_experiments.yaml
DATASET=serengeti
ARM=D
SEED=42
OLD="$PILOT_ROOT/$DATASET/$ARM/seed_$SEED/pilot/rtdetr_l"
TAG="rtdetr30_${ARM}_seed${SEED}_$(date -u +%Y%m%dT%H%M%SZ)"
NEW="results/detector_experiments/$TAG"
FOLLOW_CFG="results/detector_experiments/${TAG}.yaml"
test -f "$OLD/training/_complete.json"
test ! -e "$NEW"
python - "$BASE_CFG" "$FOLLOW_CFG" "$OLD" <<'PY'
import sys
from pathlib import Path
import yaml
from src.common import resolve_repo_path
from src.demo_artifacts import published_document
from src.scene_generation.storage import checksum, read_json

base, target, old = map(Path, sys.argv[1:])
config = yaml.safe_load(base.read_text())
stage = old / 'training'
marker = read_json(stage / '_complete.json')
published = published_document(stage, 'training.json', marker)
recorded = published['settings']
detector = config['detectors']['rtdetr_l']
if recorded['epochs'] != 8 or any(recorded[key] != detector[key] for key in
        ('family', 'batch', 'image_size', 'learning_rate', 'optimizer', 'amp')):
    raise SystemExit('Pilot settings differ from the proposed baseline. Inspect training.json before proceeding.')
weights = resolve_repo_path(detector['weights'])
if checksum(weights) != marker['recipe']['inputs']['initial_sha256']:
    raise SystemExit('The pretrained checkpoint differs from the one recorded by the pilot.')
config['training']['pilot']['epochs'] = 30
# The existing native adapter forwards this mapping to model.train().
detector.setdefault('augmentation', {}).update(warmup_epochs=1.0, warmup_bias_lr=0.0, cos_lr=True, lrf=0.1)
with target.open('x', encoding='utf-8') as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PY

RUN=(--config "$FOLLOW_CFG" --output "$NEW" --dataset "$DATASET" --experiment "$ARM" \
  --detector rtdetr_l --profile pilot --seed "$SEED" --device cuda:0)
bash scripts/run_detector_experiments.sh "${RUN[@]}" preflight prepare
python - "$OLD/../prepared" "$NEW/$DATASET/$ARM/seed_$SEED/pilot/prepared" <<'PY'
import sys
from pathlib import Path
from src.demo_artifacts import published_document
from src.scene_generation.storage import read_json

old, new = (Path(value).resolve() for value in sys.argv[1:])
def view(path):
    marker = read_json(path / '_complete.json')
    if not marker['recipe']['inputs'].get('eligibility'):
        raise SystemExit(f'No leakage-screening receipt: {path}')
    return published_document(path, 'composition.json', marker)

before, after = view(old), view(new)
for key in ('dataset', 'profile', 'seed', 'annotation', 'split_fingerprints'):
    if before[key] != after[key]:
        raise SystemExit(f'Prepared inventory differs: {key}. Review the split receipts before training.')
PY

# Run in the foreground or a DGX tmux session after GPU admission.
bash scripts/run_detector_experiments.sh "${RUN[@]}" train 2>&1 | tee "$NEW/train-console.log"
bash scripts/run_detector_experiments.sh "${RUN[@]}" evaluate
```

Use the identical `RUN` arguments and add `--resume train` only to recover an interrupted follow-up in its own run directory. The original eight-epoch pilot stays in its original directory. A fully sampled experiment uses `--profile full --approve-full` in a new versioned root and has a different inventory from the matched pilot above. If the DGX runner reports a busy GPU or a workspace lock, wait for the existing job or resolve the lock through the documented runner procedure. [Runner documentation](DETECTOR_EXPERIMENTS.md)

After the follow-up completes, rerun report collection into a fresh `OUT`. Compare training-time progression and standalone validation on the verified inventory. Use night and overall validation AP as decision evidence, and record the selected checkpoint and protocol before any final-test run.
