# Recover the exact F-derived night control

The old N plan took the number of real training rows in F and independently sampled the eligible real-night pool. Matching the count did not guarantee the same rows. F screened its inventory in the context of synthetic scenes and their source datasets. The specific row differences in the failed DGX run require comparing the two saved inventories. The reconstruction uses F’s exact real training rows, preserves their order, source metadata, IDs and hashes, and retains F’s validation and test memberships. It checks the current established split manifests and full held-out fingerprints, repeats the leakage check, and checks the prepared image and label bytes before publishing. It drops only the synthetic scene rows.

## DGX recovery

Use a fresh output. Keep the failed N preparation, the original plan, the completed F/G roots and all checkpoints in place. Run preparation first and inspect its logged composition and provenance before scheduling training. The commands use the models, dataset, seed, and corrected RT-DETR reference from the failed N plan.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
DETECTORS=results/detector_experiments
F_ROOT="$DETECTORS/scene_arms30_20261212T102214Z"
FAILED_N="$DETECTORS/quality_night_control_quality_20261212T163504Z"
N_RECOVERED="${FAILED_N}_f_exact_$(date -u +%Y%m%dT%H%M%SZ)"
test -f "$FAILED_N.yaml"
test -f "$FAILED_N.plan.json"
python - "$FAILED_N" "$F_ROOT" "$N_RECOVERED" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

failed, f_root, recovered = map(Path, sys.argv[1:])
plan = json.loads(Path(f'{failed}.plan.json').read_text())
if Path(plan['output']).resolve() != failed.resolve() or plan['arms'] != ['N']:
    raise SystemExit('The saved plan does not describe the failed N run')
if not Path(plan['matched_preparations']['N']['path']).resolve().is_relative_to(f_root.resolve()):
    raise SystemExit('The saved N plan refers to a different F root')
command = [sys.executable, '-m', 'src.submission_detectors', 'plan',
           '--config', f'{failed}.yaml', '--config-out', f'{recovered}.yaml', '--output', str(recovered),
           '--reference-root', str(Path(plan['reference']).parents[4]), '--match-prepared-root', str(f_root),
           '--dataset', plan['dataset'], '--seed', str(plan['seed']), '--arms', 'N', '--models', *plan['models']]
if corrected := plan.get('corrected_rtdetr_root'):
    command.extend(['--corrected-rtdetr-root', corrected])
subprocess.run(command, check=True)
PY
python -m src.submission_detectors run --config "$N_RECOVERED.yaml" --device cpu prepare
python -m json.tool "$N_RECOVERED/submission_plan.json"
find "$N_RECOVERED" -path '*/prepared/composition.json' -exec python -m json.tool '{}' \;
```

If the failed run’s exact config or plan lives elsewhere, locate the original and use its actual path rather than guessing the training settings. Preparation uses only CPU. It reads held-out image and annotation identities for leakage screening and does not evaluate the held-out test set.

When the preparation succeeds and a GPU is available, start the new N training and standalone validation sequence:

```bash
python -m src.submission_detectors run --config "$N_RECOVERED.yaml" --device cuda:0 train
# Only for resuming this same recovered run if interrupted:
python -m src.submission_detectors run --config "$N_RECOVERED.yaml" --device cuda:0 --resume train
```

The new N composition and exclusions link to F’s `_complete.json` checksum and list the removed scene IDs. A different F artifact, changed held-out inventory, or changed label hash fails preparation. Do not republish over the failed directory or replace the F source.
