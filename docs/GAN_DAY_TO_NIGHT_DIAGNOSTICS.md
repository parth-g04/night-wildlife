# Diagnose weak day-to-night translation

Phase 1 was published as `624a58decdcad3371aa171fce50b2295ff593c83`. This follow-up uses its existing admission, checkpoint, resource and validation safeguards. No loss weight or training configuration is changed. If the uninterrupted 50-epoch run is already active, keep that run and checkout. The milestone supervisor is for a fresh run or continuation of its own checkpoint sequence.

## Findings from the implementation

- V1's dataset builder maps `trainA` to Serengeti `train_day` and `trainB` to pooled `train_night`. The DGX command uses the unaligned A→B CycleGAN, 256-pixel square bicubic preprocessing, ResNet-9 generators, basic 70×70 PatchGAN discriminators, LSGAN and batch size one. It requests an initial learning rate of `0.0002` and 25 constant plus 25 decay epochs, with numbered saves every five epochs. The pinned source defaults are instance normalization, no dropout for CycleGAN, Adam β1 `0.5`, cycle weights `10` each and identity weight `0.5`. Saved `train_opt.txt` remains authoritative for what a particular checkpoint used. [V1 command](../scripts/run_cyclegan_full.sh) · [Pinned model](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/cycle_gan_model.py) · [Train defaults](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/options/train_options.py) · [Architecture defaults](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/options/base_options.py)
- The checked-in app requests `40_net_G_A.pth`. The loader checks the state dict against the RGB ResNet-9 architecture and uses `eval()` with inference mode. Upload decoding applies EXIF orientation; preprocessing resizes to 256×256 and normalizes RGB to `[-1, 1]`. The actual generator output becomes clipped, 8-bit RGB. Streamlit caches the model resource by checkpoint and network revision. The result is cleared before generation and displayed only when the stored upload SHA and revision match. Its aspect-restored preview resizes the generated PNG for display. The native download remains the generator output. This code audit establishes data flow. The diagnostic still needs the deployed checkpoint bytes to establish actual output differences. [App display](../app.py) · [Upload and encoding](../src/demo_inference.py) · [Model inference](../src/gan_inference.py)
- The V1 training domain is a mixed nighttime pool by construction. That makes target ambiguity plausible. The local workspace lacks the deployed V1 weights and logs, so the observed near-daylight translations have no confirmed causal attribution. The V1 report inventories actual A/B links and checkpoint hashes, copies retained options and loss logs, and records current heuristic B composition. A training loss magnitude alone cannot establish insufficient adversarial learning. Identify persistently tiny pixel and photometry changes despite high SSIM, inspect the target domain evidence and loss trajectories, and compare several actual numbered checkpoints when available. Identity loss constrains `G_A(B)` and `G_B(A)` directly. It penalizes changes on images already belonging to a generator's output domain. A large identity or cycle weight, limited adversarial learning, mixed targets, and out-of-domain external photos remain hypotheses. [Pinned loss definitions](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/cycle_gan_model.py)

## DGX commands

Deploy the diagnostic commit only when the checkout is idle. The Phase 1 benchmark commands remain unchanged and an existing compatible benchmark/admission can be reused. `COUNT` comes from the verified colour validation receipt. Keep the same study and count for every comparison. Work from Bash and preserve these variables for continuation.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
git fetch origin
git switch --detach origin/main
source .venv/bin/activate
set -euo pipefail
read -r -p 'Remediated study ID with prepared 126-pair balanced_v1: ' STUDY
WORK="results/gan_auto/$STUDY"
COUNT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["balanced_pairs"]["color"]["human_verified_validation"])' \
  "$WORK/cpu_screen/summary.json")
test "$COUNT" -ge 2
TAG="review_$(date -u +%Y%m%dT%H%M%SZ)"
ADMISSION="${TAG}_v1"
BENCH="${TAG}_bench"
RUN="${TAG}_50"
GAN=(python -u scripts/gan_screened.py --study-id "$STUDY")
"${GAN[@]}" admit-exploratory --style color --dataset-id balanced_v1 --admission-id "$ADMISSION" --expect-pairs 126
"${GAN[@]}" benchmark --style color --dataset-id balanced_v1 --exploratory-admission-id "$ADMISSION" \
  --run-id "$BENCH" --limit 126 --target-limit 126 --target-epochs 50
python -m json.tool "$WORK/training/$BENCH/benchmark/measurement.json"
```

The V1 diagnostic is CPU-only. It calculates paired pixel differences, luminance, photometry, chromaticity and SSIM. It writes unpaired real-colour reference histograms, example grids and actual native application PNGs separately. It regenerates SimNight with the existing gamma/noise/IR algorithm on these validation originals. The precomputed SimNight pool is a training inventory. No training images are substituted into validation. The comparison uses identical validation crops for V1, V2 and SimNight. The additional application variant uses actual full-frame upload preprocessing. Pass `--detector-root "$DETECTOR_ROOT" --detector-run "$DETECTOR_RUN"` for optional paired agreement with a compatible real-only, validation-checked detector. [Detector requirements](GAN_V2_SYNTHETIC_QC.md)

```bash
python -u scripts/gan_illumination_diagnostic.py --study-id "$STUDY" --count "$COUNT" \
  --diagnostic-id "${TAG}_v1" --v1-epochs 40
# If present, use a separate diagnostic ID and add actual checkpoint epochs to --v1-epochs.
```

The milestone supervisor launches the original full 25+25 recipe. It interrupts its own process group after confirming all four files of the requested numbered checkpoint are readable. It records the interruption and verifies checkpoint hashes after the trainer publishes receipts. A few next-epoch steps may start before the signal. Those updates are discarded on resume from the numbered checkpoint. Resume uses the original epoch-indexed learning-rate schedule. The upstream format restarts optimizer, replay-buffer and RNG state, so staged training is not bitwise equivalent to an uninterrupted run. An intentional stop can appear as an interrupted attempt in the original training log. Only proceed with its verified milestone receipt. [Pinned save loop](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/train.py#L66-L72) · [Pinned linear LR schedule](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/networks.py#L49-L53)

```bash
GATE=(python -u scripts/gan_stage_checkpoint.py --study-id "$STUDY" --admission-id "$ADMISSION" \
  --benchmark-id "$BENCH" --run-id "$RUN" --pairs 126 --count "$COUNT")
"${GATE[@]}" --until-epoch 5
"${GAN[@]}" evaluate --style color --run-id "$RUN" --epoch 5 --count "$COUNT"
python -u scripts/gan_illumination_diagnostic.py --study-id "$STUDY" --count "$COUNT" \
  --diagnostic-id "${TAG}_e05" --v2-run-id "$RUN" --v2-epoch 5
```

If epoch 5 is inconclusive, run the same checkpoint gate for epoch 10 and evaluate again before choosing. If the diagnostic supports continuation, resume toward epoch 50 with the original IDs. Preserve logs from all decisions and interruptions.

```bash
# Run only if an epoch-10 decision point is needed.
"${GATE[@]}" --until-epoch 10
"${GAN[@]}" evaluate --style color --run-id "$RUN" --epoch 10 --count "$COUNT"
python -u scripts/gan_illumination_diagnostic.py --study-id "$STUDY" --count "$COUNT" \
  --diagnostic-id "${TAG}_e10" --v2-run-id "$RUN" --v2-epoch 10
```

```bash
# Resume the accepted run after reviewing its milestone.
mkdir -p "$WORK/operator-logs"
LOG="$WORK/operator-logs/${RUN}_continue.log"
nohup bash scripts/run_gan_exploratory.sh "$STUDY" color balanced_v1 "$ADMISSION" "$BENCH" "$RUN" \
  126 "$COUNT" 25 25 > "$LOG" 2>&1 < /dev/null &
tail -f "$LOG"
```

## Acceptance and time estimate

For each fixed source, record whether lighting changes in a plausible direction toward real colour-night exposures and colours, whether the subject's identity, count, anatomy and position are preserved, and whether illumination remains believable without flattening the image into black or introducing grid artifacts, halos or severe colour casts. Inspect per-camera results and any failure examples before generalizing. Review blinded variants where practical. Report per-image and aggregate rates with their sample sizes and keep any external challenge images separate from this validation comparison and the held-out test. A high SSIM can simply reflect a near-identity mapping. A dark output can still fail realism and preservation. FID and KID from this small reference are descriptive only. Use the actual unmodified GAN outputs for the judgment.

Treat the measured two-epoch wall time as the starting point. At 126 pairs per domain the approximate update counts for epochs 5, 10 and 50 are 630, 1,260 and 6,300. Scale the two-epoch time by 2.5, 5 and 25 respectively, then allow for evaluation, restarts and checkpoint writes. This simple estimate is not a measured full-run time. The DGX benchmark receipt supersedes projections from earlier feasibility cohorts.

If the standard recipe remains close to daytime at epochs 5 and 10 despite structural preservation, preserve those outputs and review a single reduced-identity candidate as a separate experiment. Keep checkpoint ancestry, data, seed, duration, geometry and validation fixed, change only the identity coefficient, and publish it with a new run ID and config digest. Consider a cycle-weight change only if this comparison and the actual reconstruction evidence justify it. This follow-up does not launch tuning runs. The exploratory and synthetic detector-export gates remain separate.
