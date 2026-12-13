# Post-training synthetic quality control

This workflow runs after a checkpoint has been trained and matched validation published. It reads GAN and detector publications on CPU and creates a separate versioned QC directory. It uses no held-out test metrics and has no effect on the Phase 1 training recipe.

The screen compares grayscale edge structure across the frame and within projected boxes, checks target illumination using the existing classifier, and flags collapsed exposure and abnormal periodic grid edges. Its thresholds are an initial conservative screening policy. Box and frame scores, actual failure reasons, and independent predictions remain inspectable. Appearance changes, very small boxes and detector misses can all withhold usable images. Scores and detector agreement cannot certify identity or annotation completeness.

For detector agreement, choose a published leakage-screened **real-only** Serengeti detector with complete standalone day and night validation. A compatible real-only D run is an option. An augmented F or G model is unsuitable for this independence check. The detector can have seen real source examples during training, so independence here refers to training without GAN-generated inputs. The tool checks native classes and checkpoint hash, uses the confidence threshold published from validation, and requires one-to-one same-class detections consistent with the source labels and with each other in both views. Extra detections and missing evidence withhold the candidate. Without a compatible detector, photometry and structural results are still recorded for diagnosis.

## Inspect exploratory GAN validation images

After the GAN pipeline exits, update its DGX checkout to Phase 2 so that original absolute artifact paths still resolve. A QC result from validation is diagnostic and cannot authorize detector export.

```bash
python scripts/gan_synthetic_qc.py --study-id "$STUDY" --run-id "$RUN" --epoch 50 --qc-id exploratory_e50_qc
python -m json.tool "results/gan_auto/$STUDY/synthetic_quality/exploratory_e50_qc/summary.json"
```

You can supply `--detector-root "$DETECTOR_ROOT" --detector-run "$DETECTOR_RUN"` for source-versus-generated detections in the diagnostic report. The detector run is its full model directory containing `training/` and `evaluate_validation/`. The independent detector does CPU inference only.

## Screen and review a training-translation package

The input must be a published training-day translation package from a strict, human-audited GAN run, with the same run's matched validation publication. Exploratory training admission remains ineligible for this route.

```bash
PACK="results/gan_auto/$STUDY/training/$RUN/translation-review/${EPOCH}_n${N}"
QC_ID="strict_e${EPOCH}_n${N}_qc"
python scripts/gan_synthetic_qc.py --study-id "$STUDY" --run-id "$RUN" --epoch "$EPOCH" \
  --translation-count "$N" --qc-id "$QC_ID" --detector-root "$DETECTOR_ROOT" --detector-run "$DETECTOR_RUN"
QC="results/gan_auto/$STUDY/synthetic_quality/$QC_ID"
python -m json.tool "$QC/summary.json"
```

Review only `automatically_screened_candidate` rows for potential acceptance and preserve the withheld rows as evidence. Open the original, generated image and projected boxes, then fill the hash-bound review CSV. Use `decision=accept` only after a named human confirms `animal_identity_verified=yes`, `animal_preserved=yes`, `annotations_complete=yes` and `boxes_align=yes`. The actual export verifies both publications and records `human_verified_after_automatic_qc` on every exported row. Use a fresh generator ID to preserve historical outputs. Later detector preparation still applies its own leakage checks.

```bash
python src/make_synthetic_dataset.py configs/dgx.yaml --generator "$GENERATOR" \
  --translated-dir "$PACK/fake" --manifest "$PACK/manifest.json" --review "$HUMAN_REVIEW_CSV" \
  --quality-receipt "$QC" --partial
```
