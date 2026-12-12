# Research artifact retention

Keep the original run directories and publication receipts for successful, superseded, interrupted and unsuccessful experiments. Record each follow-up as a new run linked to its predecessor. Resume an interrupted run in its existing directory only with the original configuration and the runner’s supported resume command. A change to the data, model, approval snapshot, software, or evaluation protocol warrants a distinct run ID. Use the existing versioned output arguments with a descriptive label, seed and UTC timestamp.

## Record the run alongside its artifacts

Before launching a new run, record its objective, baseline or parent run, exact command, resolved output path, config file paths and SHA-256 hashes, and the Git commit. Record whether the tracked checkout was dirty. Preserve the effective configuration, including any versioned local YAML and native trainer arguments. Keep credentials and raw dataset contents out of the research notes. Retain the exact dataset inventory and approval receipts in their existing restricted storage.

During a run, retain the runner’s logs and resource diagnostics, including retries and failed attempts. If a stage writes its only transcript to the terminal, capture the console output when launching a future run. Preserve the original exit status. Leave active run directories and logs with their owning processes.

After a run finishes, retain the inventory below in place. Note the checkpoint or stage receipt hash where available. A blocked run can have useful logs and exclusions even when it has no `_complete.json`. Record those as incomplete evidence.

| Artifact | Keep |
| --- | --- |
| Identity and configuration | Run ID, objective, parent or comparison runs, command, Git revision, exact config and plan, seed, backend versions, and checkpoint initialization hash. |
| Dataset and reviews | Image and annotation identities, split and holdout fingerprints, composition and distribution summaries, eligibility exclusions, crop rules, approval decisions and their binding receipts. |
| Training and diagnostics | Native history and loss logs, console transcript when needed, runtime, `best` and `last` or numbered checkpoint sets, and the runner’s event, resource and GPU admission attempt logs. |
| Evaluations | Completion markers, split and protocol, sample manifests, checkpoint links, thresholds, metric files, prediction overlays, PR curves, and evidence manifests. Preserve frozen-selection receipts alongside any final evaluation. |
| Generation and review | Representative originals and outputs, box and mask overlays, review sheets, preservation decisions, rejected candidate IDs and reasons, and any saved failure previews. If a rejected image was never rendered or retained, keep the rejection record and mark its image unavailable. |

The detector runner already writes `prepared/composition.json`, `prepared/exclusions.json`, split inventories, `training/`, and `logs/` under the registered results tree. Keep the generated detector YAML and plan that may sit beside that tree. The GAN sprint records its preparation and approval receipts, `training.log`, checkpoints and evaluation sample manifests. Keep the local YAML and human decisions associated with its review version. Scene runs retain layouts, screening reports, review decisions, render work, and export provenance. Keep the separate C_V1 handoff and its detector subtree together with the associated sprint receipts.

## Record outcomes and causes

For each resolved or unresolved issue, use a short plain-text entry with these fields:

- **Observation and time.** State what happened, which run and stage it affected, and where the supporting log, image or metric lives.
- **Cause and status.** Label the cause `confirmed`, `hypothesis`, or `unresolved`. For a confirmed cause, cite the reproduction, controlled check, or diagnostic that established it.
- **Action and comparison.** Record the correction, its commit or configuration change, and the old and new artifact paths. Identify differences in the split, reference domain, sample count, detector budget, and evaluation protocol before comparing scores.
- **Outcome and limitations.** Record successful, failed and interrupted attempts, remaining questions, and missing artifacts. Leave missing measurements unreported. Keep training-time validation, standalone validation, historical results and final test distinct.

Archive completed runs according to the project’s existing storage procedure. If an archive or copy is made, retain the source path and verify the publication receipts and file hashes against the completed source. Preserve older baselines, lower scores, and failed branches after a successor is published.

## Deferred research history collector

Once the quality-expansion work is complete and history collection is requested, extend the existing evidence exporter with a separate read-only collection mode. Use saved event timestamps, versioned configs and manifests, and confirmed Git references for the timeline. Report when chronology, provenance, or evidence is incomplete. Include objectives, configs, before-and-after comparisons, successful and unsuccessful outcomes, documented issues and corrective actions, training curves, evaluation graphs, representative successes and failures, verification and rejection statistics, artifact paths and checksums, and unresolved questions. Keep hypothesis labels intact. Publish only to a new evidence output directory and reuse the existing repository dependencies.
