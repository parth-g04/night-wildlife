"""NightWildlife's read-only research demo. Launch with Streamlit."""
from collections import Counter, defaultdict
import logging

import streamlit as st

from src.demo_artifacts import (ARTIFACT_ERRORS, comparison_key, configured_paths, discover_detectors,
                                detector_runtime, gan_results, historical_results, metric_row, number, per_class_metrics,
                                read_evaluation, read_gan_v2_release, read_training_validation, scene_identity,
                                selectable_runs, stamp)
from src.demo_inference import (aspect_restored, category_options, decode_upload, detect, detection_document, generate_scene, input_id,
                                load_detector, load_scene, translated, translator)
from src.scene_generation.composition import Rejected

logger = logging.getLogger(__name__)

STYLE = """
<style>
  .block-container {max-width: 1240px; padding-top: 2.1rem; padding-bottom: 3rem}
  [data-testid="stSidebar"] {border-right: 1px solid #334038}
  .nw-heading {border-bottom: 1px solid #35443a; margin-bottom: 1.15rem; padding: 0 0 1.3rem}
  .nw-heading small {color: #9ccb9f; letter-spacing: .11em; text-transform: uppercase; font-weight: 650}
  .nw-heading h1 {font-size: clamp(2rem, 4vw, 3.4rem); letter-spacing: -.045em; margin: .25rem 0 .15rem}
  .nw-heading p {color: #becbc0; max-width: 60ch; margin: .25rem 0 0; font-size: 1.04rem}
  [data-testid="stMetric"] {border: 1px solid #34443a; background: #1a251e; border-radius: .75rem; padding: .75rem .95rem}
  [data-testid="stImage"] img {border-radius: .65rem; max-height: 560px; object-fit: contain}
  [data-testid="stCaptionContainer"] p {color: #b8c7bc}
</style>
"""
PAGES = ("Project overview", "Day-to-night translation", "Controlled scenes", "Wildlife detection",
         "Research results")
ARMS = ("A", "B", "C_V1", "D", "E", "C_V2")
EVALUATION_TYPES = {"validation": "Standalone validation", "test": "Held-out final test",
                    "stress": "Standalone stress diagnostic", "cross": "Standalone cross-dataset"}
STYLES = {"ir": "Infrared-like", "rgb": "Color nighttime"}


@st.cache_data(ttl=30, max_entries=8, show_spinner=False)
def catalog(paths, refresh):
    return discover_detectors(paths)


@st.cache_data(ttl=30, max_entries=64, show_spinner=False)
def evaluation(run, stage, revision):
    return read_evaluation(run, stage)


@st.cache_data(ttl=30, max_entries=64, show_spinner=False)
def training_validation(run, revision):
    return read_training_validation(run)


@st.cache_data(ttl=30, max_entries=8, show_spinner=False)
def gan_metrics(paths, refresh):
    return gan_results(paths)


@st.cache_resource(max_entries=1, show_spinner=False)
def gan_resource(paths, revision, release=None):
    return translator(paths, release)


@st.cache_resource(ttl=120, max_entries=1, show_spinner=False)
def scene_resource(paths, revision):
    return load_scene(paths)


@st.cache_resource(max_entries=1, show_spinner=False)
def detector_resource(run, revision):
    return load_detector(run, revision)


@st.cache_data(ttl=30, max_entries=64, show_spinner=False)
def run_duration(run):
    return detector_runtime(run)[0]


def heading(title, detail):
    st.markdown(f'<div class="nw-heading"><small>NightWildlife / Research workspace</small>'
                f'<h1>{title}</h1><p>{detail}</p></div>', unsafe_allow_html=True)


def upload(label, key):
    widget = st.file_uploader(label, type=["jpg", "jpeg", "png"], key=key, accept_multiple_files=False)
    if widget is None:
        return None
    data = widget.getvalue()
    try:
        return decode_upload(data), input_id(data)
    except ValueError as exc:
        st.error(str(exc))
        return None


def overview(paths, runs):
    heading("Wildlife after dark", "A research workspace for generating nighttime training imagery and evaluating wildlife detection.")
    gan = (paths.gan_checkpoint.name == "40_net_G_A.pth" and paths.gan_checkpoint.is_file()
           and (paths.cyclegan / "models/networks.py").is_file())
    scenes = all((paths.scene_run / name).is_file() for name in ("usable-assets/_complete.json", "asset-decisions.csv"))
    ready = sum(run.checkpoint is not None and run.profile in {"pilot", "full"} for run in runs)
    counts = st.columns(3)
    counts[0].metric("CycleGAN epoch 40", "Files found" if gan else "Unavailable")
    counts[1].metric("Reviewed V2 library", "Published" if scenes else "Pending")
    counts[2].metric("Pilot / full checkpoint candidates", ready)
    st.subheader("Research pipeline")
    pipeline = st.columns(3)
    with pipeline[0]:
        st.markdown("**Translate daytime frames**")
        st.write("CycleGAN V1 translates RGB photographs into nighttime-style imagery. The demo uses the selected epoch-40 A→B generator.")
    with pipeline[1]:
        st.markdown("**Compose controlled scenes**")
        st.write("V2 places anatomy-reviewed Serengeti cutouts on approved backgrounds, including iWildCam frames when present in the selected library. Visible masks define the generated boxes.")
    with pipeline[2]:
        st.markdown("**Evaluate wildlife detection**")
        st.write("YOLOv8m, Faster R-CNN and RT-DETR use their native wildlife class maps. Research results separate experiment arms, held-out splits and evaluation protocols.")
    st.subheader("Published artifacts")
    st.dataframe([
        {"Artifact": "CycleGAN checkpoint and network", "Readiness": "Present on disk" if gan else "Files missing"},
        {"Artifact": "V2 approved cutout library", "Readiness": "Published. Verified when opened." if scenes else "Awaiting a published anatomy-reviewed library"},
        {"Artifact": "Completed detector training records", "Readiness": str(len(runs))},
        {"Artifact": "Detector evaluation publications", "Readiness": str(sum(len(r.evaluation_paths) for r in runs))},
    ], hide_index=True, width="stretch")


def translation(paths):
    heading("Day-to-night translation", "Run a published CycleGAN checkpoint on a fresh RGB upload using the CPU.")
    checkpoints = {"V1 · epoch 40": (None, paths.gan_checkpoint)}
    configured = list(paths.gan_v2_releases)
    if paths.gan_v2_release and paths.gan_v2_release not in {path for _, path in configured}:
        configured.append((None, paths.gan_v2_release))
    for expected_style, release in configured:
        try:
            v2 = read_gan_v2_release(release)
            if expected_style and expected_style != v2["style"]:
                raise ValueError("Checkpoint style differs from configuration")
            title = f"V2 experimental · {v2['style']} · epoch {v2['epoch']} · {v2['initialization']} · {release.parents[4].name}"
            checkpoints[title] = (release, v2["checkpoint"])
        except ARTIFACT_ERRORS:
            st.warning("The configured V2 checkpoint publication is unavailable or failed verification.")
    choices = list(checkpoints)
    choice = st.selectbox("Checkpoint", choices) if len(choices) > 1 else choices[0]
    selected_release, checkpoint = checkpoints[choice]
    use_v2 = selected_release is not None
    revision = (str(checkpoint), stamp(checkpoint), stamp(paths.cyclegan / "models/networks.py"),
                stamp(selected_release / "_complete.json") if use_v2 else None)
    ready = bool((use_v2 or checkpoint.name == "40_net_G_A.pth") and revision[1] and revision[2])
    if not ready:
        checkpoint_label = "published V2 checkpoint" if use_v2 else "epoch-40 checkpoint"
        st.info(f"The {checkpoint_label} or CycleGAN network file is unavailable.")
    if use_v2:
        st.caption("Uploads use the full frame. The verified checkpoint was evaluated using the publication’s reviewed camera crops.")
    source = upload("Daytime photograph", "gan_upload")
    identity = (source[1], revision) if source else None
    if st.button("Translate to nighttime", type="primary", disabled=not (source and ready), key="translate"):
        st.session_state.pop("gan_result", None)
        try:
            with st.spinner("Running CycleGAN on CPU…"):
                data, metadata = translated(gan_resource(paths, revision, selected_release), source[0])
            st.session_state["gan_result"] = (identity, data, metadata)
        except Exception:
            logger.exception("CycleGAN translation failed")
            st.error("Translation failed. Check the selected checkpoint and CPU backend in the server log.")
    entry = st.session_state.get("gan_result")
    left, right = st.columns(2)
    if source:
        left.image(source[0], caption="Original RGB image", width="stretch")
    if entry and entry[0] == identity:
        _, data, metadata = entry
        preserve = right.checkbox("Restore original frame aspect ratio", value=True)
        view = aspect_restored(data, source[0].size) if preserve else data
        right.image(view, caption="Aspect-restored preview" if preserve else "Native CycleGAN output", width="stretch")
        right.download_button("Download displayed PNG", view, "nighttime.png", "image/png")
        if preserve:
            right.download_button("Download native output", data, "nighttime-native.png", "image/png")
        st.caption("To run detection on this output, select GAN translation in Wildlife detection.")
        st.json(metadata, expanded=False)


def controlled(paths):
    heading("Controlled scenes", "Place anatomy-reviewed wildlife cutouts on approved backgrounds and export visible-mask annotations.")
    try:
        revision = scene_identity(paths)
        if not all((revision[0], revision[1], revision[3], revision[4])):
            st.info("The V2 anatomy-reviewed asset library is pending. Publish usable-assets on DGX before generating scenes.")
            return
        with st.spinner("Verifying the approved V2 library…"):
            resource = scene_resource(paths, revision)
        gen, _, pairs = resource
    except Exception:
        logger.exception("V2 library verification failed")
        st.warning("The V2 library could not be verified. Check the published assets and anatomy decisions in the server log.")
        return
    viable = {key: (assets, count) for key, (assets, count) in pairs.items() if count > 0}
    inventory = Counter((a["class"], a["illumination"]) for a in gen.assets.values())
    classes = gen.cfg["datasets"][gen.cfg["animal_dataset"]]["classes"]
    with st.expander("Anatomy-approved asset inventory"):
        st.dataframe([{"Category": category, "Infrared-like": inventory[category, "ir"],
                       "Color nighttime": inventory[category, "rgb"]} for category in classes.values()],
                     hide_index=True, width="stretch")
    if not viable:
        st.info("No anatomy-approved cutouts have a compatible reviewed background and feasible scale.")
        return
    first, second, third = st.columns((1, 2, 1))
    styles = sorted({gen.backgrounds[key]["illumination"] for key in viable})
    style = first.selectbox("Illumination", styles, format_func=lambda value: STYLES.get(value, value))
    ids = [key for key in viable if gen.backgrounds[key]["illumination"] == style]
    background = second.selectbox("Reviewed background", ids, format_func=lambda key: (
        f"{gen.backgrounds[key]['source']['dataset']} · {gen.backgrounds[key]['source']['location']} · {key}"))
    seed = third.number_input("Seed", min_value=0, max_value=2**32-1, value=42, step=1)
    options, capacity = viable[background]
    count = st.select_slider("Animal count", options=list(range(1, capacity+1)), value=1)
    categories = []
    per_row = st.columns(min(count, 3))
    for i in range(count):
        classes = category_options(options, categories, count)
        value = per_row[i % len(per_row)].selectbox(f"Animal {i+1}", classes, key=f"scene_class_{i}")
        categories.append(value)
    manual = st.checkbox("Set ground-contact positions", key="manual_placement")
    placements = None
    if manual:
        x0, y0, x1, y1 = gen.bounds(gen.backgrounds[background])
        placements = []
        for i in range(count):
            left, right = st.columns(2)
            x = left.slider(f"Animal {i+1} horizontal anchor", x0, x1, x0+(x1-x0)*(i+1)/(count+1),
                            format="%.3f")
            y = right.slider(f"Animal {i+1} vertical anchor", y0, y1, (y0+y1)/2, format="%.3f")
            placements.append((x, y))
    identity = (revision, background, tuple(categories), int(seed), tuple(placements or ()))
    if st.button("Generate and screen scene", type="primary", key="generate"):
        st.session_state.pop("scene_result", None)
        try:
            with st.spinner("Compositing visible masks and checking the scene…"):
                result = generate_scene(resource, background, categories, int(seed), placements)
            st.session_state["scene_result"] = (identity, result)
        except Rejected as exc:
            reason = str(exc)
            if "/" in reason or "\\" in reason:
                logger.exception("V2 screening rejected a scene")
                reason = "The backend could not verify this scene"
            st.warning(f"Scene rejected by V2 screening. {reason}. Try different positions, fewer animals, or another seed.")
        except Exception:
            logger.exception("V2 scene generation failed")
            st.error("The scene could not be generated. See the server log for the backend error.")
    entry = st.session_state.get("scene_result")
    if entry and entry[0] == identity:
        result = entry[1]
        left, right = st.columns(2)
        left.image(result["image"], caption="Synthetic scene", width="stretch")
        right.image(result["annotated"], caption="Generated ground truth · visible masks and boxes", width="stretch")
        st.caption(f"{sum(result['counts'].values())} animals · " +
                   ", ".join(f"{label} × {count}" for label, count in sorted(result["counts"].items())))
        columns = st.columns(3)
        for column, label, key, filename, mime in zip(columns, ("Scene PNG", "YOLO labels", "COCO annotations"),
                                                     ("image", "yolo", "coco"),
                                                     ("scene.png", "scene.txt", "scene.json"),
                                                     ("image/png", "text/plain", "application/json")):
            column.download_button(label, result[key], filename, mime)
        st.caption("Screened synthetic preview. Detector dataset export requires independent scene approval.")
        st.json(result["metadata"], expanded=False)


def detection_page(paths, runs):
    heading("Wildlife detection", "Inspect model predictions on an upload or on an image created in this session.")
    default_profile = int(not selectable_runs(runs, "pilot") and bool(selectable_runs(runs, "full")))
    profile = st.radio("Checkpoint profile", ("pilot", "full", "smoke"), index=default_profile,
                       horizontal=True, key="detector_profile")
    historical = st.checkbox("Include historical protocol checkpoints", key="historical_checkpoints")
    choices = selectable_runs(runs, profile, historical)
    if not choices:
        st.info(f"No published compatible {profile} checkpoints are available for this selection.")
        return
    arch = st.selectbox("Architecture", list(dict.fromkeys(run.detector for run in choices)))
    by_key = {run.key: run for run in choices if run.detector == arch}
    key = st.selectbox("Trained checkpoint", list(by_key), format_func=lambda value: by_key[value].title)
    if profile == "smoke":
        st.warning("Smoke checkpoints verify the training pipeline. Their predictions are for diagnostics.")
    inputs = {"Upload photo": None}
    gan = st.session_state.get("gan_result")
    if gan:
        inputs["GAN translation"] = gan[1]
    scene = st.session_state.get("scene_result")
    if scene and scene[0][0] == scene_identity(paths):
        inputs["Controlled scene"] = scene[1]["image"]
    kind = st.radio("Input image", list(inputs), horizontal=True)
    data = inputs[kind]
    source = upload("Wildlife photograph", "detector_upload") if data is None else (decode_upload(data), input_id(data))
    confidence = st.slider("Minimum confidence", .05, .95, .25, step=.05)
    run = by_key[key] if key else None
    if run:
        seconds = run_duration(run)
        with st.expander("Checkpoint provenance"):
            st.json({"dataset": run.dataset, "experiment": run.experiment, "profile": run.profile, "seed": run.seed,
                     "epochs_configured": run.settings.get("epochs"), "training_stage_seconds": seconds,
                     "checkpoint_sha256": run.checkpoint_hash, "prepared_publication_sha256": run.prepared_hash,
                     "training_publication_sha256": run.training_hash, "publication": str(run.folder),
                     "evaluations": [EVALUATION_TYPES[p.name.removeprefix("evaluate_")] for p in run.evaluation_paths]})
    revision = stamp(run.checkpoint) if run else None
    identity = (key, revision, source[1], confidence) if source else None
    if st.button("Run wildlife detection", type="primary", disabled=not (run and source and revision), key="detect"):
        st.session_state.pop("detection_result", None)
        try:
            with st.spinner("Running wildlife detector on CPU…"):
                data, labels, latency = detect(detector_resource(run, revision), run, source[0], confidence)
            st.session_state["detection_result"] = identity, data, labels, latency
        except Exception:
            logger.exception("Detector inference failed")
            st.error("Detection failed. Check the checkpoint, class map, and backend details in the server log.")
    saved = st.session_state.get("detection_result")
    left, right = st.columns(2)
    if source:
        left.image(source[0], caption=kind, width="stretch")
    if saved and saved[0] == identity:
        _, data, labels, latency = saved
        right.image(data, caption="Model predictions · amber bounding boxes", width="stretch")
        right.download_button("Download prediction overlay", data, "predictions.png", "image/png")
        right.download_button("Download detections JSON", detection_document(run, source[0].size, confidence, labels),
                              "detections.json", "application/json")
        st.caption(f"{len(labels)} detections · {latency:.1f} ms CPU inference · confidence ≥ {confidence:.0%}")
        if labels:
            counts = Counter(item["Species"] for item in labels)
            st.write(" · ".join(f"{key} × {value}" for key, value in sorted(counts.items())))
            st.dataframe(labels, hide_index=True, width="stretch")
        else:
            st.info("No detections at this confidence threshold.")


def results_page(paths, runs, refresh):
    heading("Research results", "Compare published evaluations within a shared held-out inventory and protocol.")
    st.subheader("Standalone evaluation")
    groups = defaultdict(list)
    invalid = 0
    for run in runs:
        for stage in run.evaluation_paths:
            try:
                record = evaluation(run, stage, stamp(stage / "_complete.json"))
                groups[comparison_key(run, record)].append((run, record))
            except ARTIFACT_ERRORS:
                invalid += 1
    choices = sorted(groups, key=lambda group: (group[3] != "Leakage-screened",
                     group[1] == "smoke", group[4] != "validation", group))
    if choices:
        group = st.selectbox("Evaluation cohort", choices,
                             format_func=lambda g: f"{g[0]} · {g[1]} · seed {g[2]} · {EVALUATION_TYPES[g[4]]} · {g[3]} · {g[6][:10]} / {g[7][:8]}",
                             key="cohort")
        records = groups[group]
        subset = st.selectbox("Evaluation subset", sorted({key for _, r in records for key in r["subsets"]},
                                                         key=lambda k: (k != "all", k)))
        rows = []
        for run, record in records:
            values = metric_row(record, subset)
            rows.append({"Experiment": run.experiment, "Detector": run.detector, "Run": run.key,
                         "Epochs configured": run.settings.get("epochs"), "Training stage (s)": run_duration(run),
                         "Evaluation": EVALUATION_TYPES[record["mode"]],
                         "Status": "Published" if values else "Unavailable",
                         "Operating confidence": record["operating_confidence"], **(values or {})})
        for arm in ARMS:
            if not any(row["Experiment"] == arm for row in rows):
                rows.append({"Experiment": arm, "Status": "Pending in this cohort"})
        st.dataframe(rows, hide_index=True, width="stretch")
        selected = st.selectbox("Per-class evaluation", range(len(records)),
                                format_func=lambda index: records[index][0].title)
        run, record = records[selected]
        item = record["subsets"].get(subset, {})
        if item.get("status") == "complete":
            class_rows = per_class_metrics(item)
            if class_rows:
                st.dataframe(class_rows, hide_index=True, width="stretch")
        st.caption(f"{record['annotation']} · confidence selected on {record['threshold_selected_on']}")
        st.json({"protocol": record["protocol"], "evaluation_inventory": record["evaluation_inventory"],
                 "checkpoint_sha256": run.checkpoint_hash, "training_publication_sha256": run.training_hash,
                 "validation_inventory": record["validation_inventory"], "definition": record["metric_definition"],
                 "training_composition": record["composition"].get("splits", {}),
                 "eligibility": record["composition"].get("eligibility"),
                 "harmonization": {key: value for key, value in (record.get("harmonization") or {}).items()
                                   if key in {"target_dataset", "classes"}},
                 "available_operating_metrics": {k: v for k, v in item.get("operating", {}).items()
                                                 if type(v) in (float, int) and number(v) is not None}},
                expanded=False)
    else:
        st.info("No verified detector metrics are available yet. Experiments A, B, C_V1, D and E are pending here.")
    if invalid:
        st.caption(f"{invalid} published evaluation record(s) failed validation and were omitted.")
    st.subheader("Training-time validation · preliminary")
    st.caption("Last epoch with recorded validation AP. Trainer evaluators can differ across architectures. "
               "These values stay separate from standalone evaluation and may differ from the selected best checkpoint.")
    training_rows = []
    for run in runs:
        if run.profile == "smoke" or run.isolation != "Leakage-screened":
            continue
        try:
            row = training_validation(run, stamp(run.folder / "training/history.json"))
        except ARTIFACT_ERRORS:
            continue
        if row:
            training_rows.append({"Dataset": run.dataset, "Experiment": run.experiment, "Detector": run.detector,
                                  "Profile": run.profile, "Seed": run.seed, "Run": run.key,
                                  "Training stage (s)": run_duration(run), **row})
    if training_rows:
        st.dataframe(training_rows, hide_index=True, width="stretch")
    else:
        st.info("No published leakage-screened training-time validation history was found.")
    st.subheader("GAN image-distribution metrics")
    distribution = gan_metrics(paths, refresh)
    if distribution:
        st.dataframe(distribution, hide_index=True, width="stretch")
        st.caption("FID and KID depend on the reference domain, sample size and feature extractor. Use matched samples when comparing runs. These metrics do not measure animal preservation.")
    else:
        st.info("No published FID/KID evaluation files were found.")
    with st.expander("Historical baseline · separate protocol"):
        st.caption("Legacy Ultralytics baseline results precede the current leakage-screened detector protocol.")
        try:
            st.dataframe(historical_results(), hide_index=True, width="stretch")
        except ARTIFACT_ERRORS:
            st.info("The historical baseline CSV is unavailable.")


def main():
    st.set_page_config(page_title="NightWildlife | Research workspace", layout="wide", initial_sidebar_state="expanded")
    st.markdown(STYLE, unsafe_allow_html=True)
    paths = configured_paths()
    with st.sidebar:
        st.markdown("### NightWildlife")
        st.caption("Research demo · CPU inference")
        page = st.radio("Workspace", PAGES, label_visibility="collapsed", key="workspace")
        if st.button("Refresh artifacts"):
            st.session_state["artifact_refresh"] = st.session_state.get("artifact_refresh", 0) + 1
    refresh = st.session_state.get("artifact_refresh", 0)
    if page == PAGES[1]:
        translation(paths)
    elif page == PAGES[2]:
        controlled(paths)
    else:
        runs, ignored = catalog(paths, refresh)
        if page == PAGES[0]:
            overview(paths, runs)
        elif page == PAGES[3]:
            detection_page(paths, runs)
        else:
            results_page(paths, runs, refresh)
        if ignored:
            st.caption(f"{ignored} detector training publication(s) could not be verified.")


if __name__ == "__main__":
    main()
