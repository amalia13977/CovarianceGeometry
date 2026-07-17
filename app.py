"""
app.py
──────
Interactive Streamlit demo of the Covariance Geometry OSR pipeline.

Run locally:
    streamlit run app.py

Run from Google Colab (see README.md for the full snippet):
    !streamlit run app.py &>/content/logs.txt &
    then expose port 8501 with localtunnel / ngrok / cloudflared.
"""

import io
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import torch
from PIL import Image

import config
import dataset as ds
import evaluation as ev
import predict as pr
import trainer as tr
import utils
from model import build_model

# ── Page setup ────────────────────────────────────────────────────────
st.set_page_config(page_title="Covariance Geometry OSR", layout="wide")
st.title("Covariance Geometry for Open-Set Medical Recognition")
st.caption(
    "Interactive demo of the covariance-geometry OSR pipeline across every "
    "MedMNIST dataset — not just a single-prediction webpage."
)

DEVICE = utils.get_device()


# ── Cached, expensive resources ───────────────────────────────────────
@st.cache_resource(show_spinner="Loading frozen DINOv2 backbone…")
def get_backbone(device: str):
    return ds.load_dinov2_backbone(device)


# ── Session state defaults ────────────────────────────────────────────
def _init_state():
    defaults = {
        "loaded_dataset_name": None,
        "train_data": None, "val_data": None, "test_data": None,
        "known_classes": None, "unknown_classes": None,
        "num_classes": None, "task": None,
        "train_feats_known": None, "train_labels_mapped": None,
        "val_feats_known": None, "val_labels_mapped": None,
        "test_feats": None, "test_labels": None,
        "model": None, "history": None, "eval_results": None,
        "trained_reduced_dim": None,
        "last_prediction": None,
        "experiment_log": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Sidebar: experiment settings ──────────────────────────────────────
st.sidebar.header("Experiment Settings")

dataset_name = st.sidebar.selectbox("Dataset", config.DATASET_NAMES, index=0)

if dataset_name in config.MULTI_LABEL_DATASETS:
    st.sidebar.caption(
        f"⚠️ {dataset_name} is multi-label. Each sample's class is taken "
        "as its first active finding (0 = no finding) so the even/odd "
        "known/unknown split can still apply."
    )

st.sidebar.subheader("Training Settings")
epochs = st.sidebar.slider("Epochs", min_value=5, max_value=100, value=config.DEFAULT_CONFIG["epochs"], step=5)
batch_size = st.sidebar.select_slider("Batch Size", options=[8, 16, 32, 64, 128],
                                       value=config.DEFAULT_CONFIG["batch_size"])
lr = st.sidebar.select_slider(
    "Learning Rate", options=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    value=config.DEFAULT_CONFIG["lr"], format_func=lambda x: f"{x:.0e}",
)
reduced_dim = st.sidebar.slider(
    "Covariance Dimension", min_value=config.MIN_REDUCED_DIM, max_value=config.MAX_REDUCED_DIM,
    value=config.DEFAULT_CONFIG["reduced_dim"], step=8,
)
seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=999_999,
                                value=config.DEFAULT_CONFIG["seed"], step=1)

st.sidebar.subheader("Threshold")
threshold = st.sidebar.slider(
    "Unknown Threshold", min_value=0.0, max_value=1.0,
    value=config.DEFAULT_CONFIG["threshold"], step=0.01,
    help="A sample is flagged Unknown when its unknown-score (1 - softmax confidence) "
         "is >= this value.",
)

load_clicked = st.sidebar.button("🔄 Load Dataset", use_container_width=True)


# ── Dataset loading ────────────────────────────────────────────────
# Re-loads when the button is clicked, or automatically on first run
# (so the app isn't empty before the user touches anything). Switching
# the dropdown afterwards requires an explicit click, since loading is
# an expensive download + extraction step.
first_run = st.session_state["loaded_dataset_name"] is None
if load_clicked or first_run:
    with st.spinner(f"Loading {dataset_name}…"):
        utils.set_seed(seed)
        train_data, val_data, test_data = ds.load_raw_splits(dataset_name)
        known_classes, unknown_classes, num_classes, task = ds.compute_known_unknown_split(train_data)

        st.session_state.update({
            "loaded_dataset_name": dataset_name,
            "train_data": train_data, "val_data": val_data, "test_data": test_data,
            "known_classes": known_classes, "unknown_classes": unknown_classes,
            "num_classes": num_classes, "task": task,
            # reset anything downstream of a dataset change
            "train_feats_known": None, "val_feats_known": None, "test_feats": None,
            "model": None, "history": None, "eval_results": None,
        })
    st.success(f"Loaded {dataset_name}.")

dataset_loaded = st.session_state["train_data"] is not None

if not dataset_loaded:
    st.info("Choose a dataset in the sidebar and click **Load Dataset** to begin.")
    st.stop()

train_data = st.session_state["train_data"]
val_data = st.session_state["val_data"]
test_data = st.session_state["test_data"]
known_classes = st.session_state["known_classes"]
unknown_classes = st.session_state["unknown_classes"]
num_classes = st.session_state["num_classes"]
task = st.session_state["task"]


# ── 1. Dataset Information ─────────────────────────────────────────────
st.header("1. Dataset Information")
info_cols = st.columns(4)
info_cols[0].metric("Dataset", dataset_name)
info_cols[1].metric("Image Size", f"{config.IMAGE_SIZE}×{config.IMAGE_SIZE}")
info_cols[2].metric("Number of Classes", num_classes)
info_cols[3].metric("Task", task or "n/a")

info_cols2 = st.columns(3)
info_cols2[0].metric("Training Samples", len(train_data))
info_cols2[1].metric("Validation Samples", len(val_data))
info_cols2[2].metric("Test Samples", len(test_data))

kc_col, uc_col = st.columns(2)
kc_col.write(f"**Known Classes** (even labels): `{known_classes}`")
uc_col.write(f"**Unknown Classes** (odd labels): `{unknown_classes}`")


# ── 2. Dataset Visualization ───────────────────────────────────────────
st.header("2. Dataset Visualization")
n_show = 8
rng = np.random.RandomState(seed)
sample_idx = rng.choice(len(test_data), size=min(n_show, len(test_data)), replace=False)

cols = st.columns(n_show)
for col, idx in zip(cols, sample_idx):
    img, target = test_data[idx]
    label_arr = np.asarray(target).reshape(-1)
    true_label = int(label_arr[0]) if label_arr.size == 1 else (
        int(np.nonzero(label_arr)[0][0]) if np.any(label_arr) else 0
    )
    status = "Known" if true_label in known_classes else "Unknown"
    pil_img = img if hasattr(img, "convert") else utils.array_to_pil(np.asarray(img))
    with col:
        st.image(pil_img, use_container_width=True)
        st.caption(f"Label {true_label} · {status}")


# ── 3. Model Pipeline ───────────────────────────────────────────────────
st.header("3. Model Pipeline")
pipeline_steps = [
    "Input Image", "Feature Extractor (DINOv2)", "Covariance Pooling",
    "Log-Euclidean Mapping", "Classifier (ETF)", "Distance Score",
    "Known / Unknown Decision",
]
pipeline_html = "".join(
    f'<span style="background:#1f2937;color:#f9fafb;padding:8px 14px;'
    f'border-radius:8px;margin-right:6px;font-size:0.85rem;white-space:nowrap;">{step}</span>'
    + ('<span style="margin-right:6px;">→</span>' if i < len(pipeline_steps) - 1 else '')
    for i, step in enumerate(pipeline_steps)
)
st.markdown(
    f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px;">{pipeline_html}</div>',
    unsafe_allow_html=True,
)


# ── 4. Training ─────────────────────────────────────────────────────────
st.header("4. Training")
train_clicked = st.button("▶️ Train Model", type="primary")

progress_bar = st.progress(0.0)
status_text = st.empty()
chart_cols = st.columns(2)
loss_chart_placeholder = chart_cols[0].empty()
acc_chart_placeholder = chart_cols[1].empty()

if train_clicked:
    utils.set_seed(seed)

    with st.spinner("Extracting DINOv2 features (this runs once per dataset/settings)…"):
        backbone = get_backbone(DEVICE)

        train_loader, val_loader, test_loader, *_ = ds.build_loaders(
            train_data, val_data, test_data, known_classes,
            batch_size=config.DEFAULT_CONFIG["extract_batch_size"],
        )

        extract_progress = st.progress(0.0, text="Extracting train features…")
        train_feats_raw, train_labels_raw = ds.extract_features(
            train_loader, backbone, DEVICE, desc="train",
            progress_cb=lambda s, t: extract_progress.progress(s / t, text=f"Extracting train features… {s}/{t}"),
        )
        extract_progress.progress(1.0, text="Extracting val features…")
        val_feats_raw, val_labels_raw = ds.extract_features(
            val_loader, backbone, DEVICE, desc="val",
            progress_cb=lambda s, t: extract_progress.progress(s / t, text=f"Extracting val features… {s}/{t}"),
        )
        extract_progress.progress(1.0, text="Extracting test features…")
        test_feats, test_labels = ds.extract_features(
            test_loader, backbone, DEVICE, desc="test",
            progress_cb=lambda s, t: extract_progress.progress(s / t, text=f"Extracting test features… {s}/{t}"),
        )
        extract_progress.empty()

        train_feats_known, train_labels_mapped = ds.remap_to_known_indices(
            train_feats_raw, train_labels_raw, known_classes)
        val_feats_known, val_labels_mapped = ds.remap_to_known_indices(
            val_feats_raw, val_labels_raw, known_classes)

        st.session_state.update({
            "train_feats_known": train_feats_known, "train_labels_mapped": train_labels_mapped,
            "val_feats_known": val_feats_known, "val_labels_mapped": val_labels_mapped,
            "test_feats": test_feats, "test_labels": test_labels,
        })

    model = build_model(
        reduced_dim=reduced_dim, num_classes=len(known_classes),
        lambda_shrink=config.DEFAULT_CONFIG["lambda_shrink"],
        in_channels=config.DINOV2_FEATURE_DIM,
    )

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    def on_epoch_end(epoch, total_epochs, train_loss, val_loss, val_acc):
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        progress_bar.progress((epoch + 1) / total_epochs)
        status_text.text(
            f"Epoch {epoch + 1}/{total_epochs} — "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )
        loss_df = pd.DataFrame({"Train Loss": history["train_loss"], "Val Loss": history["val_loss"]})
        acc_df = pd.DataFrame({"Val Accuracy": history["val_acc"]})
        loss_chart_placeholder.line_chart(loss_df)
        acc_chart_placeholder.line_chart(acc_df)

    model, history = tr.train_model(
        model,
        st.session_state["train_feats_known"], st.session_state["train_labels_mapped"],
        st.session_state["val_feats_known"], st.session_state["val_labels_mapped"],
        epochs=epochs, lr=lr, batch_size=batch_size, device=DEVICE,
        on_epoch_end=on_epoch_end,
    )

    st.session_state.update({
        "model": model, "history": history, "trained_reduced_dim": reduced_dim,
        "eval_results": None,  # force re-evaluation
    })
    st.success("Training complete!")

model_ready = st.session_state["model"] is not None


# ── 5. Evaluation ────────────────────────────────────────────────────────
st.header("5. Evaluation")
if not model_ready:
    st.info("Train the model above to see evaluation metrics.")
else:
    if st.session_state["eval_results"] is None:
        with st.spinner("Running evaluation…"):
            st.session_state["eval_results"] = ev.run_full_evaluation(
                st.session_state["model"], st.session_state["test_feats"],
                st.session_state["test_labels"], known_classes, device=DEVICE,
            )
    results = st.session_state["eval_results"]

    st.subheader("Closed-Set Metrics")
    cs = results["closed_set"]
    cs_cols = st.columns(4)
    cs_cols[0].metric("Accuracy", f"{cs['accuracy']:.4f}")
    cs_cols[1].metric("Precision", f"{cs['precision']:.4f}")
    cs_cols[2].metric("Recall", f"{cs['recall']:.4f}")
    cs_cols[3].metric("F1", f"{cs['f1']:.4f}")

    st.subheader("Open-Set Metrics")
    os_ = results["open_set"]
    unknown_rate_at_slider = ev.unknown_detection_rate_at_threshold(
        results["raw"]["unknown_score"], results["raw"]["known_mask"], threshold
    )
    os_cols = st.columns(4)
    os_cols[0].metric("AUROC", f"{os_['auroc']:.4f}")
    os_cols[1].metric("AUPR", f"{os_['aupr']:.4f}")
    os_cols[2].metric("FPR@95TPR", f"{os_['fpr95']:.4f}")
    os_cols[3].metric("OSCR", f"{os_['oscr']:.4f}")
    os_cols2 = st.columns(2)
    os_cols2[0].metric("Known Accuracy", f"{os_['known_accuracy']:.4f}")
    os_cols2[1].metric(f"Unknown Detection Rate (@ threshold {threshold:.2f})",
                        f"{unknown_rate_at_slider:.4f}")

    curve_cols = st.columns(2)
    with curve_cols[0]:
        st.caption("ROC Curve")
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(results["roc_curve"]["fpr"], results["roc_curve"]["tpr"], color="steelblue", lw=2)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC (AUROC={os_['auroc']:.3f})")
        st.pyplot(fig)

    with curve_cols[1]:
        st.caption("Precision-Recall Curve")
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(results["pr_curve"]["recall"], results["pr_curve"]["precision"], color="darkorange", lw=2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"PR (AUPR={os_['aupr']:.3f})")
        st.pyplot(fig)

    st.caption("Confusion Matrix (known classes only)")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cs["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=known_classes, yticklabels=known_classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig)


# ── 6 & 7. Upload Image / Random Test Sample ────────────────────────────
st.header("6. Predict — Upload Image or Random Test Sample")

if not model_ready:
    st.info("Train the model above before running predictions.")
else:
    backbone = get_backbone(DEVICE)
    pred_mode = st.radio("Choose input", ["Upload Image", "Random Test Sample"], horizontal=True)

    pil_image = None
    true_label_for_sample = None

    if pred_mode == "Upload Image":
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpeg", "jpg"])
        if uploaded_file is not None:
            pil_image = Image.open(io.BytesIO(uploaded_file.read()))
    else:
        if st.button("🎲 Random Test Sample"):
            pil_image, true_label_for_sample, _ = pr.sample_random_test_image(test_data)
            st.session_state["_sample_image"] = pil_image
            st.session_state["_sample_true_label"] = true_label_for_sample
        pil_image = st.session_state.get("_sample_image")
        true_label_for_sample = st.session_state.get("_sample_true_label")

    if pil_image is not None:
        img_col, result_col = st.columns([1, 2])
        with img_col:
            st.image(pil_image, caption="Original Image", use_container_width=True)
            if true_label_for_sample is not None:
                true_status = "Known" if true_label_for_sample in known_classes else "Unknown"
                st.caption(f"Ground truth: label {true_label_for_sample} ({true_status})")

        with result_col:
            result = pr.predict_uploaded_image(
                st.session_state["model"], pil_image, backbone, known_classes,
                threshold, image_size=config.IMAGE_SIZE, device=DEVICE,
            )
            st.session_state["last_prediction"] = result

            r_cols = st.columns(2)
            r_cols[0].metric("Predicted Class", f"Class {result['predicted_class']}")
            r_cols[1].metric("Confidence", f"{result['confidence'] * 100:.1f}%")
            r_cols2 = st.columns(2)
            r_cols2[0].metric("Distance Score", f"{result['distance_score']:.3f}")
            r_cols2[1].metric("Threshold Used", f"{result['threshold_used']:.2f}")

            if result["decision"] == "Known":
                st.success(f"Decision: **Known** (Class {result['predicted_class']})")
            else:
                st.warning("Decision: **Unknown**")


# ── 8. Feature Visualization ─────────────────────────────────────────────
st.header("7. Feature Visualization")
if not model_ready or st.session_state.get("last_prediction") is None:
    st.info("Run a prediction above (Upload Image or Random Test Sample) to see its feature geometry.")
else:
    model = st.session_state["model"]
    feat_map = st.session_state["last_prediction"]["feature_map"].to(DEVICE)

    with torch.no_grad():
        projected = model.project_and_norm(feat_map)
        raw_cov = model.cov_pool.raw_covariance(projected)[0]
        log_cov = model.cov_pool.log_covariance(raw_cov.unsqueeze(0))[0]
        embedding = model.embedding(feat_map)[0].cpu().numpy()

    viz_cols = st.columns(3)
    with viz_cols[0]:
        st.caption("Embedding Feature (first 50 dims)")
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.bar(range(min(50, len(embedding))), embedding[:50])
        ax.set_xlabel("Dimension")
        ax.set_ylabel("Value")
        st.pyplot(fig)

    with viz_cols[1]:
        st.caption("Covariance Matrix")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(utils.matrix_to_display(raw_cov), cmap="viridis", ax=ax, cbar=True)
        st.pyplot(fig)

    with viz_cols[2]:
        st.caption("Log-Euclidean Matrix")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(utils.matrix_to_display(log_cov), cmap="magma", ax=ax, cbar=True)
        st.pyplot(fig)


# ── 9. Experiment Summary ─────────────────────────────────────────────────
st.header("8. Experiment Summary")
if not model_ready or st.session_state["eval_results"] is None:
    st.info("Train and evaluate a model to generate the experiment summary.")
else:
    os_ = st.session_state["eval_results"]["open_set"]
    cs = st.session_state["eval_results"]["closed_set"]
    summary = {
        "Selected Dataset": dataset_name,
        "Known Classes": str(known_classes),
        "Unknown Classes": str(unknown_classes),
        "Epoch": epochs,
        "Batch Size": batch_size,
        "Learning Rate": lr,
        "Covariance Dimension": st.session_state["trained_reduced_dim"],
        "Seed": seed,
        "Accuracy": round(cs["accuracy"], 4),
        "AUROC": round(os_["auroc"], 4),
        "FPR95": round(os_["fpr95"], 4),
        "OSCR": round(os_["oscr"], 4),
        "Threshold": threshold,
    }
    summary_df = pd.DataFrame([summary])
    st.dataframe(summary_df, use_container_width=True)

    csv_bytes = summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Results (.csv)", data=csv_bytes,
        file_name=f"{dataset_name}_experiment_results.csv", mime="text/csv",
    )
