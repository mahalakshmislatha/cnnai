"""
app.py
======
Streamlit web application for the Dog-Cat CNN classifier.

Run (after training the model with train.py):
    streamlit run app.py
"""

import json

import pandas as pd
import streamlit as st

from predict import (
    CLASS_NAMES,
    IMG_SIZE,
    MODEL_PATH,
    BASE_DIR,
    load_trained_model,
    open_image,
    predict_image,
)

OUTPUT_DIR = BASE_DIR / "outputs"

# ----------------------------------------------------------------------------
# Page settings and styling
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Dog vs Cat Classifier", page_icon="🐾", layout="centered")

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        padding: 2rem 1.5rem; border-radius: 16px; text-align: center;
        margin-bottom: 1.5rem;
    }
    .hero h1 { color: #ffffff !important; margin: 0; font-size: 1.9rem; padding: 0; }
    .hero p  { color: #e0e7ff !important; margin: .6rem 0 0 0; font-size: 1.02rem; }
    .result {
        padding: 1.2rem 1rem; border-radius: 14px; text-align: center; margin: .5rem 0 1rem 0;
    }
    .result.dog { background: rgba(245,158,11,.15); border: 2px solid #f59e0b; }
    .result.cat { background: rgba(59,130,246,.15); border: 2px solid #3b82f6; }
    .result h2 { margin: 0; padding: 0; }
    .result .conf { font-size: 1.1rem; opacity: .85; margin-top: .3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🐶 Dog vs Cat Image Classifier 🐱</h1>
        <p>A Convolutional Neural Network with three convolutional layers,
        built from scratch with TensorFlow and Keras.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Make sure the model has been trained before the app is used
# ----------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error("The trained model was not found, so predictions are not possible yet.")
    st.markdown("Train the model first by running this command in the project folder, "
                "then refresh this page:")
    st.code("python train.py --epochs 15", language="bash")
    st.stop()


@st.cache_resource(show_spinner="Loading the trained model ...")
def get_model():
    """Load the model once and keep it in memory (fast for every prediction)."""
    return load_trained_model()


try:
    model = get_model()
except Exception as exc:  # e.g. damaged model file
    st.error(f"The model file could not be loaded: {exc}")
    st.stop()

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_predict, tab_about, tab_arch = st.tabs(
    ["🔍 Classify Image", "📘 About Project", "🧠 Model Architecture"]
)

# ============================== TAB 1: PREDICT ==============================
with tab_predict:
    # The uploader gets a new key when "Reset" is pressed -> it becomes empty again
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded = st.file_uploader(
        "Upload a dog or cat picture (JPG, JPEG or PNG)",
        type=["jpg", "jpeg", "png"],
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if uploaded is None:
        st.info("Upload an image to get a prediction.")
    else:
        try:
            image = open_image(uploaded)
        except ValueError as exc:
            st.error(str(exc))
            image = None

        if image is not None:
            col_img, col_result = st.columns(2)

            with col_img:
                st.subheader("Uploaded image")
                st.image(image, caption=uploaded.name)

            with col_result:
                st.subheader("Prediction")
                try:
                    with st.spinner("Analysing image ..."):
                        result = predict_image(model, image)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                else:
                    label = result["label"]
                    icon = "🐶" if label == "Dog" else "🐱"
                    st.markdown(
                        f"""
                        <div class="result {label.lower()}">
                            <h2>{icon} It's a {label}!</h2>
                            <div class="conf">Confidence: {result['confidence']:.2f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(result["confidence"] / 100.0, 0.0), 1.0))

                    m1, m2 = st.columns(2)
                    m1.metric("Cat probability", f"{result['prob_cat']:.2f}%")
                    m2.metric("Dog probability", f"{result['prob_dog']:.2f}%")

                    if result["confidence"] < 60:
                        st.warning("The model is not very sure about this image.")
                    st.caption(
                        "Note: the model only knows two classes, so a picture of "
                        "something else will still be labelled Dog or Cat."
                    )

            if st.button("🔄 Reset"):
                st.session_state.uploader_key += 1
                st.rerun()

# ============================== TAB 2: ABOUT ================================
with tab_about:
    st.header("About this project")
    st.markdown(
        """
        **Title:** Development of a Convolutional Neural Network (CNN) for
        Dog–Cat Image Classification Using Three Convolutional Layers

        **Objective:** automatically decide whether a picture shows a **dog** or a **cat**.

        **How it works**
        1. The uploaded picture is resized to 128 × 128 pixels.
        2. Pixel values are scaled from 0–255 to 0–1.
        3. The CNN produces one number between 0 and 1 (sigmoid output):
           close to **1 = Dog**, close to **0 = Cat**.
        4. The app shows the winning class and how confident the model is.

        **Dataset:** Kaggle *Dogs vs Cats*, split 80% training / 20% testing,
        with data augmentation (flip, rotation, zoom, shift) on the training images.

        **Technologies:** Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib,
        Scikit-learn, Streamlit.
        """
    )

    metrics_file = OUTPUT_DIR / "metrics.json"
    if metrics_file.exists():
        st.subheader("Model performance (test set)")
        metrics = json.loads(metrics_file.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        c2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
        c3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
        c4.metric("F1-score", f"{metrics['f1_score'] * 100:.2f}%")

        plots = [
            ("accuracy_plot.png", "Accuracy"),
            ("loss_plot.png", "Loss"),
            ("confusion_matrix.png", "Confusion matrix"),
        ]
        for filename, caption in plots:
            path = OUTPUT_DIR / filename
            if path.exists():
                st.image(str(path), caption=caption)

# ============================== TAB 3: ARCHITECTURE =========================
with tab_arch:
    st.header("Model architecture")
    st.code(
        "Input (128 x 128 x 3)\n"
        "  -> Conv2D(32, 3x3) + ReLU  -> MaxPooling(2x2)\n"
        "  -> Conv2D(64, 3x3) + ReLU  -> MaxPooling(2x2)\n"
        "  -> Conv2D(128, 3x3) + ReLU -> MaxPooling(2x2)\n"
        "  -> Flatten\n"
        "  -> Dense(128) + ReLU\n"
        "  -> Dropout(0.5)\n"
        "  -> Dense(1) + Sigmoid   (0 = Cat, 1 = Dog)",
        language="text",
    )

    rows = []
    for layer in model.layers:
        try:
            shape = str(tuple(layer.output.shape))
        except Exception:
            shape = "-"
        rows.append(
            {
                "Layer": layer.name,
                "Type": type(layer).__name__,
                "Output shape": shape,
                "Parameters": f"{layer.count_params():,}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.write(f"**Total trainable parameters:** {model.count_params():,}")

    st.markdown(
        f"""
        | Setting | Value |
        |---|---|
        | Input size | {IMG_SIZE} × {IMG_SIZE} × 3 |
        | Classes | {CLASS_NAMES[0]} (0), {CLASS_NAMES[1]} (1) |
        | Optimizer | Adam |
        | Loss function | Binary crossentropy |
        | Output activation | Sigmoid |
        | Regularization | Dropout (0.5) + data augmentation |
        """
    )
