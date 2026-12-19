import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import os
import hashlib
from PIL import Image
from datetime import datetime

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="PlantHealth AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# FILE PATHS AND MODEL DETAILS
# =========================================================
MODEL_PATH = "model/planthealth_mobilenetv2_app.keras"
CLASS_FILE = "class_names.json"
HISTORY_FILE = "prediction_history.csv"

TEST_ACCURACY = 93.99
NUM_CLASSES = 38
IMAGE_SIZE = (224, 224)
LOW_CONFIDENCE_THRESHOLD = 50.0

HISTORY_COLUMNS = [
    "Image_Name",
    "Predicted_Disease",
    "Confidence",
    "Date_Time"
]

# =========================================================
# PROFESSIONAL BOTANICAL UI
# =========================================================
st.markdown("""
<style>
:root {
    --forest: #123c2b;
    --green: #24784f;
    --mint: #e8f4ec;
    --ink: #183528;
    --muted: #607568;
    --line: #dce8df;
}
.stApp {
    background: linear-gradient(180deg, #f7faf7 0%, #edf5ef 100%);
    color: var(--ink);
}
.block-container {
    max-width: 1280px;
    padding-top: 2rem;
    padding-bottom: 2.5rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(165deg, #103d2b 0%, #176344 60%, #1d7650 100%);
    border-right: 1px solid rgba(255,255,255,.12);
}
[data-testid="stSidebar"] * {
    color: #f4fff7 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 10px;
    border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,.10);
}
h1, h2, h3 {
    color: var(--forest);
    letter-spacing: -0.02em;
}
.hero {
    background: linear-gradient(120deg, #103d2b 0%, #176344 58%, #2b8a5d 100%);
    padding: 32px 36px;
    border-radius: 22px;
    color: white;
    margin-bottom: 26px;
    box-shadow: 0 12px 30px rgba(16,61,43,.14);
    position: relative;
    overflow: hidden;
}
.hero h1 {
    color: white;
    font-size: clamp(28px, 3vw, 40px);
    margin: 0 0 8px;
}
.hero p {
    color: #e0f4e7;
    font-size: 16px;
    margin: 4px 0;
}
.metric-card, [data-testid="stMetric"] {
    background: #fff;
    padding: 16px 18px;
    border: 1px solid var(--line);
    border-radius: 15px;
    box-shadow: 0 4px 14px rgba(20,65,43,.05);
}
[data-testid="stMetricLabel"] {
    color: #56836a;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #174b35;
    font-weight: 700;
}
.result-card {
    background: white;
    padding: 26px;
    border-radius: 18px;
    border: 1px solid var(--line);
    border-left: 6px solid #238653;
    box-shadow: 0 8px 24px rgba(20,65,43,.07);
}
[data-testid="stFileUploader"] {
    background: white;
    border: 1.5px dashed #65a783;
    border-radius: 15px;
    padding: 14px;
}
.stButton > button, .stDownloadButton > button {
    background: #176b45;
    color: white;
    border-radius: 10px;
    border: 1px solid #176b45;
    padding: 10px 20px;
    font-weight: 600;
    transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #0e5032;
    border-color: #0e5032;
    color: white;
    transform: translateY(-1px);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stAlert"] {
    border-radius: 12px;
}
hr {
    border-color: var(--line);
}
.footer {
    text-align: center;
    padding: 28px 16px 12px;
    color: var(--muted);
    font-size: 13px;
}
@media (max-width: 768px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .hero { padding: 24px; border-radius: 16px; }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD CLASS NAMES
# =========================================================
if not os.path.exists(CLASS_FILE):
    st.error(f"Missing file: {CLASS_FILE}")
    st.stop()

try:
    with open(CLASS_FILE, "r", encoding="utf-8") as file:
        class_names = json.load(file)
except Exception as error:
    st.error(f"Could not read class_names.json: {error}")
    st.stop()

if not isinstance(class_names, list) or len(class_names) != NUM_CLASSES:
    found = len(class_names) if isinstance(class_names, list) else "not a list"
    st.error(f"Expected a list of {NUM_CLASSES} class names, but found {found}.")
    st.stop()

# =========================================================
# LOAD TRAINED MODEL
# =========================================================
@st.cache_resource
@st.cache_resource
def load_model():
    from keras.layers import Dense

    class CompatibleDense(Dense):
        @classmethod
        def from_config(cls, config):
            config = dict(config)
            config.pop("quantization_config", None)
            return cls(**config)

    custom_objects = {
        "Dense": CompatibleDense,
        "keras.layers.Dense": CompatibleDense,
        "keras.src.layers.core.dense.Dense": CompatibleDense
    }

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        custom_objects=custom_objects,
        safe_mode=False
    )

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()

# =========================================================
# HISTORY FUNCTIONS
# =========================================================
def load_history():
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    try:
        history = pd.read_csv(HISTORY_FILE)

        rename_map = {
            "Date_Timestamp": "Date_Time",
            "DateTime": "Date_Time",
            "Predicted Disease": "Predicted_Disease",
            "Image": "Image_Name"
        }
        history = history.rename(columns=rename_map)

        for column in HISTORY_COLUMNS:
            if column not in history.columns:
                history[column] = np.nan

        history = history[HISTORY_COLUMNS].copy()
        history["Confidence"] = pd.to_numeric(
            history["Confidence"], errors="coerce"
        )
        history["Date_Time"] = pd.to_datetime(
            history["Date_Time"], errors="coerce"
        )
        history = history.dropna(
            subset=["Predicted_Disease", "Confidence"]
        )
        return history

    except Exception as error:
        st.warning(f"Prediction history could not be read: {error}")
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_prediction(image_name, disease, confidence):
    record = pd.DataFrame([{
        "Image_Name": image_name,
        "Predicted_Disease": disease,
        "Confidence": round(float(confidence), 2),
        "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])

    file_exists = os.path.exists(HISTORY_FILE)
    record.to_csv(
        HISTORY_FILE,
        mode="a" if file_exists else "w",
        header=not file_exists,
        index=False
    )


def prepare_image(pil_image):
    resized = pil_image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("# 🌿 PlantHealth AI")
    st.caption("INTELLIGENT AGRICULTURE")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "🏠 Dashboard",
            "🔬 Disease Detection",
            "📜 Prediction History",
            "📊 Analytics",
            "ℹ️ About Project"
        ]
    )

    st.divider()
    st.markdown("### MODEL INFORMATION")
    st.write("🧠 MobileNetV2 Deep Learning")
    st.write(f"🌱 {NUM_CLASSES} output classes")
    st.write(f"📈 Test Accuracy: {TEST_ACCURACY:.2f}%")
    st.caption("Accuracy is from the recorded held-out test evaluation.")
    st.divider()
    st.caption("PlantHealth AI | 2026")

# =========================================================
# COMMON HEADER
# =========================================================
st.markdown("""
<div class="hero">
    <h1>🌿 PlantHealth AI</h1>
    <p>AI-Powered Plant Disease Detection and Analysis</p>
    <p>Smart technology for healthier plants and better agriculture.</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# DASHBOARD
# =========================================================
if page == "🏠 Dashboard":
    history = load_history()
    total_predictions = len(history)

    st.title("Welcome to PlantHealth AI")
    st.write(
        "An image-classification application that analyzes plant leaf "
        "images and predicts one of the categories learned by the model."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Disease / Healthy Classes", NUM_CLASSES)
    c2.metric("Model Test Accuracy", f"{TEST_ACCURACY:.2f}%")
    c3.metric("Saved Predictions", total_predictions)

    st.divider()
    st.subheader("How PlantHealth AI Works")
    step1, step2, step3 = st.columns(3)

    with step1:
        with st.container(border=True):
            st.markdown("### 📸 Upload Image")
            st.write("Choose a clear, well-lit photograph of a plant leaf.")
            st.caption("STEP 01")

    with step2:
        with st.container(border=True):
            st.markdown("### 🧠 AI Analysis")
            st.write("The trained model analyzes the image at 224 × 224 pixels.")
            st.caption("STEP 02")

    with step3:
        with st.container(border=True):
            st.markdown("### 🌱 View Results")
            st.write("Review the predicted class and the top three model scores.")
            st.caption("STEP 03")

    st.divider()
    st.subheader("Project Highlights")
    h1, h2 = st.columns(2)

    with h1:
        with st.container(border=True):
            st.markdown("### 🌿 38 Plant Classes")
            st.write(
                "Supports the plant leaf categories represented in the trained model."
            )

    with h2:
        with st.container(border=True):
            st.markdown("### 📊 Prediction Insights")
            st.write(
                "Review saved predictions, explore analytics, and download history."
            )

    if total_predictions:
        st.subheader("Recent Predictions")
        recent = history.sort_values(
            "Date_Time", ascending=False
        ).head(5).copy()
        recent["Date_Time"] = recent["Date_Time"].dt.strftime(
            "%d %b %Y, %I:%M %p"
        )
        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True
        )

    st.success("Select Disease Detection from the sidebar to analyze a leaf.")

# =========================================================
# DISEASE DETECTION
# =========================================================
elif page == "🔬 Disease Detection":
    st.title("🌿 Plant Disease Detection")

    st.markdown("""
    <div class="metric-card" style="margin-bottom:20px;">
        <h3 style="color:#174b35;">Discover the health of your plants</h3>
        <p style="color:#56836a;">
            Upload a clear plant leaf photograph. The trained AI model
            analyzes the image and predicts the most likely disease category.
        </p>
        <p style="color:#238653; font-weight:600;">
            Supported formats: JPG, JPEG and PNG
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your plant leaf image",
        type=["jpg", "jpeg", "png"],
        key="leaf_image_uploader"
    )

    if uploaded_file is not None:
        try:
            image_bytes = uploaded_file.getvalue()
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            image = Image.open(uploaded_file).convert("RGB")

            left, right = st.columns([1.1, 1])

            with left:
                st.image(
                    image,
                    caption="Uploaded Plant Leaf",
                    use_container_width=True
                )

            with right:
                st.subheader("Image Information")
                st.write(f"**Filename:** {uploaded_file.name}")
                st.write(
                    f"**Image dimensions:** {image.size[0]} × {image.size[1]}"
                )
                st.write("**Input format:** RGB")
                st.info("Use a clear, well-lit image with the leaf visible.")

                if st.button("🔍 Analyze Plant Image", type="primary"):
                    with st.spinner("Analyzing your plant image..."):
                        input_array = prepare_image(image)
                        scores = model.predict(input_array, verbose=0)[0]

                        if len(scores) != len(class_names):
                            st.error(
                                "The model output count does not match "
                                "class_names.json. Verify the class order "
                                "used during training."
                            )
                            st.stop()

                        top_indices = np.argsort(scores)[-3:][::-1]
                        best_index = int(top_indices[0])
                        best_class = class_names[best_index]
                        confidence = float(scores[best_index]) * 100.0

                        prediction_result = {
                            "image_hash": image_hash,
                            "image_name": uploaded_file.name,
                            "disease": best_class,
                            "confidence": confidence,
                            "top_predictions": [
                                {
                                    "disease": class_names[int(index)],
                                    "confidence": float(scores[index]) * 100.0
                                }
                                for index in top_indices
                            ]
                        }

                        if (
                            st.session_state.get("last_saved_image_hash")
                            != image_hash
                        ):
                            save_prediction(
                                uploaded_file.name,
                                best_class,
                                confidence
                            )
                            st.session_state["last_saved_image_hash"] = image_hash

                        st.session_state["last_prediction"] = prediction_result

            result = st.session_state.get("last_prediction")

            if result and result.get("image_hash") == image_hash:
                st.divider()
                st.subheader("🌿 Prediction Result")

                if result["confidence"] < LOW_CONFIDENCE_THRESHOLD:
                    st.error("Invalid image! Please upload a clear plant leaf image.")
                else:
                    st.markdown(
                        f"""
                        <div class="result-card">
                        <p style="color:#56836a; margin-bottom:4px;">
                            MOST LIKELY MODEL PREDICTION
                        </p>
                        <h2>{result["disease"]}</h2>
                        <h1 style="color:#238653;">
                            {result["confidence"]:.2f}%
                        </h1>
                        <p style="color:#56836a;">Model confidence score</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                    st.divider()
                    st.subheader("📊 Top 3 Predictions")

                    for rank, item in enumerate(
                        result["top_predictions"], start=1
                    ):
                        st.markdown(f"**{rank}. {item['disease']}**")
                        st.progress(
                            min(max(item["confidence"] / 100.0, 0.0), 1.0)
                        )
                        st.caption(
                            f"Model score: {item['confidence']:.2f}%"
                        )

                    st.warning(
                        "This is an AI model prediction, not a confirmed plant "
                        "disease diagnosis. Model confidence is not a guarantee "
                        "of correctness. Consult an agricultural expert for confirmation."
                    )

        except Exception as error:
            st.error(f"Image processing error: {error}")

# =========================================================
# PREDICTION HISTORY
# =========================================================
elif page == "📜 Prediction History":
    st.title("📜 Prediction History")
    st.write("View and download the predictions saved by PlantHealth AI.")

    history = load_history()

    if history.empty:
        st.info("No prediction history available yet.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Total Records", len(history))
        c2.metric(
            "Average Model Score",
            f"{history['Confidence'].mean():.2f}%"
        )

        st.divider()
        display_history = history.sort_values(
            "Date_Time", ascending=False
        ).copy()
        display_history["Date_Time"] = display_history["Date_Time"].dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        st.dataframe(
            display_history,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Prediction History",
            data=csv_data,
            file_name="planthealth_prediction_history.csv",
            mime="text/csv"
        )

        st.divider()
        st.caption("Clearing history permanently removes the local CSV records.")
        confirm_clear = st.checkbox(
            "I understand and want to clear prediction history."
        )

        if st.button(
            "🗑️ Clear Prediction History",
            disabled=not confirm_clear
        ):
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            st.success("Prediction history cleared.")
            st.rerun()

# =========================================================
# ANALYTICS
# =========================================================
elif page == "📊 Analytics":
    st.title("📊 Prediction Analytics")
    st.write(
        "Explore predictions recorded by this app. These charts describe "
        "app usage, not model accuracy."
    )

    history = load_history()

    if history.empty:
        st.info("No analytics available. Analyze some leaf images first.")
    else:
        filter1, filter2 = st.columns(2)

        with filter1:
            disease_options = ["All"] + sorted(
                history["Predicted_Disease"].dropna().unique().tolist()
            )
            selected_disease = st.selectbox(
                "Filter by predicted class",
                disease_options
            )

        with filter2:
            valid_dates = history["Date_Time"].dropna()
            if not valid_dates.empty:
                selected_dates = st.date_input(
                    "Filter by date",
                    value=(
                        valid_dates.min().date(),
                        valid_dates.max().date()
                    )
                )
            else:
                selected_dates = None

        filtered = history.copy()

        if selected_disease != "All":
            filtered = filtered[
                filtered["Predicted_Disease"] == selected_disease
            ]

        if selected_dates and len(selected_dates) == 2:
            start_date, end_date = selected_dates
            filtered = filtered[
                filtered["Date_Time"].dt.date.between(start_date, end_date)
            ]

        st.divider()

        if filtered.empty:
            st.info("No records match the selected filters.")
        else:
            st.subheader("Overview")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predictions", len(filtered))
            c2.metric(
                "Average Score",
                f"{filtered['Confidence'].mean():.2f}%"
            )
            c3.metric(
                "Highest Score",
                f"{filtered['Confidence'].max():.2f}%"
            )
            c4.metric(
                "Lowest Score",
                f"{filtered['Confidence'].min():.2f}%"
            )

            st.divider()
            st.subheader("Predicted Class Distribution")
            counts = (
                filtered["Predicted_Disease"]
                .value_counts()
                .rename_axis("Predicted Class")
                .reset_index(name="Count")
                .set_index("Predicted Class")
            )
            st.bar_chart(counts)

            st.divider()
            st.subheader("Confidence Scores by Uploaded Image")
            confidence_data = filtered[
                ["Image_Name", "Confidence"]
            ].copy()
            confidence_data["Image_Name"] = (
                confidence_data["Image_Name"].astype(str)
            )
            st.bar_chart(
                confidence_data.set_index("Image_Name")["Confidence"],
                y_label="Model score (%)"
            )

            st.divider()
            st.subheader("Prediction Confidence Over Time")
            trend = filtered.dropna(
                subset=["Date_Time"]
            ).sort_values("Date_Time")

            if not trend.empty:
                trend_chart = trend.set_index("Date_Time")[["Confidence"]]
                st.line_chart(
                    trend_chart,
                    y_label="Model score (%)"
                )
            else:
                st.info("No valid timestamps are available for the trend chart.")

# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "ℹ️ About Project":
    st.title("ℹ️ About PlantHealth AI")
    st.write(
        "PlantHealth AI is an image-classification application developed "
        "using Python, TensorFlow and Streamlit. It analyzes plant leaf "
        "images and predicts one of the 38 categories represented by its model."
    )

    st.divider()
    st.subheader("🎯 Project Objective")
    st.write(
        "The objective is to support early identification of possible plant "
        "health problems through AI-powered image analysis."
    )

    st.divider()
    st.subheader("⚙️ Technology Stack")
    technologies = [
        "Python",
        "TensorFlow and Keras",
        "MobileNetV2 transfer learning",
        "Streamlit",
        "NumPy",
        "Pandas",
        "Pillow",
        "Streamlit charts"
    ]

    left, right = st.columns(2)
    for index, technology in enumerate(technologies):
        with left if index % 2 == 0 else right:
            st.write(f"🌿 {technology}")

    st.divider()
    st.subheader("📊 Model Performance")
    c1, c2 = st.columns(2)
    c1.metric("Recorded Test Accuracy", f"{TEST_ACCURACY:.2f}%")
    c2.metric("Output Categories", NUM_CLASSES)

    st.caption(
        "The test accuracy shown here is the recorded evaluation result. "
        "It is not recalculated from the prediction history."
    )
    st.warning(
        "PlantHealth AI is an educational decision-support project. "
        "Its predictions should not replace professional agricultural diagnosis."
    )

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    <h3>🌿 PlantHealth AI</h3>
    AI-Powered Plant Disease Detection<br>
    Deep Learning Project | 2026
</div>
""", unsafe_allow_html=True)
