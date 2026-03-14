import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="PCOS Prediction System",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 PCOS Prediction System")
st.markdown("Machine Learning Based PCOS Detection")

# -----------------------------
# Load Model Artifacts
# -----------------------------
@st.cache_resource
def load_artifacts():

    try:
        model = joblib.load("model_artifacts/best_model_random_forest.joblib")
        scaler = joblib.load("model_artifacts/feature_scaler.joblib")

        with open("model_artifacts/model_metadata.json", "r") as f:
            metadata = json.load(f)

        feature_names = metadata["feature_names"]
        target_column = metadata.get("target_column", None)

        return model, scaler, feature_names, target_column

    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None, None


model, scaler, feature_names, target_column = load_artifacts()

# Stop if model not loaded
if model is None:
    st.stop()

# -----------------------------
# Sidebar Navigation
# -----------------------------
menu = st.sidebar.selectbox(
    "Navigation",
    ["Single Prediction", "Batch Prediction (Upload CSV)"]
)

# =====================================================
# 1️⃣ SINGLE PREDICTION
# =====================================================
if menu == "Single Prediction":

    st.header("🔍 Enter Patient Details")

    input_data = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        if i % 2 == 0:
            input_data[feature] = col1.number_input(feature, value=0.0)
        else:
            input_data[feature] = col2.number_input(feature, value=0.0)

    if st.button("Predict PCOS"):

        try:
            input_df = pd.DataFrame([input_data])

            input_scaled = scaler.transform(input_df)

            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("⚠️ High Risk of PCOS Detected")
            else:
                st.success("✅ Low Risk of PCOS")

            st.write("### Prediction Probability")
            st.write(f"PCOS Negative: {probability[0]*100:.2f}%")
            st.write(f"PCOS Positive: {probability[1]*100:.2f}%")

            st.progress(float(probability[1]))

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# =====================================================
# 2️⃣ BATCH PREDICTION
# =====================================================
elif menu == "Batch Prediction (Upload CSV)":

    st.header("📂 Upload CSV File for Batch Prediction")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            st.write("Uploaded Data Preview:")
            st.dataframe(data.head())

            # Check required features
            missing_cols = [col for col in feature_names if col not in data.columns]

            if missing_cols:
                st.error(f"Missing Columns: {missing_cols}")
                st.stop()

            features = data[feature_names]

            # Scale features
            data_scaled = scaler.transform(features)

            # Predict
            predictions = model.predict(data_scaled)
            probabilities = model.predict_proba(data_scaled)

            results = data.copy()
            results["Prediction"] = predictions
            results["PCOS_Probability"] = probabilities[:, 1]

            st.success("Prediction Completed!")
            st.dataframe(results.head())

            # Download predictions
            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Predictions CSV",
                data=csv,
                file_name="pcos_predictions.csv",
                mime="text/csv"
            )

            # Confusion matrix if target available
            if target_column and target_column in data.columns:

                st.subheader("Confusion Matrix")

                cm = confusion_matrix(data[target_column], predictions)

                fig, ax = plt.subplots()

                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)

                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")

                st.pyplot(fig)

        except Exception as e:
            st.error(f"Error processing CSV: {e}")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Developed using Machine Learning & Streamlit 🚀")