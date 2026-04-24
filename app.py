import json
import joblib
import pandas as pd
import streamlit as st

# =============================
# PATHS
# =============================
MODEL_PATH = r"C:\Users\rjpiy\OneDrive\Desktop\depression\artifacts\best_model.pkl"
META_PATH = r"C:\Users\rjpiy\OneDrive\Desktop\depression\artifacts\metadata.json"

# =============================
# LOAD MODEL
# =============================
model = joblib.load(MODEL_PATH)

with open(META_PATH, "r") as f:
    meta = json.load(f)

selected_features = meta["selected_features"]
feature_info = meta["feature_info"]

# =============================
# UI
# =============================
st.set_page_config(page_title="Depression Prediction", layout="centered")
st.title("🧠 Depression Prediction System")

user_data = {}

CITY_OPTIONS = [
    "Delhi", "Mumbai", "Bangalore", "Hyderabad",
    "Chennai", "Kolkata", "Pune", "Ahmedabad"
]

YES_NO = ["No", "Yes"]

# =============================
# INPUT LOOP
# =============================
for feature in selected_features:

    if feature.lower() == "id":
        continue

    info = feature_info.get(feature, {})
    kind = info.get("kind", "categorical")

    # =========================
    # CITY FIX
    # =========================
    if feature.lower() == "city":
        user_data[feature] = st.selectbox("City", CITY_OPTIONS)

    # =========================
    # YES/NO FIX
    # =========================
    elif feature in ["Have you ever had suicidal thoughts ?", "Family History of Mental Illness"]:
        user_data[feature] = st.selectbox(feature, YES_NO)

    elif feature == "Gender":
        user_data[feature] = st.selectbox("Gender", ["Male", "Female"])

    # =========================
    # NUMERIC FIX (IMPORTANT 🔥)
    # =========================
    elif kind == "numeric":

        if feature == "Age":
            user_data[feature] = st.slider(feature, 10, 100, 20)

        elif feature == "Academic Pressure":
            user_data[feature] = st.slider(feature, 1, 10, 5)

        elif feature == "Work Pressure":
            user_data[feature] = st.slider(feature, 1, 10, 5)

        elif feature == "Study Satisfaction":
            user_data[feature] = st.slider(feature, 1, 10, 5)

        elif feature == "Job Satisfaction":
            user_data[feature] = st.slider(feature, 1, 10, 5)

        elif feature == "Financial Stress":
            user_data[feature] = st.slider(feature, 1, 10, 5)

        elif feature == "CGPA":
            user_data[feature] = st.slider(feature, 0.0, 10.0, 7.0)

        elif feature == "Work/Study Hours":
            user_data[feature] = st.slider(feature, 0.0, 12.0, 4.0)

        else:
            user_data[feature] = st.number_input(feature, value=0)

    # =========================
    # OTHER CATEGORICAL
    # =========================
    else:
        categories = info.get("categories", [])
        categories = [str(c) for c in categories if str(c) != "nan"]

        if not categories:
            categories = ["Unknown"]

        user_data[feature] = st.selectbox(feature, categories)

# =============================
# PREDICTION
# =============================
if st.button("Predict"):

    input_df = pd.DataFrame([user_data])

    # Fix missing columns (id issue)
    for col in selected_features:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[selected_features]

    prediction = model.predict(input_df)[0]

    try:
        prob = model.predict_proba(input_df)[0][1]
    except:
        prob = None

    st.markdown("---")

    if prediction == 1:
        st.error("⚠️ High Risk of Depression")
    else:
        st.success("✅ Low Risk of Depression")

    if prob:
        st.write(f"Confidence: {prob*100:.2f}%")
