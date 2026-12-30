
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from Database.db_connection import get_diabetes_data

st.set_page_config(
    page_title="ANN Diabetes Prediction",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Diabetes Prediction Using ANN")
st.write(
    "Predict diabetes outcome using an Artificial Neural Network "
    "(Deep Learning) model."
)

st.info(
    "This application is for educational and research purposes only. "
    "It does not provide a medical diagnosis."
)

# Load trained ANN model
@st.cache_resource
def load_ann_model():
    return tf.keras.models.load_model("models/diabetes_ann.keras")

@st.cache_resource
def load_scaler():
    return joblib.load("models/scaler.pkl")

@st.cache_resource
def load_features():
    return joblib.load("models/features.pkl")

@st.cache_data
def load_medians():
    df = get_diabetes_data()
    df = df.drop(columns=["Patient_ID"])

    columns_to_clean = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    df[columns_to_clean] = df[columns_to_clean].replace(0, np.nan)

    return df[columns_to_clean].median().to_dict()


try:
    model = load_ann_model()
    scaler = load_scaler()
    features = load_features()
    medians = load_medians()

    st.success("ANN model loaded successfully!")

    st.subheader("Enter Patient Details")

    with st.form("ann_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input(
                "Pregnancies",
                min_value=0,
                max_value=20,
                value=1
            )

            glucose = st.number_input(
                "Glucose",
                min_value=0.0,
                max_value=300.0,
                value=120.0
            )

            blood_pressure = st.number_input(
                "Blood Pressure",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            skin_thickness = st.number_input(
                "Skin Thickness",
                min_value=0.0,
                max_value=100.0,
                value=20.0
            )

        with col2:
            insulin = st.number_input(
                "Insulin",
                min_value=0.0,
                max_value=900.0,
                value=80.0
            )

            bmi = st.number_input(
                "BMI",
                min_value=0.0,
                max_value=80.0,
                value=25.0
            )

            diabetes_pedigree = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=3.0,
                value=0.5
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30
            )

        submitted = st.form_submit_button(
            "Predict Using ANN",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree,
            "Age": age
        }

        input_df = pd.DataFrame([input_data])

        # Replace zero values using training dataset medians
        for column in medians:
            if input_df.loc[0, column] == 0:
                input_df.loc[0, column] = medians[column]

        # Arrange columns in the original training order
        input_df = input_df[features]

        # Scale input
        scaled_input = scaler.transform(input_df)

        # ANN prediction
        probability = model.predict(
            scaled_input,
            verbose=0
        )[0][0]

        prediction = 1 if probability >= 0.5 else 0

        st.divider()
        st.subheader("ANN Prediction Result")

        st.metric(
            "Model-estimated probability for Outcome = 1",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.error("ANN Prediction: Diabetes outcome predicted (Class 1)")
        else:
            st.success("ANN Prediction: Non-diabetes outcome predicted (Class 0)")

        st.subheader("Entered Patient Details")
        st.dataframe(input_df, use_container_width=True)

        st.caption(
            "The percentage is the ANN model's estimated probability, "
            "not a confirmed medical risk or diagnosis. Consult a "
            "qualified healthcare professional for medical assessment."
        )

except Exception as e:
    st.error(f"Unable to load or run ANN prediction: {e}")
