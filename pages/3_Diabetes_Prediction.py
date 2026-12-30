
import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diabetes Risk Prediction")
st.write("Enter the health-related details below.")

st.info(
    "This application provides an educational model estimate, "
    "not a medical diagnosis."
)

# Load trained model and preprocessing objects
@st.cache_resource
def load_model():
    model = joblib.load("models/random_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
    features = joblib.load("models/features.pkl")
    return model, scaler, features


try:
    model, scaler, features = load_model()
except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# Patient input form
with st.form("prediction_form"):

    st.subheader("Enter Patient Information")

    col1, col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=0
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
        "Predict Diabetes Risk",
        use_container_width=True
    )


# Prediction
if submitted:

    input_values = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age
    }

    # Arrange features in exactly the training order
    input_df = pd.DataFrame([input_values])
    input_df = input_df[features]

    # Handle zero values using the same training-data medians
    # Note: the medians are loaded from the original training process.
    # This temporary version uses the training dataset to obtain them.
    # We will save these values in the preprocessing pipeline next.

    from Database.db_connection import get_diabetes_data

    training_df = get_diabetes_data()

    columns_to_clean = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for column in columns_to_clean:
        training_df[column] = training_df[column].replace(0, np.nan)
        median_value = training_df[column].median()

        if input_df.loc[0, column] == 0:
            input_df.loc[0, column] = median_value

    # Scale inputs
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Estimated Model Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:
        st.warning(
            "The model classified this input as diabetes outcome 1. "
            "This is not a diagnosis. Please consult a healthcare professional."
        )
    else:
        st.success(
            "The model classified this input as diabetes outcome 0. "
            "This does not rule out diabetes."
        )

    # Show submitted inputs
    with st.expander("View entered patient information"):
        st.dataframe(input_df, use_container_width=True)

    # Debug information
    with st.expander("Technical model information"):
        st.write("Prediction class:", int(prediction))
        st.write("Raw model probability:", float(probability))
        st.write("Scaled input:", input_scaled)

    st.info(
        "This educational model uses the Pima Indians Diabetes dataset. "
        "Its estimates are not validated for individual clinical decisions "
        "and may not generalize to other populations."
    )
