
import streamlit as st
from Database.db_connection import get_diabetes_data

st.title("🩺 Diabetes Risk Prediction System")

st.markdown("""
### Welcome to the Project Dashboard

This project combines Data Science, Machine Learning,
Deep Learning and Natural Language Processing to analyse
diabetes-related data and provide educational healthcare information.
""")

st.divider()


@st.cache_data
def load_data():
    return get_diabetes_data()


try:
    df = load_data()

    total = len(df)
    diabetic = int((df["Outcome"] == 1).sum())
    non_diabetic = int((df["Outcome"] == 0).sum())

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", total)
    c2.metric("Diabetic Records", diabetic)
    c3.metric("Non-Diabetic Records", non_diabetic)

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

except Exception as e:
    st.error(f"Database connection error: {e}")

st.divider()

st.subheader("Project Modules")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    - Data Analysis
    - Model Comparison
    - Diabetes Prediction
    - ANN Prediction
    """)

with col2:
    st.markdown("""
    - Dataset Overview
    - About Project
    - Diabetes Chatbot
    """)

st.info(
    "This is an educational project. Model predictions "
    "are not medical diagnoses."
)
