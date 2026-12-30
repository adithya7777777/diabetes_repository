
import streamlit as st
import os

st.set_page_config(
    page_title="Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Diabetes Data Analysis")

st.write(
    "Explore the dataset through statistical summaries "
    "and visualizations."
)

# Visualization paths
charts = {
    "Outcome Distribution": "outputs/eda/outcome_distribution.png",
    "Age Distribution": "outputs/eda/age_distribution.png",
    "Glucose Analysis": "outputs/eda/glucose_analysis.png",
    "BMI Analysis": "outputs/eda/bmi_analysis.png",
    "Correlation Heatmap": "outputs/eda/correlation_heatmap.png"
}

# Display charts
for title, path in charts.items():

    st.subheader(title)

    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning(f"Chart not found: {path}")

st.success("Data analysis page loaded successfully!")
