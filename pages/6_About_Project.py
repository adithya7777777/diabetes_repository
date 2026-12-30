
import streamlit as st

st.set_page_config(
    page_title="About Project",
    page_icon="ℹ️",
    layout="wide"
)

st.title("ℹ️ About Our Project")

st.header(
    "Diabetes Risk Prediction and Healthcare Assistance System"
)

st.write(
    "A Data Science and Artificial Intelligence based system "
    "for diabetes data analysis and prediction."
)

st.info(
    "This project is developed for educational and research purposes. "
    "It is not a substitute for professional medical diagnosis."
)

# Project Introduction
st.subheader("1. Project Introduction")

st.write("""
Diabetes is a major health concern worldwide. Early awareness and
analysis of health-related parameters can help people understand
potential diabetes risk.

Our project develops a data-driven system that analyses patient
health information and predicts diabetes outcomes using Machine
Learning and Deep Learning techniques.
""")

# Problem Statement
st.subheader("2. Problem Statement")

st.write("""
People may not be aware of the relationship between health parameters
such as glucose level, BMI, blood pressure and diabetes.

The project aims to analyse these parameters and demonstrate how
Data Science and Artificial Intelligence can be used for diabetes
outcome prediction and health awareness.
""")

# Objectives
st.subheader("3. Project Objectives")

objectives = [
    "Store and retrieve diabetes records using MySQL.",
    "Perform data cleaning and preprocessing.",
    "Analyse patient health parameters using Data Science.",
    "Build and compare multiple Machine Learning models.",
    "Develop an Artificial Neural Network using Deep Learning.",
    "Provide an interactive diabetes prediction application.",
    "Provide general diabetes awareness through an NLP chatbot."
]

for objective in objectives:
    st.markdown(f"- {objective}")

# Technologies
st.subheader("4. Technologies Used")

technologies = {
    "Programming Language": "Python",
    "Database": "MySQL",
    "Data Processing": "Pandas, NumPy",
    "Data Visualization": "Matplotlib, Seaborn",
    "Machine Learning": "Scikit-learn",
    "Deep Learning": "TensorFlow and Keras",
    "Web Application": "Streamlit",
    "Natural Language Processing": "Python NLP libraries"
}

st.table(
    {
        "Technology": list(technologies.keys()),
        "Purpose": list(technologies.values())
    }
)

# Models
st.subheader("5. Prediction Models")

models = [
    "Logistic Regression",
    "K-Nearest Neighbors (KNN)",
    "Decision Tree",
    "Random Forest",
    "Support Vector Machine (SVM)",
    "Artificial Neural Network (ANN)"
]

for model in models:
    st.markdown(f"- {model}")

# Results
st.subheader("6. Model Performance")

st.write(
    "The following results were obtained from our current "
    "80:20 train-test split."
)

results = {
    "Model": [
        "Logistic Regression",
        "KNN",
        "Decision Tree",
        "Random Forest",
        "SVM",
        "ANN"
    ],
    "Accuracy": [
        "70.78%", "75.32%", "68.18%",
        "77.92%", "74.03%", "72.73%"
    ],
    "F1 Score": [
        "54.55%", "63.46%", "51.49%",
        "66.00%", "60.00%", "59.62%"
    ]
}

st.dataframe(results, use_container_width=True)

st.write(
    "Random Forest achieved the highest accuracy and F1 score "
    "among the evaluated models in this experiment."
)

# Methodology
st.subheader("7. Project Workflow")

workflow = [
    "Dataset Collection",
    "MySQL Database Storage",
    "Data Retrieval",
    "Data Cleaning and Preprocessing",
    "Exploratory Data Analysis",
    "Machine Learning Model Training",
    "ANN Model Training",
    "Model Evaluation",
    "Streamlit Application"
]

for index, step in enumerate(workflow, start=1):
    st.markdown(f"**{index}.** {step}")

# Limitations
st.subheader("8. Project Limitations")

st.write("""
- The project uses the Pima Indians Diabetes Dataset, which represents
  a specific population.
- The dataset has a limited number of records.
- Model predictions may not generalize to all populations.
- Predicted probabilities are not calibrated clinical risk estimates.
- The application cannot diagnose diabetes.
""")

# Future Scope
st.subheader("9. Future Scope")

future_scope = [
    "Integrate a more diverse and larger healthcare dataset.",
    "Improve model performance through further experimentation.",
    "Develop an NLP chatbot for diabetes-related educational information.",
    "Explore additional Deep Learning techniques.",
    "Improve the user interface and reporting features."
]

for item in future_scope:
    st.markdown(f"- {item}")

st.divider()

st.subheader("Conclusion")

st.write("""
This project demonstrates how Data Science, Machine Learning and
Deep Learning can be combined to analyse diabetes-related data and
build an interactive prediction system for educational purposes.
""")

st.success("Thank you!")
