
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Model Comparison",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Machine Learning and Deep Learning Model Comparison")

file_path = "models/model_comparison.csv"

if os.path.exists(file_path):

    # Load ML results
    ml_results = pd.read_csv(file_path)

    # ANN results from the current test run
    ann_results = pd.DataFrame([{
        "Model": "ANN",
        "Accuracy": 0.7273,
        "Precision": 0.6200,
        "Recall": 0.5741,
        "F1 Score": 0.5962
    }])

    # Combine results
    results = pd.concat(
        [ml_results, ann_results],
        ignore_index=True
    )

    st.subheader("Model Performance Table")
    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(results["Model"], results["Accuracy"])

    ax.set_xlabel("Models")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=25)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("F1 Score Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(results["Model"], results["F1 Score"])

    ax.set_xlabel("Models")
    ax.set_ylabel("F1 Score")
    ax.set_title("Model F1 Score Comparison")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=25)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    best_model = results.loc[
        results["F1 Score"].idxmax()
    ]

    st.success(
        f"Best model based on F1 Score: {best_model['Model']} "
        f"({best_model['F1 Score']:.2%})"
    )

else:
    st.error("Model comparison file not found. Train the models first.")
