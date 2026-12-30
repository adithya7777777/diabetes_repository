
import pandas as pd
from Database.db_connection import get_diabetes_data


def answer_dataset_question(question):

    df = get_diabetes_data()

    question = question.lower()

    total_patients = len(df)

    diabetic_count = int((df["Outcome"] == 1).sum())
    non_diabetic_count = int((df["Outcome"] == 0).sum())

    if any(word in question for word in ["total", "how many patients", "number of patients", "dataset size"]):
        return f"The dataset contains {total_patients} patient records."

    elif "diabetes" in question or "diabetic" in question:

        if any(word in question for word in ["how many", "count", "number"]):
            return f"The dataset contains {diabetic_count} patients with a diabetes outcome."

    elif "non-diabetic" in question or "without diabetes" in question:
        return f"The dataset contains {non_diabetic_count} patients without a diabetes outcome."

    elif "average glucose" in question or "mean glucose" in question:
        return f"The average glucose level in the dataset is {df['Glucose'].mean():.2f}."

    elif "average bmi" in question or "mean bmi" in question:
        return f"The average BMI in the dataset is {df['BMI'].mean():.2f}."

    elif "average age" in question or "mean age" in question:
        return f"The average age in the dataset is {df['Age'].mean():.2f} years."

    return None
