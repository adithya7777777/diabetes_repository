
import matplotlib.pyplot as plt
import seaborn as sns
import os

from Database.db_connection import get_diabetes_data


def perform_eda():

    # Retrieve dataset from MySQL
    df = get_diabetes_data()

    # Create output folder
    os.makedirs("outputs/eda", exist_ok=True)

    # Remove Patient_ID
    df = df.drop(columns=["Patient_ID"])

    # 1. Diabetes Outcome Distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Outcome")
    plt.title("Diabetes Outcome Distribution")
    plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
    plt.ylabel("Number of Patients")
    plt.savefig("outputs/eda/outcome_distribution.png")
    plt.close()

    # 2. Age Distribution
    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="Age", kde=True)
    plt.title("Age Distribution")
    plt.savefig("outputs/eda/age_distribution.png")
    plt.close()

    # 3. Glucose by Outcome
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="Outcome", y="Glucose")
    plt.title("Glucose Level by Diabetes Outcome")
    plt.savefig("outputs/eda/glucose_analysis.png")
    plt.close()

    # 4. BMI by Outcome
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="Outcome", y="BMI")
    plt.title("BMI by Diabetes Outcome")
    plt.savefig("outputs/eda/bmi_analysis.png")
    plt.close()

    # 5. Correlation Heatmap
    plt.figure(figsize=(10, 7))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/eda/correlation_heatmap.png")
    plt.close()

    # 6. Statistical Summary
    print("\nSTATISTICAL SUMMARY")
    print(df.describe())

    print("\nEDA completed successfully!")
    print("Visualizations saved in outputs/eda/")


if __name__ == "__main__":
    perform_eda()
