import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from Database.db_connection import get_diabetes_data

def preprocess_data():

    df = get_diabetes_data()

    # Create a copy
    df = df.copy()

    # Remove Patient_ID
    df = df.drop(columns=["Patient_ID"])

    # Replace invalid zero values with NaN
    columns_to_clean = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    df[columns_to_clean] = df[columns_to_clean].replace(0, pd.NA)

    # Fill missing values using median
    for column in columns_to_clean:
        df[column] = df[column].fillna(df[column].median())

    # Separate features and target
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler,
        X.columns.tolist()
    )


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler, features = preprocess_data()

    print("Preprocessing completed successfully!")

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    print("Training target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)

    print("Features:", features)
