from src.preprocessing import preprocess_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import  accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
import pandas as pd
import joblib
import os

def train_models():

    # Get preprocessed data
    X_train, X_test, y_train, y_test, scaler, features = preprocess_data()

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "SVM": CalibratedClassifierCV(
            SVC(kernel="rbf", random_state=42),
            method="sigmoid",
            cv=5
)
    }

    results = []

    os.makedirs("models", exist_ok=True)

    # Train and evaluate
    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4)
        })

        print(f"\n{name}")
        print(classification_report(y_test, predictions, zero_division=0))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        # Save trained model
        filename = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, os.path.join("models", filename))

    # Save scaler
    joblib.dump(scaler, "models/scaler.pkl")

    # Save feature names
    joblib.dump(features, "models/features.pkl")

    results_df = pd.DataFrame(results)

    results_df.to_csv("models/model_comparison.csv", index=False)

    print("\nMODEL COMPARISON")
    print(results_df)

    return results_df


if __name__ == "__main__":
    train_models()
