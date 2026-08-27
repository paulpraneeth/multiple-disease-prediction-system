import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import preprocess_datasets

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def evaluate_and_save(model, X_test, y_test, model_path, disease_name):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy for {disease_name}: {accuracy * 100:.2f}%")

    with model_path.open("wb") as file:
        pickle.dump(model, file)
    print(f"Model saved successfully: {model_path}\n")


if __name__ == "__main__":
    print("------------------------------------------")
    print("Starting Model Training Process...")
    print("------------------------------------------\n")

    d_X_train, d_X_test, d_y_train, d_y_test = preprocess_datasets.preprocess_diabetes_data()
    if d_X_train is not None:
        print("Training Random Forest model for Diabetes...")
        diabetes_model = RandomForestClassifier(random_state=42)
        diabetes_model.fit(d_X_train, d_y_train)
        evaluate_and_save(
            diabetes_model, d_X_test, d_y_test,
            MODEL_DIR / "diabetes_model.sav", "Diabetes"
        )

    h_X_train, h_X_test, h_y_train, h_y_test = preprocess_datasets.preprocess_heart_data()
    if h_X_train is not None:
        print("Training Logistic Regression model for Heart Disease...")
        heart_model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42, max_iter=1000))
    ])
        heart_model.fit(h_X_train, h_y_train)
        evaluate_and_save(
            heart_model, h_X_test, h_y_test,
            MODEL_DIR / "heart_disease_model.sav", "Heart Disease"
        )

    p_X_train, p_X_test, p_y_train, p_y_test = preprocess_datasets.preprocess_parkinsons_data()
    if p_X_train is not None:
        print("Training scaled SVM model for Parkinson's Disease...")
        parkinsons_model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="linear", random_state=42)),
        ])
        parkinsons_model.fit(p_X_train, p_y_train)
        evaluate_and_save(
            parkinsons_model, p_X_test, p_y_test,
            MODEL_DIR / "parkinsons_model.sav", "Parkinson's Disease"
        )

    print("------------------------------------------")
    print("All models have been trained and saved successfully!")
    print("------------------------------------------")
