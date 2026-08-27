from functools import lru_cache
from pathlib import Path
import pickle
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


def load_model(model_filename):
    """Load a trained model once and reuse it."""
    model_path = MODEL_DIR / model_filename
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run 'python train_models.py' first."
        )

    with model_path.open("rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=None)
def get_model(model_filename):
    return load_model(model_filename)


def _predict(model_filename, data, columns):
    model = get_model(model_filename)
    input_data = pd.DataFrame([data], columns=columns)
    return int(model.predict(input_data)[0])


DIABETES_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

PARKINSONS_COLUMNS = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA",
    "spread1", "spread2", "D2", "PPE"
]


def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness,
                     insulin, bmi, diabetes_pedigree_function, age):
    prediction = _predict(
        "diabetes_model.sav",
        [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi,
         diabetes_pedigree_function, age],
        DIABETES_COLUMNS,
    )
    return "Disease Detected" if prediction == 1 else "No Disease Detected"


def predict_heart_disease(age, sex, cp, trestbps, chol, fbs, restecg,
                          thalach, exang, oldpeak, slope, ca, thal):
    prediction = _predict(
        "heart_disease_model.sav",
        [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
         oldpeak, slope, ca, thal],
        HEART_COLUMNS,
    )
    return "Disease Detected" if prediction == 1 else "No Disease Detected"


def predict_parkinsons(fo, fhi, flo, jitter_pct, jitter_abs, rap, ppq,
                       jitter_ddp, shimmer, shimmer_db, apq3, apq5, apq,
                       dda, nhr, hnr, rpde, dfa, spread1, spread2, d2, ppe):
    prediction = _predict(
        "parkinsons_model.sav",
        [fo, fhi, flo, jitter_pct, jitter_abs, rap, ppq, jitter_ddp, shimmer,
         shimmer_db, apq3, apq5, apq, dda, nhr, hnr, rpde, dfa, spread1,
         spread2, d2, ppe],
        PARKINSONS_COLUMNS,
    )
    return "Disease Detected" if prediction == 1 else "No Disease Detected"


if __name__ == "__main__":
    print("Testing Prediction Functions...\n")
    print("Diabetes Test:", predict_diabetes(1, 85, 66, 29, 0, 26.6, 0.351, 31))
    print("Heart Test:", predict_heart_disease(41, 0, 1, 130, 204, 0, 0, 172, 0, 1.4, 2, 0, 2))
    print("Parkinson's Test:", predict_parkinsons(
        119.992, 157.302, 74.997, 0.00784, 0.00007, 0.0037, 0.00554,
        0.01109, 0.04374, 0.426, 0.02182, 0.0313, 0.02971, 0.06545,
        0.02211, 21.033, 0.414783, 0.815285, -4.813031, 0.266482,
        2.301442, 0.284654
    ))
