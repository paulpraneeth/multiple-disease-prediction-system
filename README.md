# Multiple Disease Prediction System ⚕️

A final-year college project that uses machine learning and Streamlit to provide predictions for Diabetes, Heart Disease, and Parkinson's Disease.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Models
- Diabetes: Random Forest Classifier
- Heart Disease: Logistic Regression
- Parkinson's Disease: StandardScaler + linear SVM

## Project Structure
```text
Multiple Disease Prediction System/
├── app.py
├── prediction_functions.py
├── preprocess_datasets.py
├── train_models.py
├── download_datasets.py
├── requirements.txt
├── datasets/
└── models/
```

## Run locally

Use a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The datasets are already included. If they are missing, run:

```bash
python download_datasets.py
```

### Important: regenerate the saved models

The original project contained model files created with a different scikit-learn version. The corrected project pins scikit-learn to `1.6.1`, so regenerate the model files in your environment:

```bash
python train_models.py
```

This also fixes the Parkinson's model by putting feature scaling and SVM into one Pipeline.

Finally:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Notes
- Model predictions are for educational/project demonstration purposes only.
- This application is not a medical diagnostic tool.
- The trained model files should be regenerated whenever the training code or scikit-learn version changes.
