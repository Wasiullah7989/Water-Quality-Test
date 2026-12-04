# Water Quality Classifier

A Streamlit app that uses an optimized Random Forest model to classify a water sample as safe or unsafe.

## Dataset

The project uses the [Water Quality dataset on Kaggle](https://www.kaggle.com/datasets/mssmartypants/water-quality). The local `waterQuality1.csv` file contains 7,999 rows, 20 measurement columns, and the binary `is_safe` target.

The dataset page describes this as a water-quality classification dataset; it does not establish that it is the largest water-quality dataset available.

## How the app works

- Enter the ten raw measurements ranked highest by the trained Random Forest's feature importance.
- The feature engineering pipeline fills other required measurements with training-set medians.
- The app displays the predicted class and the model's estimated probability that the sample is safe.

The probability is a model estimate, not a laboratory measurement or a guarantee of safety. Do not rely on this classifier to decide whether water is safe to drink; use certified testing and follow local public-health guidance.

## Project files

- `app.py` - Streamlit user interface.
- `water_quality_random_forest.joblib` - trained model and fitted preprocessing pipeline.
- `water_quality_model.py` - feature engineering class needed to load and use the saved model.
- `WaterQualityAnalysis.ipynb` - original analysis notebook containing the completed:
  - Data preprocessing scripts.
  - Exploratory Data Analysis (EDA) scripts.
  - Feature extraction and selection implementation.
  - Feature engineering implementation.
  - Machine Learning model implementation.
  - Hyperparameter tuning scripts.
- `FinalModelTraining.ipynb` - focused optimized Random Forest training and evaluation workflow.
- `waterQuality1.csv` - training dataset used by the notebook. The deployed app does not need this CSV.
- `requirements.txt` - pinned Python dependencies.

Keep `app.py`, `water_quality_model.py`, and `water_quality_random_forest.joblib` together in the app directory. The saved model depends on the feature engineering class in `water_quality_model.py`.

## Run locally on Windows

Use Python 3.15.2 and the pinned dependencies to match the environment used to create the model artifact.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

To execute the focused Random Forest notebook from the project directory:

```powershell
python -m nbconvert --to notebook --execute --inplace .\FinalModelTraining.ipynb
```

The notebook expects `waterQuality1.csv` to be in the project directory.

## Deploy to Streamlit Community Cloud

1. Push `app.py`, `water_quality_model.py`, `water_quality_random_forest.joblib`, and `requirements.txt` to a GitHub repository.
2. Create a new app in [Streamlit Community Cloud](https://share.streamlit.io/), and select the repository, branch, and `app.py` as the entry point.
3. Use Python 3.15.2 if available on the deployment service. Keep the pinned scikit-learn version because the serialized model was created with it.
4. Deploy the app and check the build logs if dependency installation fails.

If the service does not offer Python 3.15.2, retrain and export the model using a supported Python and scikit-learn version, then update `requirements.txt`; serialized scikit-learn models are not guaranteed to work across versions.

The app does not need `waterQuality1.csv` at runtime. Include it only if you also want the training notebook available in the repository. Check the dataset's Kaggle license and terms before redistributing the CSV.

## Model evaluation

In the recorded notebook run, the selected Random Forest achieved 0.8506 cross-validation balanced accuracy and 0.9193 held-out test accuracy. Results may vary if the data or training procedure changes.
