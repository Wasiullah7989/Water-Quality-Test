from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "water_quality_random_forest.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Water Quality Classifier")
st.title("Water Quality Classifier")
st.write("Enter the most important water measurements to classify a sample.")


if not MODEL_PATH.is_file():
    st.error(f"Model file not found: {MODEL_PATH.name}")
    st.stop()

model = load_model()
feature_engineer = model.named_steps["features"]
raw_features = set(feature_engineer.mi_features)
feature_names = feature_engineer.get_feature_names_out()
importances = model.named_steps["model"].feature_importances_
important_features = [
    name
    for name, _ in sorted(
        (
            (name, importance)
            for name, importance in zip(feature_names, importances)
            if name in raw_features
        ),
        key=lambda item: item[1],
        reverse=True,
    )
]

st.caption(
    "Enter values in the same units and scale as the training data. "
    "The remaining measurements are filled with training-set medians."
)

with st.form("water_quality_input"):
    st.subheader("Top 10 important measurements")
    input_values = {}
    columns = st.columns(2)
    for index, feature in enumerate(important_features):
        with columns[index % 2]:
            input_values[feature] = st.number_input(
                f"{index + 1}. {feature.replace('_', ' ').title()}",
                value=None,
                placeholder="Enter measurement",
                key=f"measurement_{feature}",
            )
    submitted = st.form_submit_button("Predict water quality")

if submitted:
    missing_values = [
        feature for feature, value in input_values.items() if value is None
    ]
    if missing_values:
        st.error("Enter a value for every measurement before predicting.")
    else:
        model_input = {}
        for stats in feature_engineer.engineering_stats_.values():
            for feature, median in stats["medians"].items():
                model_input[feature] = float(median)
        model_input.update(input_values)
        input_frame = pd.DataFrame([model_input])

        prediction = model.predict(input_frame)[0]
        classes = list(model.classes_)
        safe_probability_index = classes.index(1)
        safe_probability = model.predict_proba(input_frame)[
            0, safe_probability_index
        ]

        if prediction == 1:
            st.success("Prediction: Safe")
        else:
            st.error("Prediction: Unsafe")
        st.metric("Model probability of safe", f"{safe_probability:.1%}")
        st.caption(
            "This estimate uses the entered measurements and median values "
            "for the other features."
        )