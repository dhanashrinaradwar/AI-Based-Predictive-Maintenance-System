
import os
import json
import datetime
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---------------------------------
# 1. Page configuration
# ---------------------------------

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# ---------------------------------
# 2. Title
# ---------------------------------

st.title("⚙️ AI-Based Predictive Maintenance System")

st.write(
    "An intelligent system that analyzes industrial "
    "machine data and identifies failure-related patterns."
)

st.info(
    "Educational project using the AI4I 2020 dataset. "
    "Predictions are estimates, not guaranteed machine "
    "failure forecasts or safety assessments."
)

# ---------------------------------
# 3. Check required files
# ---------------------------------

required_files = [
    "models/maintenance_model.pkl",
    "models/metrics.json",
    "models/confusion_matrix.png",
    "models/feature_importance.csv",
    "data/ai4i2020.csv"
]

missing_files = [
    file for file in required_files
    if not os.path.exists(file)
]

if missing_files:
    st.error("Some project files are missing:")
    for file in missing_files:
        st.write(f"- {file}")

    st.warning(
        "Run: python train_model.py "
        "after placing the dataset in the data folder."
    )
    st.stop()

# ---------------------------------
# 4. Load model and data
# ---------------------------------

@st.cache_resource
def load_model():
    return joblib.load(
        "models/maintenance_model.pkl"
    )

@st.cache_data
def load_data():
    return pd.read_csv("data/ai4i2020.csv")

@st.cache_data
def load_metrics():
    with open("models/metrics.json", "r") as file:
        return json.load(file)

model = load_model()
df = load_data()
metrics = load_metrics()

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# ---------------------------------
# 5. Prediction history
# ---------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------
# 6. Sidebar inputs
# ---------------------------------

st.sidebar.header("Machine Parameters")

st.sidebar.write(
    "Enter machine operating readings:"
)

air_temp = st.sidebar.slider(
    "Air Temperature (K)",
    295.0,
    305.0,
    300.0,
    0.1
)

process_temp = st.sidebar.slider(
    "Process Temperature (K)",
    305.0,
    315.0,
    310.0,
    0.1
)

speed = st.sidebar.slider(
    "Rotational Speed (rpm)",
    1168,
    2886,
    1500
)

torque = st.sidebar.slider(
    "Torque (Nm)",
    3.8,
    76.6,
    40.0,
    0.1
)

tool_wear = st.sidebar.slider(
    "Tool Wear (minutes)",
    0,
    253,
    100
)

# ---------------------------------
# 7. Prepare user input
# ---------------------------------

input_data = pd.DataFrame([{
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

# ---------------------------------
# 8. Machine Overview
# ---------------------------------

st.header("1. Machine Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Air Temperature",
    f"{air_temp} K"
)

col2.metric(
    "Process Temperature",
    f"{process_temp} K"
)

col3.metric(
    "Rotational Speed",
    f"{speed} rpm"
)

col4.metric(
    "Torque",
    f"{torque} Nm"
)

st.metric(
    "Tool Wear",
    f"{tool_wear} minutes"
)

st.divider()

# ---------------------------------
# 9. AI Prediction
# ---------------------------------

st.header("2. AI Machine Prediction")

if st.button(
    "Analyze Machine",
    type="primary",
    use_container_width=True
):

    prediction = int(model.predict(input_data)[0])

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    st.session_state.last_result = {
        "prediction": prediction,
        "probability": probability,
        "input": input_data.copy()
    }

    record = {
        "Time": datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Air Temperature": air_temp,
        "Process Temperature": process_temp,
        "Speed": speed,
        "Torque": torque,
        "Tool Wear": tool_wear,
        "Prediction": prediction,
        "Probability (%)": round(
            probability * 100, 2
        )
    }

    st.session_state.history.append(record)

if "last_result" in st.session_state:

    result = st.session_state.last_result

    col1, col2 = st.columns(2)

    col1.metric(
        "Model-estimated Failure Probability",
        f"{result['probability'] * 100:.2f}%"
    )

    col2.metric(
        "Predicted Class",
        "Failure-related" if result["prediction"] == 1
        else "No failure label predicted"
    )

    if result["prediction"] == 1:

        st.error(
            "Failure-related pattern predicted. "
            "Maintenance inspection is recommended."
        )

    else:

        st.success(
            "No failure pattern detected by the model "
            "for these readings."
        )

else:

    st.info(
        "Enter machine readings in the sidebar "
        "and click Analyze Machine."
    )

st.caption(
    "The probability is a model estimate based on "
    "the training dataset, not a guaranteed real-world risk."
)

st.divider()


# ---------------------------------
# 10. Historical + Current Data Visualization
# ---------------------------------

st.header("3. Machine Data Visualization")

st.write(
    "The lines show historical dataset records. "
    "The red X marker shows the current sidebar reading."
)

# Temperature graph

st.subheader("Temperature Analysis")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    df.index[:500],
    df["Air temperature [K]"].iloc[:500],
    label="Historical Air Temperature"
)

ax.plot(
    df.index[:500],
    df["Process temperature [K]"].iloc[:500],
    label="Historical Process Temperature"
)

# Current slider readings
ax.scatter(
    [500], [air_temp],
    color="red",
    marker="X",
    s=120,
    label="Current Air Temperature"
)

ax.scatter(
    [500], [process_temp],
    color="green",
    marker="X",
    s=120,
    label="Current Process Temperature"
)

ax.set_xlabel("Record Number")
ax.set_ylabel("Temperature (K)")
ax.legend()
ax.grid(alpha=0.2)

st.pyplot(fig)
plt.close(fig)


# Rotational speed graph

st.subheader("Rotational Speed Analysis")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    df.index[:500],
    df["Rotational speed [rpm]"].iloc[:500],
    label="Historical Speed"
)

ax.scatter(
    [500], [speed],
    color="red",
    marker="X",
    s=120,
    label="Current Speed"
)

ax.set_xlabel("Record Number")
ax.set_ylabel("Speed (rpm)")
ax.legend()
ax.grid(alpha=0.2)

st.pyplot(fig)
plt.close(fig)


# Torque graph

st.subheader("Torque Analysis")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    df.index[:500],
    df["Torque [Nm]"].iloc[:500],
    label="Historical Torque"
)

ax.scatter(
    [500], [torque],
    color="red",
    marker="X",
    s=120,
    label="Current Torque"
)

ax.set_xlabel("Record Number")
ax.set_ylabel("Torque (Nm)")
ax.legend()
ax.grid(alpha=0.2)

st.pyplot(fig)
plt.close(fig)

st.divider()


# ---------------------------------
# 11. Feature Importance
# ---------------------------------

st.header("4. Feature Importance")

st.write(
    "This chart shows which input features "
    "were most useful to the trained Random Forest model."
)

importance_df = pd.read_csv(
    "models/feature_importance.csv"
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(
    importance_df["Feature"][::-1],
    importance_df["Importance"][::-1]
)

ax.set_xlabel("Importance Score")
ax.set_title("Random Forest Feature Importance")
ax.grid(axis="x", alpha=0.2)

st.pyplot(fig)
plt.close(fig)

st.dataframe(
    importance_df,
    use_container_width=True
)

st.caption(
    "Feature importance describes model behavior. "
    "It does not establish a causal relationship."
)

st.divider()

# ---------------------------------
# 12. Prediction History
# ---------------------------------

st.header("5. Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(index=False)

    st.download_button(
        label="Download Prediction History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        if "last_result" in st.session_state:
            del st.session_state.last_result
        st.rerun()

else:

    st.info(
        "No predictions available yet. "
        "Analyze a machine to create history."
    )

st.divider()

# ---------------------------------
# 13. Model Evaluation
# ---------------------------------

st.header("6. Model Performance Evaluation")

st.write(
    "The following metrics were calculated "
    "using the held-out test dataset."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{metrics['accuracy'] * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{metrics['precision'] * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{metrics['recall'] * 100:.2f}%"
)

col4.metric(
    "F1 Score",
    f"{metrics['f1_score'] * 100:.2f}%"
)

st.metric(
    "ROC-AUC",
    f"{metrics['roc_auc']:.4f}"
)

st.write(
    f"Number of test records: {metrics['test_samples']}"
)

st.subheader("Confusion Matrix")

st.image(
    "models/confusion_matrix.png",
    use_container_width=True
)

st.divider()

# ---------------------------------
# 14. Footer
# ---------------------------------

st.caption(
    "AI Predictive Maintenance System | "
    "Python | Random Forest | Streamlit"
)
