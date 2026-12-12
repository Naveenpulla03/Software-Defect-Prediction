import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Software Defect Prediction",
    page_icon="🤖",
    layout="wide"
)

st.title("AI-Based Software Defect Prediction")
st.write("AI-Based Software Quality Prediction System")

# ---------------- SIDEBAR ----------------

st.sidebar.title("AI Defect Detection")
st.sidebar.write("Software Quality Prediction System")

selected_dataset = st.sidebar.selectbox(
    "Select Dataset",
    ["CM1", "JM1"]
)

# Dataset and model paths
if selected_dataset == "CM1":
    dataset_file = "processed_cm1.csv"
    model_file = "defect_prediction_model.pkl"

else:
    dataset_file = "jm1.csv.csv"
    model_file = "jm1_defect_prediction_model.pkl"

# ---------------- LOAD DATA AND MODEL ----------------

try:
    df = pd.read_csv(dataset_file)
    model = joblib.load(model_file)

    df["defects"] = df["defects"].astype(int)

except Exception as error:
    st.error(f"Error loading dataset or model: {error}")
    st.stop()

st.sidebar.success(f"{selected_dataset} Dataset Loaded")

# ---------------- INPUT FIELDS ----------------

st.header("Software Metrics Input")

col1, col2, col3 = st.columns(3)

with col1:
    loc = st.number_input("Lines of Code (loc)", min_value=0.0, value=100.0)
    vg = st.number_input("Cyclomatic Complexity (v(g))", min_value=0.0, value=5.0)
    evg = st.number_input("Essential Complexity (ev(g))", min_value=0.0, value=2.0)
    ivg = st.number_input("Design Complexity (iv(g))", min_value=0.0, value=2.0)
    n = st.number_input("Program Length (n)", min_value=0.0, value=50.0)
    v = st.number_input("Volume (v)", min_value=0.0, value=100.0)
    l = st.number_input("Program Level (l)", min_value=0.0, value=0.5)

with col2:
    d = st.number_input("Difficulty (d)", min_value=0.0, value=2.0)
    i = st.number_input("Intelligence (i)", min_value=0.0, value=20.0)
    e = st.number_input("Effort (e)", min_value=0.0, value=100.0)
    b = st.number_input("Bugs (b)", min_value=0.0, value=0.1)
    t = st.number_input("Time (t)", min_value=0.0, value=1.0)
    locode = st.number_input("Lines of Code (lOCode)", min_value=0.0, value=80.0)
    locomment = st.number_input("Lines of Comments (lOComment)", min_value=0.0, value=10.0)

with col3:
    loblank = st.number_input("Blank Lines (lOBlank)", min_value=0.0, value=5.0)
    locac = st.number_input("Code and Comment Lines", min_value=0.0, value=2.0)
    uniq_op = st.number_input("Unique Operators (uniq_Op)", min_value=0.0, value=10.0)
    uniq_opnd = st.number_input("Unique Operands (uniq_Opnd)", min_value=0.0, value=15.0)
    total_op = st.number_input("Total Operators (total_Op)", min_value=0.0, value=25.0)
    total_opnd = st.number_input("Total Operands (total_Opnd)", min_value=0.0, value=25.0)
    branch = st.number_input("Branch Count (branchCount)", min_value=0.0, value=5.0)

# ---------------- PREDICTION ----------------

if st.button("Predict Defect", type="primary"):

    input_values = {
        "loc": loc,
        "v(g)": vg,
        "ev(g)": evg,
        "iv(g)": ivg,
        "n": n,
        "v": v,
        "l": l,
        "d": d,
        "i": i,
        "e": e,
        "b": b,
        "t": t,
        "lOCode": locode,
        "lOComment": locomment,
        "lOBlank": loblank,
        "locCodeAndComment": locac,
        "uniq_Op": uniq_op,
        "uniq_Opnd": uniq_opnd,
        "total_Op": total_op,
        "total_Opnd": total_opnd,
        "branchCount": branch
    }

    input_data = pd.DataFrame([input_values])

    # Match model feature order
    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in expected_features
        if feature not in input_data.columns
    ]

    if missing_features:
        st.error(f"Missing input features: {missing_features}")
        st.stop()

    input_data = input_data[expected_features]

    # Prediction
    defect_probability = float(
        model.predict_proba(input_data)[0][1]
    )

    threshold = 0.3
    prediction = int(defect_probability >= threshold)

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Model-estimated Defect Score",
        f"{defect_probability:.2%}"
    )

    st.caption("Prediction threshold: 30%")

    if prediction == 1:
        st.error("Prediction: Defective Software")
    else:
        st.success("Prediction: Non-Defective Software")

    # Save prediction history
    result = (
        "Defective" if prediction == 1
        else "Non-Defective"
    )

    new_record = pd.DataFrame([{
        "Dataset": selected_dataset,
        "Defect Score": f"{defect_probability:.2%}",
        "Prediction": result
    }])

    history_file = "prediction_history.csv"

    if os.path.exists(history_file):
        old_history = pd.read_csv(history_file)

        if "Dataset" not in old_history.columns:
            old_history.insert(0, "Dataset", "Previous")

        old_history = old_history.reindex(
            columns=["Dataset", "Defect Score", "Prediction"]
        )

        updated_history = pd.concat(
            [old_history, new_record],
            ignore_index=True
        )

    else:
        updated_history = new_record

    updated_history.to_csv(history_file, index=False)

    st.success("Prediction saved to history!")

# ---------------- DASHBOARD ----------------

st.divider()
st.header("Project Dashboard")

st.subheader(f"{selected_dataset} Model Performance Evaluation")

# Separate features and target
X = df.drop("defects", axis=1)
y = df["defects"]

# Train-test split for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Check feature compatibility
expected_features = list(model.feature_names_in_)

if list(X.columns) != expected_features:
    st.error(
        "Dataset columns do not match the selected model. "
        "Please check the dataset and training files."
    )
    st.stop()

# Predictions
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.3).astype(int)

# Evaluation metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("Precision", f"{precision:.2%}")
col3.metric("Recall", f"{recall:.2%}")
col4.metric("F1-Score", f"{f1:.2%}")

# ---------------- CONFUSION MATRIX ----------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Non-Defective", "Actual Defective"],
    columns=["Predicted Non-Defective", "Predicted Defective"]
)

st.dataframe(cm_df, use_container_width="stretch")

# Heatmap
st.subheader("Confusion Matrix Heatmap")

fig, ax = plt.subplots()

ax.imshow(cm, cmap="Blues")

ax.set_title(f"{selected_dataset} Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Non-Defective", "Defective"])
ax.set_yticklabels(["Non-Defective", "Defective"])

for row in range(2):
    for col in range(2):
        ax.text(
            col,
            row,
            cm[row, col],
            ha="center",
            va="center",
            color="black"
        )

st.pyplot(fig)
plt.close(fig)

# ---------------- DEFECT DISTRIBUTION ----------------

st.subheader("Defect Distribution")

defect_counts = df["defects"].value_counts().reindex(
    [0, 1],
    fill_value=0
)

defect_counts.index = [
    "Non-Defective",
    "Defective"
]

st.bar_chart(defect_counts)

# ---------------- DATASET SUMMARY ----------------

st.subheader("Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Total Modules", len(df))

col2.metric(
    "Defective Modules",
    int(df["defects"].sum())
)

col3.metric(
    "Non-Defective Modules",
    int((df["defects"] == 0).sum())
)

# ---------------- PREDICTION HISTORY ----------------

st.divider()
st.header("Prediction History")

history_file = "prediction_history.csv"

if os.path.exists(history_file):

    history_data = pd.read_csv(history_file)

    st.dataframe(
        history_data,
    
    )

else:
    st.info("No prediction history available yet.")

st.caption(
    "AI-Based Software Defect Prediction | CM1 and JM1"
)
