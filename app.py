
from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)


# --------------------------------------------------
# App Title and Introduction
# --------------------------------------------------

st.title("🎫 HelpDesk AI")

st.write(
    """
    Welcome to HelpDesk AI! This beginner-friendly AI app
    uses machine learning to classify customer support
    requests into three categories:

    - Technology
    - Billing
    - Account Access

    Enter a request below to see which category the AI predicts.
    """
)


# --------------------------------------------------
# Load and Validate Dataset
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


def load_and_validate_data():

    if not DATA_PATH.exists():
        return None, "The tickets.csv file could not be found. Please place it in the same folder as app.py."

    try:
        df = pd.read_csv(DATA_PATH)

    except Exception:
        return None, "The tickets.csv file could not be read. Please check that it is a valid CSV file."

    required_columns = {"request", "category"}

    if not required_columns.issubset(df.columns):
        return None, "The dataset must contain both 'request' and 'category' columns."

    df = df[["request", "category"]].copy()

    if df.isnull().any().any():
        return None, "The dataset contains missing values. Please check your tickets.csv file."

    df["request"] = df["request"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    if (df == "").any().any():
        return None, "The dataset contains blank values. Please check your tickets.csv file."

    if len(df) != 90:
        return None, "The dataset must contain exactly 90 requests."

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != EXPECTED_COUNTS:
        return None, (
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df, None


# --------------------------------------------------
# Train and Evaluate the AI Model
# --------------------------------------------------

@st.cache_data
def train_and_evaluate(csv_contents):

    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

    df["request"] = df["request"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    X = df["request"]
    y = df["category"]

    # Split into 80% training and 20% testing data.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create a machine learning pipeline.
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42))
    ])

    # Train using training data only.
    model.fit(X_train, y_train)

    # Evaluate using unseen test data.
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# --------------------------------------------------
# Validate Dataset and Prepare Model
# --------------------------------------------------

df, error_message = load_and_validate_data()

if error_message:

    st.error(error_message)
    st.stop()

try:

    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    model, accuracy, test_examples = train_and_evaluate(
        csv_contents
    )

except Exception:
    st.error(
        "The AI model could not be trained. "
        "Please check your dataset and try again."
    )
    st.stop()


# --------------------------------------------------
# Dataset Overview
# --------------------------------------------------

st.divider()

st.header("📊 Dataset Overview")

st.write(
    "The AI model was trained using your existing fictional support ticket dataset."
)

counts = df["category"].value_counts()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Technology",
        counts.get("Technology", 0)
    )

with col2:
    st.metric(
        "Billing",
        counts.get("Billing", 0)
    )

with col3:
    st.metric(
        "Account Access",
        counts.get("Account Access", 0)
    )


# --------------------------------------------------
# Model Performance
# --------------------------------------------------

st.subheader("🤖 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Test Accuracy",
        f"{accuracy:.1%}"
    )

with col2:
    st.metric(
        "Test Examples",
        test_examples
    )

st.info(
    """
    Accuracy measures how often the model correctly classified
    the fictional requests in its test dataset.

    It measures performance on fictional test data, not confidence
    in an individual prediction.
    """
)


# --------------------------------------------------
# Request Classification Interface
# --------------------------------------------------

st.divider()

st.header("🔍 Classify a Support Request")

st.write(
    "Type a customer support request below and let the AI "
    "predict its category."
)

request_text = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: I cannot log into my account "
        "because my password is not working."
    )
)

if st.button(
    "Classify Request",
    type="primary",
    use_container_width=True
):

    if not request_text.strip():

        st.warning(
            "Please enter a support request before clicking Classify Request."
        )

    else:

        prediction = model.predict([request_text.strip()])[0]

        st.subheader("Prediction Result")

        if prediction == "Technology":
            st.success(f"💻 Predicted Category: {prediction}")

        elif prediction == "Billing":
            st.success(f"💳 Predicted Category: {prediction}")

        elif prediction == "Account Access":
            st.success(f"🔐 Predicted Category: {prediction}")


# --------------------------------------------------
# Example Requests
# --------------------------------------------------

st.divider()

st.header("💡 Example Requests")

st.write("Try entering one of these fictional support requests:")

examples = [
    "My laptop keeps freezing whenever I open the application.",
    "I was charged twice for my monthly subscription.",
    "I forgot my password and cannot access my account."
]

for example in examples:
    st.info(example)


# --------------------------------------------------
# How It Works
# --------------------------------------------------

st.divider()

st.header("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset**

    The app loads 90 fictional customer support requests
    from tickets.csv.

    **2. Training and Testing**

    The dataset is divided into 80% training data and
    20% testing data.

    **3. TF-IDF**

    TF-IDF converts written requests into numerical
    features that a machine learning model can understand.

    **4. Logistic Regression**

    Logistic Regression learns patterns from the training
    requests and predicts a category for new requests.

    **5. Evaluation**

    The model is evaluated using the separate test dataset.
    Test accuracy measures how well it classified those
    fictional test examples.
    """
)


# --------------------------------------------------
# Privacy and Prototype Disclaimer
# --------------------------------------------------

st.divider()

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)

st.caption(
    "Privacy: User requests are processed in memory only. "
    "This app does not save submitted requests or send them "
    "to external services."
)
