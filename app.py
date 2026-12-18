"""Image Classification System using a CNN (Fashion-MNIST) - TensorFlow + Streamlit."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DATA_FILE = Path(__file__).parent / "dataset.csv"


def load_data():
    """Read the CSV, scale pixels to 0-1 and split 80% train / 20% test."""
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns="label").to_numpy("float32").reshape(-1, 28, 28, 1) / 255.0
    y = df["label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, y_train, X_test, y_test


def build_model():
    """Two convolution blocks followed by a dense classifier."""
    model = tf.keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


@st.cache_resource(show_spinner="Training the model (about a minute, first run only)...")
def train():
    tf.keras.utils.set_random_seed(42)
    X_train, y_train, X_test, y_test = load_data()
    model = build_model()
    history = model.fit(X_train, y_train, epochs=10, batch_size=64,
                        validation_split=0.1, verbose=2)
    accuracy = model.evaluate(X_test, y_test, verbose=0)[1]
    predicted = model.predict(X_test, verbose=0).argmax(axis=1)
    matrix = pd.DataFrame(confusion_matrix(y_test, predicted),
                          index=CLASSES, columns=CLASSES)
    report = pd.DataFrame(classification_report(
        y_test, predicted, target_names=CLASSES, output_dict=True)).T
    return model, pd.DataFrame(history.history), accuracy, matrix, report, X_test, y_test


def prepare(picture):
    """Convert any photo to the 28x28 white-on-black format of the dataset."""
    img = ImageOps.exif_transpose(picture).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("L")
    corners = [img.getpixel((x, y)) for x in (0, img.width - 1) for y in (0, img.height - 1)]
    if np.mean(corners) > 127:  # light background, so invert
        img = ImageOps.invert(img)
    img = ImageOps.pad(img, (28, 28), color=0)
    return np.array(img, "float32").reshape(1, 28, 28, 1) / 255.0


def show_prediction(model, x):
    probs = model.predict(x, verbose=0)[0]
    best = int(probs.argmax())
    left, right = st.columns([1, 3])
    left.image(x[0, :, :, 0], width=160, caption="What the model sees")
    right.subheader(f"{CLASSES[best]} ({probs[best]:.1%} confidence)")
    right.bar_chart(pd.DataFrame({"Probability": probs}, index=CLASSES))


STYLE = """
<style>
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 12% 18%, rgba(20,184,166,.22), transparent 38%),
        radial-gradient(circle at 88% 8%, rgba(245,185,66,.14), transparent 35%),
        linear-gradient(160deg, #07142B 0%, #0E2A4F 55%, #123B63 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 980px; padding-top: 2rem; }
.block-container, .block-container p, .block-container label,
.block-container span, .block-container li { color: #E6EEF8; }
.hero {
    background: linear-gradient(120deg, rgba(20,184,166,.28), rgba(14,42,79,.9));
    border: 1px solid rgba(255,255,255,.18); border-left: 6px solid #F5B942;
    border-radius: 16px; padding: 28px 32px; margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(0,0,0,.35);
}
.hero h1 { color: #FFFFFF; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0; }
.hero p { color: #BFD3EA; margin: 0; font-size: 1.05rem; }
.badge {
    display: inline-block; margin-top: 14px; margin-right: 8px; padding: 4px 12px;
    border-radius: 999px; background: rgba(245,185,66,.16);
    border: 1px solid #F5B942; color: #F5B942; font-size: .8rem;
}
button[data-baseweb="tab"] { font-weight: 600; color: #BFD3EA; }
button[data-baseweb="tab"][aria-selected="true"] { color: #F5B942; }
div[data-baseweb="tab-highlight"] { background-color: #F5B942; }
[data-testid="stMetric"], [data-testid="stFileUploader"] section {
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.16);
    border-radius: 14px; padding: 14px 18px;
}
[data-testid="stMetricValue"] { color: #2DD4BF; }
h2, h3 { color: #FFFFFF !important; }
[data-testid="stCaptionContainer"] { text-align: center; color: #8FA8C4; margin-top: 28px; }
</style>
"""

st.set_page_config(page_title="Image Classification System", page_icon="👕")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(
    """<div class="hero"><h1>Fashion Product Image Classification System</h1>
    <p>A convolutional neural network that recognises 10 types of clothing.</p>
    <span class="badge">Deep Learning</span><span class="badge">TensorFlow / Keras</span>
    <span class="badge">Streamlit</span></div>""",
    unsafe_allow_html=True,
)

model, history, accuracy, matrix, report, X_test, y_test = train()
upload_tab, sample_tab, results_tab = st.tabs(["Upload image", "Try a test image", "Model results"])

with upload_tab:
    st.write("Use one item, centred, on a plain background: " + ", ".join(CLASSES) + ".")
    file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if file:
        show_prediction(model, prepare(Image.open(file)))

with sample_tab:
    n = st.number_input("Test image number", 0, len(X_test) - 1, 0)
    st.write(f"Actual class: **{CLASSES[y_test[n]]}**")
    show_prediction(model, X_test[n:n + 1])

with results_tab:
    st.metric("Test accuracy", f"{accuracy:.1%}")
    st.write("Training and validation accuracy per epoch")
    st.line_chart(history[["accuracy", "val_accuracy"]])
    st.write("Precision, recall and F1-score for each class")
    st.dataframe(report.round(2))
    st.write("Confusion matrix (rows: actual, columns: predicted)")
    st.dataframe(matrix)


st.caption("SHETH ARYAN | Enroll. No. 2502030430076")
