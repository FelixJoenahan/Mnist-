import os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

MODEL_PATH = "mnist_cnn_portfolio_model.keras"

st.set_page_config(page_title="MNIST Digit Classifier", page_icon="🔢")
st.title("MNIST Digit Classifier")
st.write("Upload a handwritten digit image and the model will predict the digit.")

@st.cache_resource
def get_or_train_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)

    (x_train, y_train), _ = mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    y_train = to_categorical(y_train, 10)

    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(10, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=3, batch_size=64, verbose=0)
    model.save(MODEL_PATH)
    return model

def preprocess_uploaded_image(uploaded_image):
    img = Image.open(uploaded_image).convert("L")
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img, img_array

model = get_or_train_model()

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    preview_img, processed = preprocess_uploaded_image(uploaded_file)

    st.subheader("Processed image")
    st.image(preview_img, width=180)

    prediction = model.predict(processed, verbose=0)[0]
    predicted_digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    st.subheader("Prediction")
    st.write(f"**Predicted digit:** {predicted_digit}")
    st.write(f"**Confidence:** {confidence:.2%}")

    st.subheader("Class probabilities")
    probs = {str(i): float(prediction[i]) for i in range(10)}
    st.bar_chart(probs)
