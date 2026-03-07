import streamlit as st
import numpy as np
import pickle
from PIL import Image
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

# Load model
model = load_model("../model/best_model.keras")

# Load label encoder
with open("../model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

st.title("📝 Telugu Handwritten Character Recognition")

st.write("Upload a Telugu handwritten character image")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", width=200)

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)

    predicted_class = np.argmax(prediction)

    character = le.inverse_transform([predicted_class])[0]

    confidence = np.max(prediction) * 100

    st.success(f"Predicted Character: {character}")

    st.write(f"Confidence: {confidence:.2f}%")

    st.image(processed_image.reshape(64,64), caption="Processed Input")