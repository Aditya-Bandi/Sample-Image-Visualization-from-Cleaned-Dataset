import streamlit as st
import numpy as np
import pickle
from PIL import Image
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

# Load trained CNN model
model = load_model("../model/best_model.keras")

# Load label encoder used during training
with open("../model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# App title
st.title("📝 Telugu Handwritten Character Recognition")

# Upload image
uploaded_file = st.file_uploader("Upload a Telugu handwritten character", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file)

    # Show uploaded image
    st.image(image, caption="Uploaded Image", width=200)

    # Preprocess image to match training format
    processed_image = preprocess_image(image)

    # Model prediction
    prediction = model.predict(processed_image)

    # Get predicted class index
    predicted_class = np.argmax(prediction)

    # Convert index to label
    character = le.inverse_transform([predicted_class])[0]

    # Confidence score
    confidence = np.max(prediction) * 100

    # Display results
    st.success(f"Predicted Character: {character}")
    st.write(f"Confidence: {confidence:.2f}%")

    # Show processed image used by model
    st.image(processed_image.reshape(64,64), caption="Preprocessed Image")