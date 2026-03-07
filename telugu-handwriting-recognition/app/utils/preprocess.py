import cv2
import numpy as np

def preprocess_image(image):
    """
    Preprocess an input image so it matches the format used during
    model training.

    Steps performed:
    1. Convert image to numpy array
    2. Convert RGB image to grayscale
    3. Apply Otsu thresholding with inversion (white character on black background)
    4. Resize image to 64x64 (model input size)
    5. Normalize pixel values to range [0,1]
    6. Reshape to match CNN input shape (batch_size, height, width, channels)
    """

    # Convert PIL image to numpy array
    img = np.array(image)

    # Convert RGB image to grayscale
    # Model was trained on grayscale images
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Apply binary threshold using Otsu's method
    # THRESH_BINARY_INV ensures:
    #   background = black
    #   character  = white
    # This matches the format used in the training dataset
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Resize image to 64x64 pixels
    # This is the input size expected by the CNN model
    resized = cv2.resize(binary, (64, 64), interpolation=cv2.INTER_AREA)

    # Normalize pixel values from [0,255] → [0,1]
    # Helps the neural network train and infer more effectively
    resized = resized / 255.0

    # Reshape image to match CNN input shape:
    # (batch_size, height, width, channels)
    # batch_size = 1 since we predict one image at a time
    # channels = 1 because it's grayscale
    resized = resized.reshape(1, 64, 64, 1)

    return resized