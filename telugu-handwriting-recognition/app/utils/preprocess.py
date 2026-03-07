import cv2
import numpy as np

def preprocess_image(image):

    img = np.array(image)

    # convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # same threshold used during dataset cleaning
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # resize to training size
    resized = cv2.resize(binary, (64, 64), interpolation=cv2.INTER_AREA)

    # normalize
    resized = resized / 255.0

    # add channel + batch dimension
    resized = resized.reshape(1, 64, 64, 1)

    return resized