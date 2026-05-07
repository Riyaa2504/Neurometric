import cv2
import numpy as np

IMG_SIZE = 48

def preprocess_image(image_path):
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Check if image loaded properly
    if img is None:
        print(f"Error: Unable to load image at {image_path}")
        return None

    try:
        # Resize image
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    except Exception as e:
        print(f"Error resizing image: {e}")
        return None

    # Normalize pixel values
    img = img.astype("float32") / 255.0

    # Reshape for model input (H, W, C)
    img = img.reshape(IMG_SIZE, IMG_SIZE, 1)

    return img