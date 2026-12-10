"""
predict.py
==========
Shared helper code used by BOTH train.py and app.py.

It contains:
  1. Project constants (image size, class names, model path)
  2. Image preprocessing (resize + normalize) - the SAME steps are used for
     training and for prediction, so the model always sees images prepared
     in exactly the same way.
  3. load_trained_model()  - loads the saved .keras model
  4. predict_image()       - returns "Dog" or "Cat" plus a confidence value

You can also run it from the command line to test one or more images:
    python predict.py path\\to\\image.jpg
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# ----------------------------------------------------------------------------
# 1. Constants
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "dog_cat_cnn_model.keras"

IMG_SIZE = 128                 # every image is resized to 128 x 128
CLASS_NAMES = ["Cat", "Dog"]   # label 0 = Cat, label 1 = Dog


# ----------------------------------------------------------------------------
# 2. Image preprocessing
# ----------------------------------------------------------------------------
def open_image(source):
    """Open an image from a file path or an uploaded file object.

    Raises a ValueError with a friendly message if the file is not a valid
    image (for example a renamed .txt file or a corrupted picture).
    """
    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise FileNotFoundError(f"File not found: {source}")
    try:
        image = Image.open(source)
        image.load()  # forces Pillow to really read the pixels now
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ValueError(
            "This file is not a valid image or it is corrupted. "
            "Please upload a JPG, JPEG or PNG picture."
        ) from exc
    return image


def resize_image(image):
    """Convert any PIL image into a (128, 128, 3) uint8 NumPy array (0-255)."""
    image = ImageOps.exif_transpose(image)   # fix phone photos that are rotated
    image = image.convert("RGB")             # PNG with transparency -> 3 channels
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def preprocess_image(image):
    """Prepare ONE image for the model.

    Steps: resize to 128x128 -> scale pixels from 0-255 to 0-1 -> add a batch
    dimension so the final shape is (1, 128, 128, 3).
    """
    array = resize_image(image).astype("float32") / 255.0
    return np.expand_dims(array, axis=0)


# ----------------------------------------------------------------------------
# 3. Loading the model
# ----------------------------------------------------------------------------
def load_trained_model(model_path=MODEL_PATH):
    """Load the trained CNN. Gives a clear error if train.py was not run yet."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}\n"
            "Please train the model first by running:  python train.py"
        )
    from tensorflow import keras  # imported here so simple imports stay fast
    return keras.models.load_model(model_path)


# ----------------------------------------------------------------------------
# 4. Prediction
# ----------------------------------------------------------------------------
def predict_image(model, image):
    """Predict whether a PIL image shows a Dog or a Cat.

    The model's sigmoid output is the probability of the class "Dog":
        probability >= 0.5  -> Dog
        probability <  0.5  -> Cat
    Confidence is the probability of whichever class was chosen.
    """
    x = preprocess_image(image)
    prob_dog = float(model.predict(x, verbose=0)[0][0])
    prob_cat = 1.0 - prob_dog

    class_index = 1 if prob_dog >= 0.5 else 0
    confidence = (prob_dog if class_index == 1 else prob_cat) * 100.0

    return {
        "label": CLASS_NAMES[class_index],
        "class_index": class_index,
        "confidence": confidence,          # percentage, 50-100
        "prob_dog": prob_dog * 100.0,      # percentage
        "prob_cat": prob_cat * 100.0,      # percentage
    }


# ----------------------------------------------------------------------------
# Command-line usage:  python predict.py image1.jpg image2.png
# ----------------------------------------------------------------------------
def main(argv):
    if len(argv) < 2:
        print("Usage: python predict.py <image_path> [more_image_paths ...]")
        return 1
    try:
        model = load_trained_model()
    except FileNotFoundError as exc:
        print(exc)
        return 1

    for path in argv[1:]:
        try:
            result = predict_image(model, open_image(path))
            print(f"{path}: {result['label']} ({result['confidence']:.2f}% confidence)")
        except (FileNotFoundError, ValueError) as exc:
            print(f"{path}: ERROR - {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
