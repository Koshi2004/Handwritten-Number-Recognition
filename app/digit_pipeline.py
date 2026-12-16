from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras 

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "digit_model.keras"

def load_digit_model(path=MODEL_PATH):
    return keras.models.load_model(path)

def binarize(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(
        gray, 
        (5, 5), 
        0
    )

    _, binary = cv2.threshold(
        blur, 
        0, 
        255, 
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary

def find_boxes(binary, min_area=1000):
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for c in contours:
        if cv2.contourArea(c) >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h))

    boxes = sorted(boxes, key=lambda b: b[0])
    return boxes

def to_mnist(binary, box):
    x, y, w, h = box

    digit = binary[y:y+h, x:x+w]

    scale = 20 / max(h, w)

    new_w = max(1, round(scale * w))
    new_h = max(1, round(scale * h))

    resized = cv2.resize(
        digit, 
        (new_w, new_h), 
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((28, 28), dtype=np.uint8)
    
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2

    canvas[top:top + new_h, left:left + new_w] = resized

    return canvas 

def predict_digits(model, digit_images):
    batch = np.array(digit_images).astype("float32") / 255
    logits = model.predict(batch, verbose=0)
    probs = tf.nn.softmax(logits, axis=1).numpy()
    return probs

def recognize_number(path, model, min_area=1000):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    binary = binarize(img)
    boxes = find_boxes(binary, min_area)
    if len(boxes) == 0:
        return "", []

    digit_images = [to_mnist(binary, b) for b in boxes]
    probs = predict_digits(model, digit_images)

    pred = np.argmax(probs, axis=1)
    conf = probs.max(axis=1)

    number = "".join(str(d) for d in pred)
    return number, conf.tolist()