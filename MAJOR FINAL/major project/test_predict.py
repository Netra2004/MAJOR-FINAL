# test_predict.py - Test model predictions on sample images
import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/model.h5"
CLASS_INDICES_PATH = "models/class_indices.json"
IMG_SIZE = (224, 224)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

inv_map = {v: k for k, v in class_indices.items()}
SWAP_SAD_FEARFUL = False
# SWAP_MAP = {'sad': 'fearful', 'fearful': 'sad'}

def preprocess_image(img):
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

# Test with fearful images
fearful_dir = "dataset/train/fearful"
sad_dir = "dataset/train/sad"

print("\n=== Testing FEARFUL images ===")
fearful_files = os.listdir(fearful_dir)
correct_fearful = 0
total_fearful = len(fearful_files)
for i, fname in enumerate(fearful_files):
    img_path = os.path.join(fearful_dir, fname)
    img = Image.open(img_path)
    x = preprocess_image(img)
    preds = model.predict(x, verbose=0)[0]
    probs = {inv_map[i]: float(preds[i]) for i in range(len(preds))}
    if SWAP_SAD_FEARFUL:
        remapped = {}
        for k, v in probs.items():
            if k in SWAP_MAP:
                remapped[SWAP_MAP[k]] = v
            else:
                remapped[k] = v
        probs = remapped
    predicted_class = max(probs, key=probs.get)
    if predicted_class == 'fearful':
        correct_fearful += 1
    if (i+1) % 100 == 0 or i+1 == total_fearful:
        print(f"Processed {i+1}/{total_fearful} fearful images...")

print(f"Fearful accuracy: {correct_fearful}/{total_fearful} = {correct_fearful/total_fearful:.4f}")

print("\n=== Testing SAD images ===")
sad_files = os.listdir(sad_dir)
correct_sad = 0
total_sad = len(sad_files)
for i, fname in enumerate(sad_files):
    img_path = os.path.join(sad_dir, fname)
    img = Image.open(img_path)
    x = preprocess_image(img)
    preds = model.predict(x, verbose=0)[0]
    probs = {inv_map[i]: float(preds[i]) for i in range(len(preds))}
    predicted_class = max(probs, key=probs.get)
    if predicted_class == 'sad':
        correct_sad += 1
    if (i+1) % 100 == 0 or i+1 == total_sad:
        print(f"Processed {i+1}/{total_sad} sad images...")

print(f"Sad accuracy: {correct_sad}/{total_sad} = {correct_sad/total_sad:.4f}")

overall_correct = correct_fearful + correct_sad
overall_total = total_fearful + total_sad
print(f"\nOverall accuracy: {overall_correct}/{overall_total} = {overall_correct/overall_total:.4f}")
