# quick_retrain.py - Quick model retraining focusing on fearful detection
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers, callbacks

# --- Settings ---
DATA_DIR = "dataset/train"
MODEL_PATH = "models/model.h5"
MODEL_DIR = "models"
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.json")
IMG_SIZE = (224, 224)
BATCH_SIZE = 64
EPOCHS = 15  # Quick training

print("Loading existing model...")
model = tf.keras.models.load_model(MODEL_PATH)

# --- Data augmentation ---
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.85, 1.15],
    validation_split=0.2
)

# --- Load generators ---
train_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    classes=['sad', 'fearful']
)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    classes=['sad', 'fearful']
)

print(f"Training samples: {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
print(f"Class distribution - Sad: {np.sum(train_gen.classes == 0)}, Fearful: {np.sum(train_gen.classes == 1)}")

# --- Class weights for balance ---
class_counts = np.bincount(train_gen.classes)
total = np.sum(class_counts)
class_weights = {i: total / (len(class_counts) * c) for i, c in enumerate(class_counts)}
print(f"Class weights: {class_weights}")

# --- Compile with lower learning rate ---
model.compile(
    optimizer=optimizers.Adam(learning_rate=5e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- Callbacks ---
checkpoint = callbacks.ModelCheckpoint(
    MODEL_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# --- Train ---
print("\nStarting quick retraining...")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

print("\n✓ Model retraining complete!")
print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
