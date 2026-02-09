# fast_retrain.py - Fast retraining (5-7 minutes)
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers, callbacks

DATA_DIR = "dataset/train"
MODEL_PATH = "models/model.h5"
IMG_SIZE = (224, 224)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Unfreeze last 10 layers only for speed
for layer in model.layers[:-10]:
    layer.trainable = False

print("Preparing data...")
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=64,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    classes=['sad', 'fearful']
)

val_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=64,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    classes=['sad', 'fearful']
)

# Balanced weights
class_counts = np.bincount(train_gen.classes)
total = np.sum(class_counts)
class_weights = {i: total / (len(class_counts) * c) for i, c in enumerate(class_counts)}

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Fast training (5 epochs)...")
model.fit(
    train_gen,
    epochs=5,
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=[
        callbacks.ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=0),
        callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=0)
    ],
    verbose=1
)

print("\n✓ Fast retraining complete!")
