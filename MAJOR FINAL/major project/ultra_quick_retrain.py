# ultra_quick_retrain.py - Ultra fast fine-tuning (2-3 minutes)
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers, callbacks

DATA_DIR = "dataset/train"
MODEL_PATH = "models/model.h5"
IMG_SIZE = (224, 224)
BATCH_SIZE = 128
EPOCHS = 5  # Very quick

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Freeze all layers except last 2
for layer in model.layers[:-2]:
    layer.trainable = False

print("Preparing data...")
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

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

# Class weights
class_counts = np.bincount(train_gen.classes)
total = np.sum(class_counts)
class_weights = {i: total / (len(class_counts) * c) for i, c in enumerate(class_counts)}

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training...")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=[
        callbacks.ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=0),
        callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=0)
    ],
    verbose=1
)

print("\n✓ Model updated! Ready for testing.")
