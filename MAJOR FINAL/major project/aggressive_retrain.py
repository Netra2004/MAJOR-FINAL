# aggressive_retrain.py - Aggressive retraining to fix fearful prediction bias
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers, callbacks

DATA_DIR = "dataset/train"
MODEL_PATH = "models/model.h5"
IMG_SIZE = (224, 224)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Unfreeze more layers for aggressive training
for layer in model.layers[:-5]:
    layer.trainable = False

print("Preparing data with strong augmentation...")
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    channel_shift_range=20,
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

print(f"Training: {train_gen.samples} | Validation: {val_gen.samples}")

# Strong class weights to balance
class_counts = np.bincount(train_gen.classes)
print(f"Class counts: Sad={class_counts[0]}, Fearful={class_counts[1]}")

# Give more weight to fearful to overcome bias
class_weights = {
    0: 0.7,  # sad - reduce weight
    1: 1.3   # fearful - increase weight to help model learn better
}

model.compile(
    optimizer=optimizers.Adam(learning_rate=2e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Aggressive training (10 epochs)...")
history = model.fit(
    train_gen,
    epochs=10,
    validation_data=val_gen,
    class_weight=class_weights,
    callbacks=[
        callbacks.ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=0),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7, verbose=1)
    ],
    verbose=1
)

print("\n✓ Aggressive retraining complete!")
print(f"Train accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Val accuracy: {history.history['val_accuracy'][-1]:.4f}")
