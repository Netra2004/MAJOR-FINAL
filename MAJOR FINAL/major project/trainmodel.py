# train_model.py
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers, callbacks

# --- Settings ---
DATA_DIR = "dataset/train"   # directory containing class subfolders
MODEL_DIR = "models"
MODEL_FILENAME = "model.h5"
CLASS_INDICES_FILE = "class_indices.json"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50  # Increased epochs for better convergence

os.makedirs(MODEL_DIR, exist_ok=True)

# --- Data augmentation with stronger augmentation for better sad/fearful distinction ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    channel_shift_range=0.2,
    fill_mode="nearest",
    validation_split=0.2
)

# --- Generators ---
train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    classes=['sad', 'fearful']
)

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    classes=['sad', 'fearful']
)

# --- Save class indices ---
with open(os.path.join(MODEL_DIR, CLASS_INDICES_FILE), "w") as f:
    json.dump(train_generator.class_indices, f, indent=2)

print("Class indices:", train_generator.class_indices)

# --- Handle class imbalance ---
# Compute class weights: inversely proportional to class frequencies
class_counts = np.bincount(train_generator.classes)
total = np.sum(class_counts)
class_weights = {i: total / (len(class_counts) * c) for i, c in enumerate(class_counts)}
print("Class weights:", class_weights)
print(f"Train generator class distribution: {class_counts}")

# --- Build model with better architecture ---
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(train_generator.class_indices), activation='softmax')(x)

model = models.Model(inputs, outputs)

model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- Callbacks ---
checkpoint = callbacks.ModelCheckpoint(os.path.join(MODEL_DIR, MODEL_FILENAME),
                                       monitor='val_accuracy',
                                       save_best_only=True,
                                       verbose=1)
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7)

# --- Train ---
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# --- Fine-tuning ---
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(optimizer=optimizers.Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

fine_history = model.fit(
    train_generator,
    epochs=25,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

print("Training complete. Model saved to", os.path.join(MODEL_DIR, MODEL_FILENAME))