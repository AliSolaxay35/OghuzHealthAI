## Brain Tumor MRI Classification Using Deep Learning (VS Code Version)

# Brain-Tumor-MRI-DL.py

# This Project Implements A Convolutional Neural Network (CNN)
# To Classify Brain MRI Images Into Four Categories:
# - Glioma
# - Meningioma
# - Pituitary
# - No Tumor

# Dataset Folder Name Must Be:
# Brain Tumor MRI

# The Dataset Folder Must Be Located In The Same Directory
# As This Python File (Brain-Tumor-MRI-DL.py).

# Expected Folder Structure:

# Brain-Tumor-MRI-DL/
# │
# ├── Brain Tumor MRI/
# │   ├── Training/
# │   │   ├── glioma/
# │   │   ├── meningioma/
# │   │   ├── pituitary/
# │   │   └── notumor/
# │   │
# │   └── Testing/
# │       ├── glioma/
# │       ├── meningioma/
# │       ├── pituitary/
# │       └── notumor/
# │
# └── Brain-Tumor-MRI-DL.py

# Important Notes:
# - Dataset Is Not Included In This Repository.
# - Users Must Download The Dataset Manually From Kaggle
#   Or Using Kaggle API / KaggleHub.
# - Dataset Link:
#   https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

# Workflow Overview:
# 1. Define Dataset Paths
# 2. Normalize Pixel Values Using Image Rescaling
# 3. Split Training Data Into Training And Validation (20%)
# 4. Create Data Generators
# 5. Build A CNN Model With Convolution And MaxPooling Layers
# 6. Train The Model Using EarlyStopping
# 7. Evaluate Model Performance On Test Dataset
# 8. Save The Trained Model As "Brain-Tumor-MRI-DL.h5"

# All Images Are Resized To 150x150 Pixels.
# Multi-Class Categorical Classification Is Used (4 Classes).
# The Saved Model Can Be Used Later For Inference Or Deployment.

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# ==============================
# 1. Define Paths
# ==============================

train_dir = "Brain Tumor MRI/Training"
test_dir = "Brain Tumor MRI/Testing"

# ==============================
# 2. Image Preprocessing
# ==============================

img_size = 150
batch_size = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical'
)

# ==============================
# 3. Build CNN Model
# ==============================

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# 4. Training
# ==============================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

epochs = 15

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=[early_stop]
)

# ==============================
# 5. Evaluation
# ==============================

loss, accuracy = model.evaluate(test_generator)
print("Test Accuracy:", accuracy)

# ==============================
# 6. Save Model
# ==============================

#Here Are Two Ways To Save The Model:
#Choose One Yourself And The Other One, Put A Hashtag In Front Of The Code You Don't Want To Run And Run The Desired Code.
#model.save("Brain-Tumor-MRI-DL.keras")
model.save("Brain-Tumor-MRI-DL.h5")
print("Model Saved Successfully")
