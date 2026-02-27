"""
Brain-Tumor-MRI-DL-Improved
Professional VS Code Version (Production-Style)

CNN Model For Brain MRI Classification:
- Glioma
- Meningioma
- Pituitary
- No Tumor

------------------------------------------------------------

Execution Notes:
• Designed For VS Code / Local Python Environment
• Training On CPU May Take Longer Than GPU (Colab)
• 90%+ Accuracy Is Typically Achieved With:
    - GPU Training
    - Or Using The Pre-Trained .keras Model

You Can Choose:
    TRAIN_MODEL = True  → Train From Scratch
    TRAIN_MODEL = False → Load Pretrained Model

------------------------------------------------------------
"""

# ==============================
# Configuration
# ==============================

TRAIN_MODEL = True   # Change To False To Load Pretrained Model
MODEL_NAME = "Brain-Tumor-MRI-DL-Improved.keras"

train_dir = "Brain Tumor MRI/Training"
test_dir = "Brain Tumor MRI/Testing"

img_height = 150
img_width = 150
batch_size = 32
epochs = 10

# ==============================
# Imports
# ==============================

import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ==============================
# Data Preparation
# ==============================

def create_data_generators():
    train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )

    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator

# ==============================
# Model Architecture
# ==============================

def build_model():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(img_height, img_width, 3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(4, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# ==============================
# Training Function
# ==============================

def train_model(model, train_gen, val_gen):
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[early_stop]
    )

    return history

# ==============================
# Evaluation
# ==============================

def evaluate_model(model, test_gen):
    loss, accuracy = model.evaluate(test_gen)
    print("\nTest Accuracy:", accuracy)
    return accuracy

# ==============================
# Plotting
# ==============================

def plot_history(history):
    plt.figure()
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(['Train', 'Validation'])
    plt.show()

    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(['Train', 'Validation'])
    plt.show()

# ==============================
# Main Execution Block
# ==============================

if __name__ == "__main__":

    train_gen, val_gen, test_gen = create_data_generators()

    if TRAIN_MODEL:
        print("\n Training Model From Scratch...\n")
        model = build_model()
        history = train_model(model, train_gen, val_gen)
        evaluate_model(model, test_gen)
        plot_history(history)

        model.save(MODEL_NAME)
        print(f"\nModel Saved As {MODEL_NAME}")

    else:
        print("\n Loading Pretrained Model...\n")
        model = load_model(MODEL_NAME)
        evaluate_model(model, test_gen)
