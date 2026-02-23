# Heart Failure Prediction Using Deep Learning

## Project Description

#This project focuses on building a Deep Learning model to predict patient survival based on clinical medical records.
#The goal is to analyze healthcare data and assist in early risk assessment using TensorFlow and Neural Networks.

## Dataset Used

#**Heart Failure Clinical Records Dataset**

#This dataset contains clinical features collected from heart failure patients, including:

#* Age
#* Blood Pressure
#* Serum Creatinine
#* Ejection Fraction
#* Diabetes Status
#* And Other Medical Indicators

#The target variable **DEATH_EVENT** indicates whether the patient survived or not.

## Objective

#To develop a predictive model that can:

#* Identify high-risk patients early
#* Support clinical decision-making
#* Demonstrate the application of AI in Healthcare Systems

## Workflow Overview

#1. Data Loading And Exploration (EDA)
#2. Data Preprocessing And Normalization
#3. Training A Neural Network Model
#4. Model Evaluation And Performance Analysis
#5. Preparing The Project For Research And GitHub Portfolio

## Important Note

#This File Is Provided For Code Review And Reference Only.
#It May Not Execute Correctly Inside VS Code Due To Environment And Notebook Differences.
#For Proper Execution Please Use The Versions Named:
#Heart-Failure-Prediction-DL-Colab
#And
#Heart-Failure-Prediction-DL-Local
#Those Versions Are Fully Configured For Running The Project.

"""

import os
import argparse
import logging
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping


# -----------------------------
# Logging Configuration
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# -----------------------------
# Paths
# -----------------------------
ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "heart_failure_model.h5")
SCALER_PATH = os.path.join(ARTIFACT_DIR, "scaler.save")


def ensure_dirs():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)


def load_data(csv_path: str) -> pd.DataFrame:
    logging.info("Loading dataset...")
    df = pd.read_csv(csv_path)
    logging.info(f"Dataset Shape: {df.shape}")
    return df


def preprocess(df: pd.DataFrame):
    logging.info("Preprocessing data...")

    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler


def split_data(X, y):
    logging.info("Splitting dataset...")
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_model(input_dim: int) -> Sequential:
    logging.info("Building model...")

    model = Sequential([
        Dense(32, activation='relu', input_shape=(input_dim,)),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_model(model, X_train, y_train):
    logging.info("Training model...")

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=100,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    return history


def evaluate(model, X_test, y_test):
    logging.info("Evaluating model...")

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    logging.info(f"Test Accuracy: {accuracy:.4f}")

    y_pred = (model.predict(X_test) > 0.5).astype("int32")

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    return y_pred


def save_artifacts(model, scaler):
    logging.info("Saving model and scaler...")
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)


def plot_history(history):
    logging.info("Saving training plots...")

    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Loss')
    plt.legend(['Train', 'Validation'])
    plt.savefig(os.path.join(ARTIFACT_DIR, "loss.png"))
    plt.close()

    plt.figure()
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Accuracy')
    plt.legend(['Train', 'Validation'])
    plt.savefig(os.path.join(ARTIFACT_DIR, "accuracy.png"))
    plt.close()


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(ARTIFACT_DIR, "confusion_matrix.png"))
    plt.close()


def main(args):
    ensure_dirs()

    df = load_data(args.data)
    X, y, scaler = preprocess(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_model(X_train.shape[1])
    history = train_model(model, X_train, y_train)

    y_pred = evaluate(model, X_test, y_test)

    save_artifacts(model, scaler)
    plot_history(history)
    plot_confusion_matrix(y_test, y_pred)

    logging.info("Training Pipeline Completed Successfully ✔")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default="heart_failure_clinical_records_dataset.csv",
        help="Path to dataset CSV"
    )

    args = parser.parse_args()
    main(args)
    