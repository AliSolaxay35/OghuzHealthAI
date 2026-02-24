## Running The Project In VS Code

#This Script Is Provided For Structured Execution Inside VS Code As A Standard Python Program.

#Unlike Notebook Environments, VS Code Requires A Properly Configured Python Interpreter
#And All Dependencies Must Be Installed In The Selected Environment.

##This Version Is Intended For:

#* Clean Script-Based Execution
#* Reproducible Runs Without Manual Cell Execution
#* Preparing The Project For Production-Style Workflows
#* Reviewing Code Structure Outside Notebook Interfaces

#Note That Visualization Windows May Depend On Local Matplotlib Backend Configuration.
#If Needed, Plots Can Be Saved As Image Files Instead Of Displayed Interactively.

#VS Code Execution Represents A More Traditional Software Engineering Workflow Compared To Notebook-Based Experimentation.

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ------------------------------
# 1. Load Dataset
# ------------------------------
DATA_PATH = "healthcare-dataset-stroke-data.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded:", df.shape)

# ------------------------------
# 2. Data Cleaning
# ------------------------------
df['bmi'].fillna(df['bmi'].mean(), inplace=True)
df.drop('id', axis=1, inplace=True)

df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0})
df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0})

df = pd.get_dummies(df, columns=['gender', 'work_type', 'smoking_status'], drop_first=True)

print("Data Preprocessing Completed")

# ------------------------------
# 3. Feature / Target Split
# ------------------------------
X = df.drop('stroke', axis=1)
y = df['stroke']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------------------
# 4. Build Model
# ------------------------------
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ------------------------------
# 5. Training Configuration
# ------------------------------
EPOCHS = 10        # Change Freely
BATCH_SIZE = 32

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ------------------------------
# 6. Evaluation
# ------------------------------
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

y_pred = (model.predict(X_test) > 0.5).astype("int32")
print(classification_report(y_test, y_pred))

# ------------------------------
# 7. Confusion Matrix (Saved As Image)
# ------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.savefig("confusion_matrix.png")
plt.close()

# ------------------------------
# 8. Save Model And Scaler
# ------------------------------
model.save("Stroke-Risk-Prediction-DL.h5")
joblib.dump(scaler, "Scaler.save")
print("Model And Scaler Saved Successfully")
