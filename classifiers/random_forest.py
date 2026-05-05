from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score

import numpy as np
from utils import findfile, load_file

# Window size
TIME_STEPS = 50

# Load dataset
train_path = findfile('*.csv', 'data/train/')
test_path = findfile('*.csv', 'data/test/')

trainX, trainy = load_file(train_path, TIME_STEPS)
testX, testy = load_file(test_path, TIME_STEPS)

# Flatten 3D → 2D (required for RF)
trainX = trainX.reshape(trainX.shape[0], -1)
testX = testX.reshape(testX.shape[0], -1)

print("Training Shape:", trainX.shape, trainy.shape)
print("Testing Shape:", testX.shape, testy.shape)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(trainX, trainy)

# Predict
y_pred = model.predict(testX)

# Metrics
accuracy = accuracy_score(testy, y_pred)
precision = precision_score(testy, y_pred)
recall = recall_score(testy, y_pred)
f1 = f1_score(testy, y_pred)

print("\nRandom Forest Results:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)