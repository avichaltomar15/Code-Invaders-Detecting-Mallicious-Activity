from sklearn.svm import SVC
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import numpy as np
from utils import findfile, load_file

# Window size
TIME_STEPS = 50

# Load dataset
train_path = findfile('*.csv', 'data/train/')
test_path = findfile('*.csv', 'data/test/')

trainX, trainy = load_file(train_path, TIME_STEPS)
testX, testy = load_file(test_path, TIME_STEPS)

# Flatten (3D → 2D)
trainX = trainX.reshape(trainX.shape[0], -1)
testX = testX.reshape(testX.shape[0], -1)

print("Training Shape:", trainX.shape, trainy.shape)
print("Testing Shape:", testX.shape, testy.shape)

# ⚠️ VERY IMPORTANT for SVM → scaling
scaler = StandardScaler()
trainX = scaler.fit_transform(trainX)
testX = scaler.transform(testX)

# Train SVM
model = SVC(kernel='rbf', C=1.0, gamma='scale')

model.fit(trainX, trainy)

# Predict
y_pred = model.predict(testX)

# Metrics
accuracy = accuracy_score(testy, y_pred)
precision = precision_score(testy, y_pred)
recall = recall_score(testy, y_pred)
f1 = f1_score(testy, y_pred)

print("\nSVM Results:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)