import numpy as np
import pandas as pd
import mnist
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load digits.
mnist.datasets_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"

digits = mnist.train_images().reshape(-1, 784) / 255.0
digit_labels = mnist.train_labels()

# Keep digits 1–9.
keep = digit_labels != 0
digits = digits[keep]
digit_labels = digit_labels[keep].astype(str)

# Load letters.
data = pd.read_csv("digital_letters.csv", index_col=0)

letters = data.drop(columns=["label"]).to_numpy() / 255.0
letter_labels = data["label"].to_numpy(dtype=str)

# Combine digits and letters.
X = np.concatenate([digits, letters])
y = np.concatenate([digit_labels, letter_labels])

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train the neural network.
clf = MLPClassifier(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    solver="adam",
    random_state=42
)

clf.fit(x_train, y_train)
predictions = clf.predict(x_test)

# Calculate overall, digit and letter accuracy.
numbers = np.isin(y_test, list("123456789"))
letters = ~numbers

print(f"Overall accuracy: {accuracy_score(y_test, predictions):.2%}")
print(f"Number accuracy: {accuracy_score(y_test[numbers], predictions[numbers]):.2%}")
print(f"Letter accuracy: {accuracy_score(y_test[letters], predictions[letters]):.2%}")

