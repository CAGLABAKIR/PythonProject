import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# =====================
# AYARLAR
# =====================
DATA_DIR = "processed_clean"
MODEL_PATH = "model.keras"
TEST_SIZE = 0.2
RANDOM_STATE = 42
SEQ_LEN = 60
NUM_FEATURES = 126


# veri yükleme

X, y = [], []

labels = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])

if len(labels) < 2:
    raise ValueError("En az 2 sınıf olmalı.")

label_map = {label: i for i, label in enumerate(labels)}

for label in labels:
    label_dir = os.path.join(DATA_DIR, label)
    for file in os.listdir(label_dir):
        if file.endswith(".npy"):
            data = np.load(os.path.join(label_dir, file))
            if data.shape == (SEQ_LEN, NUM_FEATURES):
                X.append(data)
                y.append(label_map[label])

if len(X) == 0:
    raise ValueError("Hiç geçerli veri yüklenmedi. processed_clean kontrol et.")

X = np.array(X)
y = tf.keras.utils.to_categorical(y, num_classes=len(labels))

print("Veri şekli:", X.shape)
print("Etiket şekli:", y.shape)
print("Sınıflar:", labels)


# test ayırma

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=np.argmax(y, axis=1)
)


# model

model = tf.keras.models.load_model(MODEL_PATH)
print(f"Model yüklendi: {MODEL_PATH}")


# TEST

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {acc:.4f}")
print(f"Test Loss: {loss:.4f}")


# RAPOR

y_pred = model.predict(X_test)
y_pred_cls = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

num_classes = len(labels)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred_cls,
    labels=np.arange(num_classes),
    target_names=labels,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_true,
    y_pred_cls,
    labels=np.arange(num_classes)
))
