import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


DATA_DIR = "processed_clean"
MODEL_PATH = "model.keras"
EPOCHS = 30
BATCH_SIZE = 16
TEST_SIZE = 0.2
RANDOM_STATE = 42


X, y = [], []

labels = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])

if len(labels) < 2:
    raise ValueError("En az 2 sınıf klasörü olmalı.")

label_map = {label: i for i, label in enumerate(labels)}

for label in labels:
    label_dir = os.path.join(DATA_DIR, label)
    for file in os.listdir(label_dir):
        if file.endswith(".npy"):
            data = np.load(os.path.join(label_dir, file))
            X.append(data)
            y.append(label_map[label])

X = np.array(X)
y = tf.keras.utils.to_categorical(y, num_classes=len(labels))

print("Veri şekli:", X.shape)     # (N, 60, 126)
print("Etiket şekli:", y.shape)


# TRAIN / VAL AYIR

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=np.argmax(y, axis=1)
)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1], X.shape[2])),

    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(len(labels), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)


# KAYDET

model.save(MODEL_PATH)
print(f"\n✅ Model kaydedildi: {MODEL_PATH}")