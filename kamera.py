import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import os
from collections import deque


MODEL_PATH = "model.keras"
DATA_DIR = "processed_clean"
SEQ_LEN = 60
NUM_FEATURES = 126


labels = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])


# MODEL

model = tf.keras.models.load_model(MODEL_PATH)
print("Model yüklendi.")


# MEDIAPIPE (SADECE EL)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# LANDMARK

def normalize_landmarks(hand_landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
    coords -= coords.mean(axis=0)
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten()

def extract_landmarks(results):
    data = []
    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            data.extend(normalize_landmarks(hand.landmark))
    while len(data) < NUM_FEATURES:
        data.extend(np.zeros(63))
    return np.array(data[:NUM_FEATURES])


# kamera açma

cap = cv2.VideoCapture(0)
sequence = deque(maxlen=SEQ_LEN)
predicted = False

while cap.isOpened() and not predicted:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    lm = extract_landmarks(results)
    sequence.append(lm)

    cv2.putText(
        frame,
        f"Frame: {len(sequence)}/{SEQ_LEN}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2
    )

    cv2.imshow("EL TOPLAMA", frame)

    if len(sequence) == SEQ_LEN:
        X = np.expand_dims(np.array(sequence), axis=0)  # (1,60,126)
        probs = model.predict(X, verbose=0)[0]
        pred_label = labels[np.argmax(probs)]
        conf = np.max(probs)

        print(f"\n✅ Tahmin: {pred_label}  | Güven: {conf:.2f}")
        predicted = True

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
