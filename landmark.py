# landmark.py
import cv2
import os
import numpy as np
import mediapipe as mp


DATASET_DIR = "veriset2"
OUTPUT_DIR = "processed_clean"
SEQUENCE_LENGTH = 60
MIN_FRAMES = 5   # aşırı bozuk videoları elemek için

os.makedirs(OUTPUT_DIR, exist_ok=True)

mp_holistic = mp.solutions.holistic


# NORMALİZASYON

def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    center = coords.mean(axis=0)
    coords -= center
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten()  # (63,)

def extract_landmarks(results):
    data = []

    # SOL EL
    if results.left_hand_landmarks:
        data.extend(normalize_landmarks(results.left_hand_landmarks.landmark))
    else:
        data.extend(np.zeros(21 * 3))

    # SAĞ EL
    if results.right_hand_landmarks:
        data.extend(normalize_landmarks(results.right_hand_landmarks.landmark))
    else:
        data.extend(np.zeros(21 * 3))

    return np.array(data)  # (63,)


with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    for label in os.listdir(DATASET_DIR):
        label_path = os.path.join(DATASET_DIR, label)
        save_path = os.path.join(OUTPUT_DIR, label)
        os.makedirs(save_path, exist_ok=True)

        for video in os.listdir(label_path):
            video_path = os.path.join(label_path, video)
            cap = cv2.VideoCapture(video_path)

            frames = []

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(frame)
                frames.append(extract_landmarks(results))

            cap.release()

            if len(frames) < MIN_FRAMES:
                print(f"Atlandı (çok kısa): {label}/{video}")
                continue

            # 🔴 Video süresi UMURSANMAZ → 60 frame'e yeniden örnekleme
            idxs = np.linspace(0, len(frames) - 1, SEQUENCE_LENGTH).astype(int)
            sequence = np.array([frames[i] for i in idxs])  # (60, 63)

            np.save(
                os.path.join(save_path, video.replace(".mp4", ".npy")),
                sequence
            )

            print(f"✔ {label}/{video} işlendi")

print("✅ Landmark çıkarma ve veri temizleme tamamlandı.")
