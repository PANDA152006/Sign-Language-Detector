import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

RAW_DATASET = "../dataset_raw/Type_01_(Raw_Gesture)"
OUTPUT_CSV = "../dataset_landmark/asl_landmarks.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)

data_rows = []

def process_image(image_path, label):
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if not result.multi_hand_landmarks:
        return None

    hand = result.multi_hand_landmarks[0]
    row = []

    for lm in hand.landmark:
        row.extend([lm.x, lm.y, lm.z])   # 21 landmarks → 63 values

    row.append(label)
    return row


labels = os.listdir(RAW_DATASET)
labels = sorted(labels)

print("Found labels:", labels)

for label in labels:
    folder = os.path.join(RAW_DATASET, label)

    if not os.path.isdir(folder):
        continue

    print(f"Processing label: {label}")

    for file_name in os.listdir(folder):
        image_path = os.path.join(folder, file_name)

        row = process_image(image_path, label)
        if row is not None:
            data_rows.append(row)


# Save CSV
columns = []
for i in range(21):
    columns += [f"x{i}", f"y{i}", f"z{i}"]

columns.append("label")
df = pd.DataFrame(data_rows, columns=columns)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\nSUCCESS: Saved {len(df)} landmark samples to {OUTPUT_CSV}")
