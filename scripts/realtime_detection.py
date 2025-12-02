import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from collections import deque
import joblib

# =========================
# 1. PATHS
# =========================
CSV_PATH = "../dataset_landmark/asl_landmarks.csv"   # same as training
MODEL_PATH = "../models/asl_mlp_model.pth"
LABEL_ENCODER_PATH = "../models/label_encoder.pkl"




# =========================
# 2. LOAD MODEL + LABEL ENCODER
# =========================

# MLP architecture (must match training)
class ASLClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ASLClassifier, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)


# Load dataset once to compute mean/std (same as during training)
df = pd.read_csv(CSV_PATH)
X = df.drop("label", axis=1).values

feature_mean = X.mean(axis=0)
feature_std = X.std(axis=0)

INPUT_SIZE = X.shape[1]

# Load label encoder (saved using torch.save)
label_encoder = joblib.load(LABEL_ENCODER_PATH)
NUM_CLASSES = len(label_encoder.classes_)

# Initialize and load model weights
model = ASLClassifier(INPUT_SIZE, NUM_CLASSES)
state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()

print("Model and label encoder loaded.")
print("Classes:", label_encoder.classes_)


# =========================
# 3. MEDIAPIPE HANDS SETUP
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils


# =========================
# 4. HELPER: GET LANDMARK VECTOR FROM FRAME
# =========================
def get_hand_landmarks_from_frame(frame_bgr):
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if not result.multi_hand_landmarks:
        return None, frame_bgr

    hand_landmarks = result.multi_hand_landmarks[0]
    row = []
    h, w, c = frame_bgr.shape

    # Collect x,y,z for 21 landmarks
    for lm in hand_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z])

    # Draw landmarks on frame (for visualization)
    mp_drawing.draw_landmarks(
        frame_bgr,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS
    )

    return np.array(row, dtype=np.float32), frame_bgr


# =========================
# 5. TEMPORAL SMOOTHING + SENTENCE BUILDING
# =========================
pred_history = deque(maxlen=15)  # last 15 predictions for smoothing
current_sentence = ""
last_committed_char = None


def majority_vote(preds):
    if not preds:
        return None
    values, counts = np.unique(preds, return_counts=True)
    return values[np.argmax(counts)]


# =========================
# 6. MAIN LOOP (WEBCAM)
# =========================
cap = cv2.VideoCapture(0)  # 0 = default webcam
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting real-time detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)  # mirror view
    landmarks_vec, frame = get_hand_landmarks_from_frame(frame)

    predicted_char = ""

    if landmarks_vec is not None:
        # Normalize using same stats as training
        x = (landmarks_vec - feature_mean) / feature_std
        x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # shape: (1, 63)

        with torch.no_grad():
            outputs = model(x_tensor)
            pred_idx = torch.argmax(outputs, dim=1).item()
            predicted_char = label_encoder.inverse_transform([pred_idx])[0]

        # Add to history for smoothing
        pred_history.append(predicted_char)
        stable_pred = majority_vote(list(pred_history))

        # Logic to build sentence when prediction is stable
        if stable_pred is not None:
            # Show stable prediction on screen
            display_char = stable_pred

            # Commit logic: only commit when prediction changes
            # and stays stable for some frames
            if len(pred_history) == pred_history.maxlen:
                if stable_pred != last_committed_char:
                    if stable_pred == "SPACE":
                        current_sentence += " "
                        last_committed_char = stable_pred
                    elif stable_pred == "DEL":
                        current_sentence = current_sentence[:-1]
                        last_committed_char = stable_pred
                    else:
                        current_sentence += stable_pred
                        last_committed_char = stable_pred
    else:
        # No hand detected → clear recent predictions so it doesn't keep committing
        pred_history.clear()
        predicted_char = ""

    # =========================
    # 7. DRAW UI
    # =========================
    # Show current stable prediction
    cv2.rectangle(frame, (10, 10), (250, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"Letter: {predicted_char}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show current sentence at bottom
    cv2.rectangle(frame, (10, frame.shape[0] - 60),
                  (frame.shape[1] - 10, frame.shape[0] - 10), (0, 0, 0), -1)
    cv2.putText(frame, f"Text: {current_sentence}", (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("ASL Real-time Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        # Clear sentence manually if you want
        current_sentence = ""
        last_committed_char = None

cap.release()
cv2.destroyAllWindows()
