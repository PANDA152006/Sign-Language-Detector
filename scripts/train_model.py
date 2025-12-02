import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import joblib

# Load CSV
CSV_PATH = "../dataset_landmark/asl_landmarks.csv"
df = pd.read_csv(CSV_PATH)

print("Loaded dataset shape:", df.shape)

# Separate features & labels
X = df.drop("label", axis=1).values  # shape: (n_samples, 63)
y = df["label"].values

# Encode labels (A → 0, B → 1, etc.)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

NUM_CLASSES = len(label_encoder.classes_)
INPUT_SIZE = X.shape[1]  # 63

print("Number of classes:", NUM_CLASSES)
print("Input feature size:", INPUT_SIZE)

# Normalize features (very important)
X = (X - X.mean(axis=0)) / X.std(axis=0)

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)


# Custom Dataset Loader
class ASLDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_dataset = ASLDataset(X_train, y_train)
val_dataset = ASLDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)


# MLP Model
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


# Initialize Model
model = ASLClassifier(INPUT_SIZE, NUM_CLASSES)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 50
best_accuracy = 0


# Training Loop
for epoch in range(EPOCHS):
    model.train()
    train_losses = []

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    # Validation
    model.eval()
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            outputs = model(batch_X)
            preds = torch.argmax(outputs, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(batch_y.cpu().numpy())

    acc = accuracy_score(val_labels, val_preds)

    if acc > best_accuracy:
        best_accuracy = acc
        torch.save(model.state_dict(), "../models/asl_mlp_model.pth")
        joblib.dump(label_encoder, "../models/label_encoder.pkl")

    print(f"Epoch [{epoch+1}/{EPOCHS}]  Loss: {np.mean(train_losses):.4f}  Val Acc: {acc:.4f}")


print("\nTraining complete!")
print("Best Validation Accuracy:", best_accuracy)
print("Model saved to: ../models/asl_mlp_model.pth")
