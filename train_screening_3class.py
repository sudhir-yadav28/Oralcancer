import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import os

# -------- CONFIG --------
DATA_DIR = 'dataset'                 # expects cancer / non_cancer / other
SAVE_NAME = 'oral_cancer_model_3class.pth'
NUM_CLASSES = 3                      # cancer, non_cancer, other
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training 3‑class screening model on: {device}")

    # transforms must match app
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    if not os.path.exists(DATA_DIR):
        print(f"ERROR: '{DATA_DIR}' folder not found.")
        return

    full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
    print(f"Classes found: {full_dataset.classes}")  # should be ['cancer','non_cancer','other']

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

    print(f"Images: {len(train_data)} training | {len(val_data)} validation")

    # ----- MODEL -----
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ----- TRAIN -----
    print("\nStarting training...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss:.4f} | Accuracy: {acc:.2f}%")

    # ----- SAVE -----
    print("\nSaving model...")
    torch.save(model.state_dict(), SAVE_NAME)
    print(f"Saved as '{SAVE_NAME}'")

if __name__ == "__main__":
    main()