import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import os

# --- CONFIGURATION FOR BIOPSY ---
DATA_DIR = 'dataset_biopsy'       # <--- LOOKS AT NEW FOLDER
SAVE_NAME = 'biopsy_model.pth'    # <--- SAVES AS NEW BRAIN
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

def train_biopsy_brain():
    # 1. SETUP DEVICE (Mac Silicon)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🔬 Training Biopsy Model on: {device}")

    # 2. PRE-PROCESSING (Standard for Microscope slides)
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(), # Cells can be any orientation
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. LOAD DATA
    print(f"📂 Loading images from '{DATA_DIR}'...")
    if not os.path.exists(DATA_DIR):
        print(f"❌ ERROR: Folder '{DATA_DIR}' not found!")
        print("Please create 'dataset_biopsy' and put 'cancer'/'non_cancer' folders inside.")
        return

    full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
    
    # Split 80/20
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"✅ Classes found: {full_dataset.classes}")
    print(f"📊 Images: {len(train_data)} training | {len(val_data)} validation")

    # 4. BUILD MODEL (ResNet50)
    print("🧠 Building the neural network...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # Modify the output layer for 2 classes (Cancer vs Normal)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2) 

    model = model.to(device)

    # 5. SETUP OPTIMIZER
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 6. TRAINING LOOP
    print("\n🔥 STARTING MICROSCOPE TRAINING...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)python train_biopsy.py
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        epoch_acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss:.4f} | Accuracy: {epoch_acc:.2f}%")

    # 7. SAVE
    print("\n💾 Saving Biopsy Brain...")
    torch.save(model.state_dict(), SAVE_NAME)
    print(f"✅ SUCCESS! Model saved as '{SAVE_NAME}'")

if __name__ == '__main__':
    train_biopsy_brain()