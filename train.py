#Importing depdencies...
import torch
import torch.nn as nn
from PreProcessor import load_dataset
from model import ClassifierD

#Configuring gpu...
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Train and Test dataset path...
train_path = "/home/kevin/Downloads/archive (1)/plantvillage/PlantVillage"
test_path = "/home/kevin/Downloads/archive (1)/PlantVillage"

#DataLoader for train and test...
train_DataLoader,class_name = load_dataset(root_dir=train_path)
test_DataLoader,class_name = load_dataset(root_dir=test_path)

#Creating model object...
model_ = ClassifierD(no_classes=len(class_name)).to(DEVICE)

#Optimizer and Loss...
Optimizer = torch.optim.Adam(
    [p for p in model_.parameters() if p.requires_grad], 
    lr=0.001)
Loss = nn.CrossEntropyLoss()

#Hyper parameters...
Epoch = 5

import os

# Create a directory to save your checkpoints
checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# Tracks the highest accuracy to save the "best" model dynamically
best_test_acc = 0.0

print(f"Starting training on device: {DEVICE}")

for epoch in range(Epoch):
    # ================= TRAINING PHASE =================
    model_.train()
    running_train_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for batch_idx, (images, labels) in enumerate(train_DataLoader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        Optimizer.zero_grad()
        outputs = model_(images)
        loss = Loss(outputs, labels)
        loss.backward()
        Optimizer.step()
        
        running_train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        
    epoch_train_loss = running_train_loss / total_train
    epoch_train_acc = (correct_train / total_train) * 100

    # ================= VALIDATION / TEST PHASE =================
    model_.eval()
    running_test_loss = 0.0
    correct_test = 0
    total_test = 0
    
    with torch.no_grad():
        for images, labels in test_DataLoader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            outputs = model_(images)
            loss = Loss(outputs, labels)
            
            running_test_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()
            
    epoch_test_loss = running_test_loss / total_test
    epoch_test_acc = (correct_test / total_test) * 100
    
    print(f"Epoch [{epoch+1}/{Epoch}] "
          f"| Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.2f}% "
          f"| Test Loss: {epoch_test_loss:.4f} Acc: {epoch_test_acc:.2f}%")

    # ================= OPTIONAL: SAVE BEST CHECKPOINT =================
    if epoch_test_acc > best_test_acc:
        best_test_acc = epoch_test_acc
        best_path = os.path.join(checkpoint_dir, "best_plantvillage_model.pth")
        
        # Save a comprehensive dictionary containing model weights and training metadata
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model_.state_dict(),
            'optimizer_state_dict': Optimizer.state_dict(),
            'test_acc': best_test_acc,
            'class_names': class_name  # Storing this helps map predictions later
        }, best_path)
        print(f"--> Saved new BEST checkpoint to {best_path} (Acc: {best_test_acc:.2f}%)")

# ================= FINAL SAVE AFTER ALL EPOCHS =================
final_path = os.path.join(checkpoint_dir, "final_plantvillage_model.pth")
torch.save(model_.state_dict(), final_path)
print(f"\nTraining complete! Final epoch weights saved to {final_path}")