import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

# Import your custom modules
from PreProcessor import load_dataset
from model import ClassifierD

# 1. Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEST_PATH = "/home/kevin/Downloads/archive (1)/PlantVillage"
CHECKPOINT_PATH = "checkpoints/best_plantvillage_model.pth"

def evaluate_model():
    # 2. Load the Checkpoint Metadata
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    saved_classes = checkpoint['class_names']
    
    # 3. Load the Test Dataset (using the same preprocessor pipeline)
    print("Loading test dataset loader...")
    test_loader, _ = load_dataset(root_dir=TEST_PATH)
    
    # 4. Initialize Model and Inject Weights
    model = ClassifierD(no_classes=len(saved_classes))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()  # Locks batchnorm layers
    
    # 5. Collect All Predictions and True Labels
    all_preds = []
    all_labels = []
    
    print("Evaluating model on test data...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            # Move results back to CPU for Scikit-Learn
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Convert lists to flat numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    
    # ================= 6. CALCULATE CLASSIFICATION METRICS =================
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
    
    print("\n" + "="*50)
    print(f"{'OVERALL CLASSIFICATION METRICS':^50}")
    print("="*50)
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision (Macro): {precision * 100:.2f}%")
    print(f"Recall (Macro):    {recall * 100:.2f}%")
    print(f"F1-Score (Macro):  {f1 * 100:.2f}%")
    print("="*50)
    
    # Print per-class detailed breakdown
    print("\nDetailed Per-Class Report:")
    print(classification_report(y_true, y_pred, target_names=saved_classes))
    
    # ================= 7. GENERATE VISUAL CONFUSION MATRIX =================
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    # Display the grid matrix
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix - PlantVillage Evaluation")
    plt.colorbar()
    
    # Add axis labels
    tick_marks = np.arange(len(saved_classes))
    plt.xticks(tick_marks, saved_classes, rotation=90)
    plt.yticks(tick_marks, saved_classes)
    
    # Label thresholds for text visibility contrast
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
                 
    plt.ylabel('True Disease Class')
    plt.xlabel('Predicted Disease Class')
    plt.tight_layout()
    
    # Save chart to file system
    matrix_img_path = "confusion_matrix.png"
    plt.savefig(matrix_img_path)
    print(f"\nSaved confusion matrix plot visualization to: {matrix_img_path}")

if __name__ == "__main__":
    evaluate_model()
