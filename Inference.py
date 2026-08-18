import os
import sys
import torch
from PIL import Image
from torchvision import transforms

# 1. IMPORT YOUR ARCHITECTURE DIRECTLY FROM YOUR FILE
from model import ClassifierD

# 2. Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints/best_plantvillage_model.pth"

# 3. Standard Preprocessing (Must match your training exactly)
def preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert('RGB')
    transform_pipeline = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform_pipeline(img)

# 4. Multi-Format Inference Engine
def run_inference(input_target):
    # Load your checkpoint dictionary
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    class_names = checkpoint['class_names']
    
    # Instantiate the clean blueprint you imported from model.py
    model = ClassifierD(no_classes=len(class_names))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()

    # Step 1: Gather target image paths (File or Folder)
    image_paths = []
    if os.path.isdir(input_target):
        valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
        image_paths = [os.path.join(input_target, f) for f in os.listdir(input_target) if f.endswith(valid_extensions)]
        if not image_paths:
            print(f"No valid images found in folder: {input_target}")
            return
    elif os.path.isfile(input_target):
        image_paths = [input_target]
    else:
        print(f"Error: Target path '{input_target}' does not exist.")
        return

    # Step 2: Construct the batch tensor using torch.stack
    tensor_list = [preprocess_image(path) for path in image_paths]
    batch_tensor = torch.stack(tensor_list).to(DEVICE)

    # Step 3: Run the forward prediction pass
    with torch.no_grad():
        logits = model(batch_tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidences, predicted_indices = torch.max(probabilities, dim=1)

    # Step 4: Display results in a clean table
    print("\n" + "="*75)
    print(f"{'IMAGE NAME':<40} | {'PREDICTED CLASS':<22} | {'CONFIDENCE':<10}")
    print("="*75)
    
    for i, path in enumerate(image_paths):
        filename = os.path.basename(path)
        pred_class = class_names[predicted_indices[i].item()]
        conf_score = confidences[i].item() * 100
        print(f"{filename:<40} | {pred_class:<22} | {conf_score:.2f}%")
        
    print("="*75)

if __name__ == "__main__":
    # Fallback default path if no terminal argument is passed
    target = "0a0dbf1f-1131-496f-b337-169ec6693e6f___NREC_B.Spot 9241.jpg" 
    
    if len(sys.argv) > 1:
        target = sys.argv[1]
        
    run_inference(target)
