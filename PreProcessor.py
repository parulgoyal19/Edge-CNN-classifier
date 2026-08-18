import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

def load_dataset(root_dir, batch_size=32, target_size=(224, 224)):
    """Loads images from the directory and return a dataloader and class list."""
    # 1. Define the preprocessing pipeline
    transform_pipeline = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 2. Automatically load images and assign labels based on folder names
    dataset = datasets.ImageFolder(root=root_dir, transform=transform_pipeline)
    
    # 3. Create a DataLoader to handle batching and shuffling
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return dataloader, dataset.classes

#use...
if __name__ == "__main__":
    File_path = input("File Path : ")
    train_loader, train_classes = load_dataset(File_path)
    print(f"Classes : {train_classes}")