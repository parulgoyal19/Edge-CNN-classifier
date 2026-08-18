# Importing dependencies...
import torch
import torch.nn as nn
from torchvision import models

# Loading weights and model...
weights = models.MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights) 

# Extracting Layers and Freezing 50 % of them...
cnn_stack = model.features

layers = list(cnn_stack.parameters())
half_point = len(layers) // 2

for i, param in enumerate(layers):
    if i < half_point:
        param.requires_grad = False
    else:
        param.requires_grad = True  

# Custom architecture...
class ClassifierD(nn.Module):
    """Core network comprising the MobileNet v2 backbone and Custom classification MLP."""
    def __init__(self, no_classes):
        super().__init__()

        self.cnn_stack = cnn_stack
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1280,512),
            nn.LeakyReLU(),
            nn.Linear(512,256),
            nn.LeakyReLU(),
            nn.Linear(256, no_classes)
        )
    
    def forward(self, x):
        out = self.cnn_stack(x)
        out = self.head(out)
        return out
    
# use...
if __name__ == "__main__":
    D1 = ClassifierD(10)
    # Change p.numel to p.numel()
    model_parameters = sum(p.numel() for p in D1.parameters() if p.requires_grad)
    # Calculate model size in Megabytes (MB)
    model_size_mb = sum(p.numel() * p.element_size() for p in D1.parameters()) / (1024 ** 2)

    print(f"Total Model Size: {model_size_mb:.2f} MB")
    print(f"Total trainable parameters in your model: {model_parameters:,}")


