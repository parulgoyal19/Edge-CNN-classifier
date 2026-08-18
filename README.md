# EdgeCNN Plant Disease Classifier

EdgeCNN is a PyTorch image classification project for identifying plant leaf diseases from PlantVillage-style image folders. It uses a pretrained MobileNetV2 feature extractor with a custom classifier head for pepper, potato, and tomato disease classes.

## Project Contents

| Path | Description |
| --- | --- |
| `model.py` | Defines `ClassifierD`, a MobileNetV2-based classifier with a custom MLP head. |
| `PreProcessor.py` | Loads image datasets with resizing, tensor conversion, and ImageNet normalization. |
| `train.py` | Trains the classifier and saves best/final checkpoints. |
| `test.py` | Evaluates the best checkpoint and writes a confusion matrix image. |
| `Inference.py` | Runs prediction on one image or all images in a folder. |
| `checkpoints/best_plantvillage_model.pth` | Best checkpoint dictionary with model weights, optimizer state, epoch, accuracy, and class names. |
| `checkpoints/final_plantvillage_model.pth` | Final model state dictionary from the last training epoch. |
| `confusion_matrix.png` | Saved confusion matrix from evaluation. |

## Model

The classifier uses:

- `torchvision.models.mobilenet_v2` with default pretrained weights
- Frozen first half of MobileNetV2 feature parameters
- Trainable second half of the feature extractor
- Custom classification head:
  - Adaptive average pooling
  - Linear `1280 -> 512`
  - LeakyReLU
  - Linear `512 -> 256`
  - LeakyReLU
  - Linear `256 -> number_of_classes`

The included best checkpoint was saved at epoch 5 with test accuracy of about `99.62%`.

## Supported Classes

The included checkpoint contains 15 classes:

- `Pepper__bell___Bacterial_spot`
- `Pepper__bell___healthy`
- `Potato___Early_blight`
- `Potato___Late_blight`
- `Potato___healthy`
- `Tomato_Bacterial_spot`
- `Tomato_Early_blight`
- `Tomato_Late_blight`
- `Tomato_Leaf_Mold`
- `Tomato_Septoria_leaf_spot`
- `Tomato_Spider_mites_Two_spotted_spider_mite`
- `Tomato__Target_Spot`
- `Tomato__Tomato_YellowLeaf__Curl_Virus`
- `Tomato__Tomato_mosaic_virus`
- `Tomato_healthy`

## Requirements

Install the Python dependencies:

```bash
pip install torch torchvision pillow numpy matplotlib scikit-learn
```

Use a CUDA-enabled PyTorch build if you want GPU acceleration. The scripts automatically fall back to CPU when CUDA is unavailable.

## Dataset Layout

The data loader uses `torchvision.datasets.ImageFolder`, so each class must be a separate subdirectory:

```text
PlantVillage/
  Pepper__bell___Bacterial_spot/
    image1.jpg
    image2.jpg
  Pepper__bell___healthy/
    image1.jpg
  ...
```

The current scripts contain local absolute dataset paths:

```python
train_path = "/home/kevin/Downloads/archive (1)/plantvillage/PlantVillage"
test_path = "/home/kevin/Downloads/archive (1)/PlantVillage"
```

Update these paths in `train.py` and `test.py` before running training or evaluation on another machine.

## Training

Run:

```bash
python train.py
```

Training uses:

- Batch size: `32`
- Image size: `224x224`
- Optimizer: Adam
- Learning rate: `0.001`
- Loss: Cross entropy
- Epochs: `5`

Outputs are saved under `checkpoints/`:

- `best_plantvillage_model.pth`
- `final_plantvillage_model.pth`

## Evaluation

Run:

```bash
python test.py
```

This loads `checkpoints/best_plantvillage_model.pth`, evaluates the configured test dataset, prints accuracy, macro precision, macro recall, macro F1-score, and a per-class classification report.

It also saves:

```text
confusion_matrix.png
```

## Inference

Run inference on the included sample image:

```bash
python Inference.py
```

Run inference on a specific image:

```bash
python Inference.py "path/to/image.jpg"
```

Run inference on every `.jpg`, `.jpeg`, or `.png` image in a folder:

```bash
python Inference.py "path/to/folder"
```

The script prints a table containing the image name, predicted class, and confidence score.

## Notes

- `best_plantvillage_model.pth` is a checkpoint dictionary and should be loaded using the code path in `Inference.py` or `test.py`.
- `final_plantvillage_model.pth` contains only `model.state_dict()`, so it does not include class names or optimizer metadata.
- The preprocessing used for training and inference must stay consistent: resize to `224x224`, convert to tensor, and normalize with ImageNet mean and standard deviation.
