# Traffic Sign Classification with a Custom VGG16

I built a traffic sign classifier from scratch in PyTorch using a modified VGG16 architecture. The model recognizes **52 traffic sign classes** and achieved **96.77% accuracy** on the test set, correctly classifying 419 of 433 images.

## Results

| Dataset split | Images | Accuracy |
| --- | ---: | ---: |
| Training | 5,114 | 99.59% |
| Validation | 569 | 99.47% |
| Test | 433 | **96.77%** |

Training and validation scores are from epoch 20. I evaluated the saved model on the separate test set. The notebook plots loss and accuracy over time and marks correct predictions in green and mistakes in red.

## How I modified VGG16

I kept the five convolutional blocks and 13 convolutional layers of VGG16 and made two changes.

- **Batch normalization.** I added a `BatchNorm2d` layer between each convolution and its ReLU activation. These 13 layers normalize the feature maps during training.
- **Global average pooling.** I used `AdaptiveAvgPool2d((1, 1))` to average each of the 512 feature maps over its 7 × 7 grid. This reduced the input to the first fully connected layer from 25,088 values to 512.

The classifier has two hidden layers with 4,096 units each. Both use ReLU and 50% dropout. The final layer produces one score per class, and the highest score determines the prediction.

## Dataset and preprocessing

My custom PyTorch `Dataset` loads images from the numbered folders in the [Kaggle Traffic Signs Dataset](https://www.kaggle.com/datasets/tuanai/traffic-signs-dataset) and maps class IDs to sign names using `labels.csv`.

I randomly split `DATA` into 90% training and 10% validation, keeping `TEST` separate for final evaluation. I converted each image to RGB, resized it to 224 × 224 pixels, and converted it to a tensor. I used a mean and standard deviation of 0.5 for each channel.

## Training settings

| Setting | Value |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Cross-entropy |
| Batch size | 32 |
| Epochs | 20 |
| PyTorch seed | 42 |

## Run the notebook

1. Open the notebook in Kaggle or Jupyter and install the dependencies if needed.

   ```bash
   pip install torch torchvision torchsummary numpy pandas matplotlib seaborn pillow tqdm
   ```

2. Set `root_dir` to the folder containing `DATA`, `TEST`, and `labels.csv`. Run the imports, dataset, and `VGG16CNN` definition cells.
3. Choose how to initialize the model.

   - **Train from scratch** — Run the model setup and training cells. The notebook uses two GPUs. On a single GPU or CPU, skip the `nn.DataParallel` line. Skip the checkpoint-loading cell to keep your newly trained weights.
   - **Use a saved model** — Skip training, set `model_path` to your `.pth` file, and run the checkpoint-loading cell. To load GPU weights on a CPU, use `torch.load(model_path, map_location=device, weights_only=True)`.

4. Run the test evaluation cells to calculate accuracy and inspect predictions.

### Predict one test image

After training or loading the model, run this cell to compare a prediction with the correct label.

```python
image, label = ts_loader.dataset[0]

model.eval()
with torch.no_grad():
    scores = model(image.unsqueeze(0).to(device))
    predicted_id = scores.argmax(dim=1).item()

print("Actual sign:", classes[int(label)])
print("Predicted sign:", classes[predicted_id])
```
