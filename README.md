# MNIST CNN Classification Project

## Project Goal
This project uses a Convolutional Neural Network (CNN) to classify handwritten digit images from the MNIST dataset.

## Dataset
The dataset used in this project is MNIST, which contains grayscale handwritten digit images from 0 to 9.

- Image size: 28 × 28
- Number of classes: 10
- Training set: automatically downloaded by torchvision
- Test set: automatically downloaded by torchvision

## Model Structure
The CNN model contains:
- 2 convolutional layers
- ReLU activation
- Max pooling layers
- Fully connected layers
- Dropout for reducing overfitting

## Workflow
1. Load MNIST dataset
2. Split training data into training set and validation set
3. Train CNN model
4. Monitor training loss and validation loss
5. Apply Early Stopping
6. Save the best model
7. Evaluate on the test set
8. Visualize loss curves and prediction examples

## Files
- src/model.py → defines the CNN model
- src/train.py → trains the model and saves the best checkpoint
- src/predict.py → loads the trained model and visualizes prediction examples

## Results
- Test Accuracy: 99.15%
- The training process showed stable convergence
- Early Stopping helped stop training when validation performance stopped improving
- The model successfully predicted handwritten digit examples

## Output Files
The project generates:
- outputs/best_mnist_cnn.pth
- outputs/loss_curve.png
- outputs/prediction_examples.png

## Project Structure
mnist_cnn_project/
│
├── data/
│
├── outputs/
│   ├── best_mnist_cnn.pth
│   ├── loss_curve.png
│   └── prediction_examples.png
│
├── src/
│   ├── model.py
│   ├── train.py
│   └── predict.py
│
├── README.md
└── requirements.txt

## Requirements
torch
torchvision
matplotlib

## How to Run

### 1. Train the model
python src/train.py

### 2. Run prediction examples
python src/predict.py

## Conclusion
This project demonstrates a complete deep learning workflow using PyTorch, including dataset loading, CNN model design, training, validation, overfitting control, model saving, and prediction visualization.
The final model achieved strong performance on MNIST and reached 99.15% test accuracy, which shows that the CNN successfully learned effective visual features for handwritten digit classification.