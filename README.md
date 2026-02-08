# LazyCNN to RobustCNN: Understanding and Mitigating Spurious Correlations

This project investigates how CNNs can learn spurious correlations (e.g., color-digit associations) instead of shape-based features, and demonstrates techniques to build more robust models. We work with a colored MNIST dataset where LazyCNN learns to rely on color shortcuts, while RobustCNN is trained to focus on actual digit shapes.

## Project Overview

This repository explores:
- **Spurious Correlation Learning**: How CNNs can exploit color as a shortcut instead of learning digit shapes
- **Model Interpretability**: Using Grad-CAM to visualize what features models focus on
- **Robust Training**: Techniques to prevent models from learning spurious correlations
- **Adversarial Analysis**: Comparing robustness of lazy vs. robust models
- **Mechanistic Interpretability**: Using Sparse Autoencoders (SAE) to decompose hidden activations

## Directory Structure

```
.
├── README.md                          # Project documentation
├── LazyCNN_to_RobustCNN/             # Main notebook directory
│   ├── Task0.ipynb                   # Dataset generation (colored MNIST)
│   ├── Task1.ipynb                   # LazyCNN training
│   ├── Task-2.ipynb                  # LazyCNN evaluation
│   ├── Task3.ipynb                   # Grad-CAM visualization for LazyCNN
│   ├── Task4.ipynb                   # RobustCNN training
│   ├── Task-5.ipynb                  # Adversarial robustness comparison
│   └── Task-6.ipynb                  # Sparse Autoencoder interpretability
├── data/                             # Dataset storage
│   └── colored_mnist.zip            # Colored MNIST dataset (generated)
└── weights/                          # Pre-trained model weights
    ├── lazycnn_weights_2.pth        # Trained LazyCNN weights
    └── robustcnn_weights.pth        # Trained RobustCNN weights
```

## Setup and Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional, but recommended)

### Dependencies

Install required packages:

```bash
pip install torch torchvision numpy matplotlib pillow opencv-python jupyter
```

**Required Libraries:**
- `torch` >= 1.10.0
- `torchvision` >= 0.11.0
- `numpy` >= 1.21.0
- `matplotlib` >= 3.4.0
- `Pillow` >= 8.3.0
- `opencv-python` >= 4.5.0
- `jupyter` or `jupyterlab`

## How to Run

> **⚠️ Important: File Paths**  
> Before running the notebooks, ensure you update the dataset and weight file paths according to your local directory structure:
> - Dataset paths: `./data/colored-mnist/train` and `./data/colored-mnist/test`
> - Weight paths: `./weights/lazycnn_weights_2.pth` and `./weights/robustcnn_weights.pth`
> 
> Different notebooks may use different path formats (some use `./colored-mnist/`, others use `./data/colored-mnist/`). Adjust paths in each notebook to match your actual directory structure before execution.

>Dataet link : - [colored-mnist](https://drive.google.com/file/d/1avUfqQCBjeBZbQtzjqb1j1zJQH-1PF7A/view?usp=sharing) 
>Add this "colored-mnist" to ./data

>Unzip files before using to avoid issues.

### 1. Generate Dataset (Task 0)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task0.ipynb
```
- Generates colored MNIST dataset with spurious color-digit correlations
- Creates training and test sets in `data/colored-mnist/`
- Each digit is assigned a specific color (e.g., 0=red, 1=green)

### 2. Train LazyCNN (Task 1)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task1.ipynb
```
- Trains a CNN that learns to associate colors with digits
- Achieves high accuracy on biased training set
- Saves weights to `weights/lazycnn_weights_2.pth`

### 3. Evaluate LazyCNN (Task 2)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task-2.ipynb
```
- Tests LazyCNN performance on test dataset
- Reveals poor generalization when color-digit correlation breaks

### 4. Visualize with Grad-CAM (Task 3)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task3.ipynb
```
- Applies Grad-CAM to visualize what LazyCNN focuses on
- Shows that model attends to color regions instead of digit shapes
- Generates heatmaps overlaid on input images

### 5. Train RobustCNN (Task 4)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task4.ipynb
```
- Trains a robust CNN with data augmentation (random colorization)
- Forces model to learn shape-based features
- Saves weights to `weights/robustcnn_weights.pth`
- Grad-CAM shows focus on digit shapes rather than colors

### 6. Adversarial Robustness Analysis (Task 5)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task-5.ipynb
```
- Compares adversarial robustness: minimum perturbation δ needed to fool each model
- Tests which model requires larger perturbations to misclassify
- Demonstrates RobustCNN's superior robustness

### 7. Sparse Autoencoder Interpretability (Task 6)
```bash
jupyter notebook LazyCNN_to_RobustCNN/Task-6.ipynb
```
- Applies Sparse Autoencoder (SAE) to decompose hidden activations
- Extracts interpretable features from convolutional layers
- Uses sparsity constraint to identify key feature detectors

## Approach and Methodology

### Problem: Spurious Correlations
CNNs can learn "shortcuts" in training data. In our colored MNIST dataset, each digit has a consistent color, allowing the model to predict based on color alone without learning digit shapes.

### Solution Strategy

1. **Dataset Creation**
   - Generate colored MNIST with strong color-digit correlations
   - Training set: 95% correlation between color and digit
   - Test set: Reduced correlation to test generalization

2. **LazyCNN Training**
   - Standard CNN architecture (3 conv layers + 2 FC layers)
   - Trained on biased dataset
   - Learns color-based shortcuts (spurious correlation)

3. **Interpretability Analysis**
   - **Grad-CAM**: Visualizes attention maps showing color focus
   - **SAE**: Decomposes features into interpretable components

4. **Robust Training**
   - **Data Augmentation**: Random color jittering during training
   - **Diverse Colorization**: Each digit sees multiple colors
   - Force model to ignore color and learn shape

5. **Evaluation**
   - Accuracy on unbiased test sets
   - Grad-CAM comparison (color vs. shape focus)
   - Adversarial perturbation resistance

### Key Results

- **LazyCNN**: High training accuracy (~90%+), poor generalization on color-shifted test data(~20%-)
- **RobustCNN**: High training accuracy, significantly better generalization
- **Grad-CAM**: LazyCNN focuses on color regions; RobustCNN focuses on digit edges/shapes
- **Adversarial Robustness**: RobustCNN requires larger perturbations to fool

## Task Links (External Notebooks)

- [Task 0](https://colab.research.google.com/drive/1i8J_edJvJL2cDmCecRJbnS0cDjiapnPZ?usp=sharing) - Dataset Generation
- [Task 1](https://www.kaggle.com/code/asrithasingam/task1) - LazyCNN Training
- [Task 2](https://www.kaggle.com/code/asrithasingam/task2) - LazyCNN Evaluation
- [Task 3](https://www.kaggle.com/code/asrithasingam/task3) - Grad-CAM Visualization
- [Task 4](https://www.kaggle.com/code/asrithasingam/task4) - RobustCNN Training
- [Task 5](https://www.kaggle.com/code/asrithasingam/task5) - Adversarial Analysis
- [Task 6](https://www.kaggle.com/code/asrithasingam/task6) - Sparse Autoencoder

## Reproducibility

All experiments are logged in Jupyter notebooks with:
- Clear markdown explanations
- Visible outputs (training logs, accuracy metrics, visualizations)
- Random seeds set for reproducibility
- Model architecture definitions included
- Training hyperparameters documented

To reproduce results:
1. Run notebooks sequentially (Task 0 → Task 6)
2. Or use pre-trained weights in `weights/` directory
3. All visualizations and metrics are saved in notebook outputs

## References

- Grad-CAM: Visual Explanations from Deep Networks
- Sparse Autoencoders for Interpretability
- Colored MNIST dataset methodology

## Author

Asritha Singam  
