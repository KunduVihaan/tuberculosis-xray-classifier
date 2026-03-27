# Tuberculosis Detection from Chest X-Rays

A convolutional neural network (CNN) built with TensorFlow that classifies chest X-ray images as **Normal** or **Tuberculosis-positive**, achieving 99% recall on TB detection.

## Why This Matters

Tuberculosis remains one of the world's deadliest infectious diseases, especially in developing countries where access to radiologists is limited. An automated screening tool that can flag potential TB cases from chest X-rays could help bridge that gap, enabling faster diagnosis and treatment.

## Dataset

The [Tuberculosis (TB) Chest X-ray Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) from Kaggle, containing 4,200 chest X-ray images:
- 3,500 Normal
- 700 Tuberculosis-positive

## Approach

- **Preprocessing:** Resized all images to 224x224, converted to grayscale, normalized pixel values to 0-1
- **Class Imbalance:** Used data augmentation (rotation, shifting, zoom, horizontal flip) to generate synthetic TB images and balance the training set
- **Architecture:** 3-block CNN (Conv2D → MaxPooling2D) followed by Dense layers with Dropout for regularization
- **Split:** 80% training, 10% validation, 10% test with stratified sampling

## Results

| Metric | Normal | TB |
|--------|--------|----|
| Precision | 1.00 | 0.91 |
| Recall | 0.98 | 0.99 |
| F1-Score | 0.99 | 0.95 |

Overall accuracy: 98%

The model catches 99% of TB cases while only producing a small number of false alarms — the ideal tradeoff for a medical screening tool where missing a sick patient is far more dangerous than a false positive.

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- scikit-learn

## How to Run

1. Clone this repo
2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
3. Place the `Normal/` and `Tuberculosis/` folders in the project directory
4. Install dependencies: `pip install tensorflow matplotlib numpy scikit-learn`
5. Open `tb_classifier.ipynb` and run all cells