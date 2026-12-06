# Hybrid Quantum-Classical Machine Learning for Alzheimer's Diagnosis

A hybrid quantum-classical machine learning pipeline for classifying
Alzheimer's disease stages from brain MRI images. The model combines
**MobileNetV3** for classical feature extraction with a **parameterized
quantum circuit (PQC)** for quantum feature processing and
classification. A **Random Forest** classifier is used as the classical
baseline.

The project also includes a web application for uploading MRI scans and
obtaining predictions through a FastAPI inference service.

## Overview

Alzheimer's disease is associated with progressive changes in brain
structure. This project investigates whether a hybrid quantum-classical
architecture can classify MRI scans into four diagnostic categories:

-   Non-Demented
-   Very Mild Demented
-   Mild Demented
-   Moderate Demented

The main model uses a pretrained MobileNetV3 backbone to extract image
features. These features are passed through classical layers and encoded
into a variational quantum circuit. The circuit's measurement outputs
are then processed by classical layers to produce the final four-class
prediction.

## Model Architecture

The hybrid pipeline follows these stages:

1.  **MRI preprocessing** --- resize, convert to grayscale, and
    normalize the input image.
2.  **Feature extraction** --- use pretrained MobileNetV3 to obtain
    image features.
3.  **Feature projection** --- flatten and pass the extracted features
    through fully connected layers to match the quantum circuit input
    dimensions.
4.  **Quantum feature processing** --- encode features using
    parameterized rotation gates and process them through variational
    and entanglement layers.
5.  **Measurement** --- obtain expectation values from the quantum
    circuit.
6.  **Classification** --- pass the measured values through classical
    linear layers to predict one of the four classes.

``` mermaid
flowchart TD
    A["Input MRI image"] --> B["Preprocessing<br/>Resize, grayscale, normalization"]
    B --> C["Pretrained MobileNetV3"]
    C --> D["Flatten and fully connected layers"]
    D --> E["Quantum feature encoding"]
    E --> F["Variational quantum circuit<br/>8 qubits · 3 blocks"]
    F --> G["Measurement expectation values"]
    G --> H["Classical linear layers"]
    H --> I["Four-class prediction"]
```

### Quantum Circuit Configuration

  Parameter            Configuration
  -------------------- ---------------------------------------
  Number of qubits     8
  Variational blocks   3
  Rotation gates       RX, RY, RZ
  Entanglement         CNOT gates between consecutive qubits
  Random seed          42

The quantum circuit maps the classical feature vector into a quantum
state, applies trainable rotations and entangling operations, and
returns expectation values that are used by the final classical
classifier.

## Dataset

The study uses publicly available Alzheimer's MRI image datasets,
including:

-   [Augmented Alzheimer's MRI Dataset
    (Kaggle)](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
-   [Alzheimer's MRI Dataset (Mendeley
    Data)](https://data.mendeley.com/datasets/ch87yswbz4/1)

The dataset used in our experiments contains the following image counts:

  Class                  Number of images
  -------------------- ------------------
  Non-Demented                      9,600
  Very Mild Demented                8,960
  Mild Demented                     8,960
  Moderate Demented                 6,464
  **Total**                    **33,984**

Images are resized, converted to grayscale, and normalized before being
passed to the model.

> Dataset versions and preprocessing can affect the final sample counts.
> Refer to the project report and dataset sources for details.

## Baseline: Random Forest

A Random Forest classifier is implemented as the classical baseline. It
is trained on features extracted from the MRI images, with individual
decision-tree predictions combined through majority voting.

We used the following parameters for the Random Forest baseline:

  Parameter              Value
  ---------------------- ----------
  Number of estimators   100
  Maximum depth          23
  Criterion              Entropy
  Maximum features       `sqrt`
  Class weight           Balanced

## Training Configuration

The hybrid model uses the following training setup:

| Parameter                            | Value                  |
|--------------------------------------|------------------------|
| Optimizer                            | Adam                   |
| CNN learning rate                    | `1e-5`                 |
| Fully connected / QML learning rate  | `1e-3`                 |
| Scheduler                            | Cosine Annealing       |
| Loss function                        | Weighted Cross-Entropy |
| Batch size                            | 32                     |
| Epochs                               | 25                     |
| Data-loader workers                  | 4                      |
| Prefetch factor                      | 3                      |
| MobileNetV3 pretrained weights       | Enabled                |
| Dropout rate                         | 0.5                    |

Separate learning rates are used for the pretrained CNN feature
extractor and the trainable fully connected and quantum components. The
lower CNN learning rate helps preserve pretrained representations while
the remaining layers adapt to the classification task.

## Results

The report compares the hybrid quantum-classical model with the Random
Forest baseline.

| Model                         | Accuracy | Precision | Recall | F1-score |
|-------------------------------|---------:|----------:|-------:|---------:|
| Random Forest                 | 76.00%   | 74.00%    | 75.00% | 74.00%   |
| **Hybrid Quantum-Classical Model** | **97.29%** | **97.51%** | **97.52%** | **97.51%** |

The hybrid model outperformed the Random Forest baseline on all four
reported metrics.

The report also presents training and validation loss curves. It
describes both losses as decreasing over the training period, with
validation loss falling from approximately 0.42 to 0.06 and training
loss from approximately 1.1 to 0.06.

**Note:** These are the results reported in the project paper. They
should be interpreted in the context of the dataset composition,
preprocessing, and evaluation split used in the experiments.

## Web Application and Inference

The trained model is exposed through a web application:

-   **Frontend:** Next.js, TypeScript, and Tailwind CSS
-   **Backend:** FastAPI
-   **Inference flow:** The frontend accepts an MRI image upload. The
    backend decodes the base64-encoded image, applies the required
    preprocessing, runs model inference, and returns the predicted
    class.
-   **Prediction:** A softmax layer is applied to the model output, and
    the class with the highest probability is returned.
-   **API documentation:** FastAPI Swagger UI is available for
    interactive endpoint testing.

The web interface allows users to upload a brain MRI scan and view the
predicted Alzheimer's stage.

## Technology Stack

| Area                       | Tools                            |
|----------------------------|----------------------------------|
| Deep learning              | PyTorch                          |
| Quantum machine learning   | PennyLane                        |
| Classical baseline         | Scikit-learn                     |
| Data processing and Viz    | NumPy, Pandas, Matplotl          |
| Backend / inference API    | FastAPI                          |
| Frontend                   | Next.js, TypeScript, Tailwind CSS |

## Hardware

We performed the experiments on a system with an
**Apple M4 Pro chip and 24 GB of unified memory**. The reported
implementation used this setup without requiring a specialized quantum
processor.

## Limitations and Future Work

Potential directions for further work include:

-   Expand the dataset to improve generalization across more diverse
    patient populations.
-   Optimize quantum circuit depth and qubit utilization.
-   Benchmark against state-of-the-art transformer-based and
    convolutional neural network architectures.
-   Incorporate explainable AI methods to improve interpretability.
-   Explore multimodal imaging data to improve diagnostic relevance.

## Project Report

The accompanying report provides the full methodology, model
configurations, experiments, results, architecture figures, and
references.

See [`docs/Report.pdf`](docs/Report.pdf) (place the report at this path, or
update the link to its location in your repository).

## Disclaimer

This project is an academic research implementation. Its predictions are
not a medical diagnosis and should not be used as a substitute for
assessment by a qualified healthcare professional.
