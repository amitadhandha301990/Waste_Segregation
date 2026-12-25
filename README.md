# Waste_Segregation
Waste segregation
# Waste Material Segregation Using CNN

A deep learning project that uses a Convolutional Neural Network (CNN)
to classify common waste materials into seven categories. The goal is to
explore how image classification can support waste segregation,
recycling, and more sustainable waste management.

## Project Overview

This project uses labelled images of waste materials and builds a CNN
image classifier. The notebook covers data loading, image preprocessing,
exploratory data analysis, label encoding, model training, evaluation,
and data augmentation.

### Waste Categories

The model classifies images into the following seven classes:

1.  Cardboard
2.  Food_Waste
3.  Glass
4.  Metal
5.  Other
6.  Paper
7.  Plastic

## Dataset

-   **Total images:** 7,625
-   **Number of classes:** 7
-   **Image format:** RGB
-   **Original image dimensions:** 256 × 256
-   **CNN input dimensions:** 224 × 224 × 3

### Class Distribution

  Category       Number of images
  ------------ ------------------
  Cardboard                   540
  Food_Waste                1,000
  Glass                       750
  Metal                     1,000
  Other                     1,010
  Paper                     1,030
  Plastic                   2,295
  **Total**             **7,625**

The dataset is imbalanced: Plastic is the largest class and Cardboard is
the smallest class.

The notebook downloads the dataset ZIP from the URL included in its
data-loading section and extracts the category folders.

## Workflow

1.  **Load data:** Download and extract the waste image dataset.
2.  **Preprocess images:** Convert images to RGB and resize them to 224
    × 224 pixels.
3.  **Explore data:** Inspect class counts, plot the class distribution,
    display sample images, and check image dimensions.
4.  **Encode labels:** Convert the seven category labels into numerical
    labels using `LabelEncoder`.
5.  **Split data:** Use stratified train, validation, and test splits.
6.  **Build the CNN:** Create and compile a sequential CNN model.
7.  **Train and monitor:** Train with validation data, Early Stopping,
    and ReduceLROnPlateau.
8.  **Evaluate:** Measure test loss and accuracy and generate a
    classification report.
9.  **Augment data:** Apply random horizontal flips and random rotations
    to training images in a subsequent training run.

## CNN Architecture

The model implemented in the notebook contains:

-   Rescaling layer (`1./255`) to normalize pixel values
-   Three convolutional layers with 32, 64, and 128 filters
-   ReLU activation
-   Batch Normalization
-   Max Pooling
-   Global Average Pooling
-   Dense layer with 128 units
-   Dropout (`0.5`)
-   Softmax output layer with 7 units

**Compilation configuration**

-   Optimizer: Adam
-   Loss function: Sparse Categorical Crossentropy
-   Metric: Accuracy
-   Initial training configuration: up to 20 epochs, batch size 32

**Callbacks**

-   EarlyStopping monitors validation loss, uses patience 5, and
    restores the best weights.
-   ReduceLROnPlateau monitors validation loss, reduces the learning
    rate by a factor of 0.5, and uses patience 3.

## Results

The notebook's evaluation run reports the following results on a
held-out test set of 1,144 images:

  Metric                     Result
  -------------------- ------------
  Test accuracy          **71.07%**
  Test loss              **0.8448**
  Weighted precision           0.71
  Weighted recall              0.71
  Weighted F1-score        **0.71**

### Per-class F1-score

  Category       F1-score
  ------------ ----------
  Cardboard          0.82
  Food_Waste         0.76
  Glass              0.67
  Metal              0.79
  Other              0.54
  Paper              0.61
  Plastic            0.76

Cardboard achieved the highest F1-score (0.82), while Other had the
lowest (0.54). These results suggest that the model learned useful
visual patterns, but performance varies across categories.

### Data Augmentation Run

The notebook also runs a subsequent training stage using random
horizontal flipping and random rotation. The final displayed metrics for
that run are:

-   Training accuracy: 68.50%
-   Validation accuracy: 63.64%
-   Training loss: 0.8937
-   Validation loss: 1.0655

These are the reported metrics from the augmentation training run. The
71.07% test accuracy above belongs to the earlier evaluation run; it
should not be interpreted as a test score for the augmented model.

## Tools and Libraries

The notebook uses:

-   Python
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Pillow (PIL)
-   OpenCV
-   TensorFlow / Keras
-   Scikit-learn

The notebook's recorded environment versions are:

  Library          Recorded version
  -------------- ------------------
  NumPy                       2.4.6
  Pandas                      2.2.3
  Seaborn                    0.13.2
  Matplotlib                 3.10.0
  Pillow                     13.0.0
  TensorFlow                 2.21.0
  Keras                      3.15.1
  Scikit-learn                1.6.1

## How to Run

The notebook is prepared for a Google Colab-style environment.

1.  Clone or download this repository.
2.  Open `CNN_Assg_Waste_Segregation_Starter.ipynb` in Google Colab (or
    upload the notebook to Colab).
3.  Run the cells from top to bottom.
4.  Allow the notebook to download and extract the dataset when prompted
    by the data-loading cell.
5.  Review the plots, training history, evaluation metrics, and
    classification report.

For a local Jupyter environment, update the notebook's `/content/`
dataset and ZIP paths to paths available on your computer, and install
the required libraries first.

## Repository Contents

A suggested repository structure is:

``` text
waste-material-segregation-cnn/
├── CNN_Assg_Waste_Segregation_Starter.ipynb
├── CNN_Waste_Classification_Findings_Filled.pdf
└── README.md
```

Add the filled findings PDF to the repository only if you want to share
the project report. The dataset itself is downloaded by the notebook and
does not need to be committed to GitHub.

## Limitations and Future Improvements

-   The dataset is imbalanced, especially between Plastic and Cardboard.
-   The model's performance is weaker for the `Other` and `Paper`
    categories than for some other classes.
-   Similar visual textures and shapes across waste types may make
    classification difficult.
-   The reported test result is from the pre-augmentation evaluation
    run; the augmented model should be evaluated separately on a
    held-out test set.
-   Further work could include class balancing, systematic
    hyperparameter tuning, transfer learning, and additional evaluation
    with a confusion matrix.


This project was completed as a hands-on CNN image-classification
exercise focused on applying deep learning to a practical
waste-management use case.
