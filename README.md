# From ANN Reproduction to Robust, Explainable and Intelligent Classification

## Project 1 — Week 11

This project reproduces and evaluates an Artificial Neural Network (ANN) approach for breast-cancer classification using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

The work is based on:

> Rahman et al. (2021), *Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer*.

Reference article: [PMC7924699](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/)  
Dataset: [UCI Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

## Week 11 objectives

The notebook provides the first reproducible scientific baseline:

- Dataset acquisition and verification
- Exploratory data analysis
- Leakage-aware preprocessing
- Reproduction of the reference ANN configuration
- Taguchi-style hidden-neuron screening
- Thirty repeated ANN experiments
- Ten-fold cross-validation
- Initial ANN and ensemble comparisons
- Evaluation metrics and visualizations
- Comparison with the published results
- Initial observations, limitations, and research planning

## Models

The notebook evaluates each model in a dedicated section:

- Improved ANN (IANN) with 15 hidden neurons
- Alternative ANN configuration
- Gradient Boosting
- Random Forest
- AdaBoost
- SVM with an RBF kernel
- Bagging
- XGBoost
- Stacking

The models are evaluated using accuracy, sensitivity, specificity, precision, F1-score, ROC-AUC, confusion matrices, and ROC curves.

## Repository structure

```text
.
├── ml.ipynb
├── README.md
└── *.csv                 # Generated result files after execution
```

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- Internet access on the first run if the dataset or packages must be downloaded

The notebook installs `ucimlrepo` and `xgboost` automatically if they are not already available. For a cleaner environment setup, they can also be installed manually:

```bash
pip install jupyter pandas numpy matplotlib seaborn scipy scikit-learn ucimlrepo xgboost
```

## Running the project

Start Jupyter from the repository directory:

```bash
jupyter notebook
```

Then open `ml.ipynb` and run:

```text
Kernel → Restart Kernel and Run All Cells
```

The notebook can load the WDBC dataset in either of two ways:

1. It uses a local `wdbc.data` file if one is present in the notebook directory.
2. Otherwise, it downloads the dataset through `ucimlrepo`.

No Google Colab functionality is required.

## Generated outputs

After execution, the notebook produces:

- `week11_complete_model_comparison.csv`

The notebook also displays the repeated-run results, neuron-screening results, comparison tables, and visualizations directly in Jupyter. These outputs can be exported from the notebook when needed for the report or presentation.

## Reproducibility

- Stratified train/validation/test splits are used.
- The reference protocol uses approximately 70% training, 15% validation, and 15% testing data.
- Random seeds are explicitly controlled.
- Scaling is fitted on training data only.
- The final test data is not used for hyperparameter tuning.
- The ANN experiment is repeated across 30 seeds to measure stability.

The published paper reports an average test accuracy of approximately 98.8% and a ten-fold cross-validation accuracy of approximately 98.7%. Exact reproduction may differ because the paper used MATLAB and does not specify every training and randomization detail.

## Scope separation

This repository currently focuses on the Week 11 baseline. The following activities are reserved for Week 12:

- Advanced hyperparameter optimization
- Deeper and regularized ANN architectures
- Robustness experiments
- SHAP, LIME, and other XAI methods
- The optional reinforcement-learning extension

## Limitations

- WDBC is a small, historical benchmark dataset.
- Results should not be interpreted as clinical validation.
- Accuracy alone is insufficient for medical classification; sensitivity and specificity are also reported.
- Results may vary because of random partitions and differences between Python and the original MATLAB implementation.

## Citation

```text
Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., and Usman, O. L.
Artificial neural network with Taguchi method for robust classification model to
improve classification accuracy of breast cancer.
PeerJ Computer Science, 7, e344, 2021.
https://doi.org/10.7717/peerj-cs.344
```
