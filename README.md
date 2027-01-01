# From ANN Reproduction to Robust, Explainable and Intelligent Classification

## Project 1: ANN and Advanced Classification

This project reproduces and extends an Artificial Neural Network (ANN) approach for breast cancer classification using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

The work is based on:

> Rahman et al. (2021), *Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer*.

Reference article: [PMC7924699](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/)  
Dataset: [UCI Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

## Objectives

- Reproduce the reference ANN
- Improve it with deeper and regularized architectures
- Compare it with ensemble learning methods
- Optimize hyperparameters, including with reinforcement learning
- Evaluate robustness to noise and limited data
- Explain predictions with XAI methods

## Models and methods

- **Neural networks:** paper-style ANN with 15 hidden neurons, ANN with dropout, deeper ANNs
- **Ensembles:** Random Forest, AdaBoost, Gradient Boosting, XGBoost, Bagging, Stacking
- **Other models:** Logistic Regression, SVM
- **Optimization:** Taguchi-style screening, Grid Search, Random Search, Optuna, Q-learning
- **Explainability:** SHAP, LIME, permutation importance

The models are evaluated using accuracy, sensitivity, specificity, precision, F1-score, ROC-AUC, confusion matrices and ROC curves.

## Implementation

The `main` branch contains the baseline reproduction. Each extended study is on its own branch.

| Study | Branch | Notebook |
|---|---|---|
| Baseline reproduction | `main` | `ml.ipynb` |
| Stacking and tuning | `hanin's-branch` | `WDBC_Stacking_ANN_Ensemble_v4.ipynb` |
| Dropout, stacking and reinforcement learning | `maha's-branch` | `ml_(1) (3).ipynb` |
| Bagging | `mohamed's-branch` | `Projet_1_WDBC_Notebook.ipynb` |
| Deeper ANN with grid search | `youssef's-branch` | `youssef1920 (1).ipynb` |
| Two-layer ANN and AdaBoost | `amen's-branch` | `ml.ipynb` |
| Five-layer ANN and XGBoost | `ghaieth` | `ML validation final samedi.ipynb` |

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- Internet access on the first run to download the dataset and packages

```bash
pip install jupyter pandas numpy matplotlib seaborn scipy scikit-learn ucimlrepo xgboost tensorflow shap lime optuna gradio joblib
```

## Running the experiments

```bash
git clone https://github.com/AmenBensalah/Advanced-Machine-Learning-Project-.git
cd Advanced-Machine-Learning-Project-
git checkout "<branch name from the table>"
jupyter notebook
```

Open the notebook listed for that branch and run:

```text
Kernel → Restart Kernel and Run All Cells
```

Some notebooks were written in Google Colab and may need their Colab-specific cells removed to run locally.

## Main findings

- The highest reported test accuracy is 98.84%, against 98.8% in the reference paper.
- Deeper networks gave no clear gain.
- Ensemble methods are competitive but not clearly better than a simple ANN.
- Worst perimeter, worst area and concave points are among the most influential features.

## Reproducibility

- Stratified data splits and cross-validation are used.
- Random seeds are explicitly controlled.
- Test protocols differ between studies, so their results are not directly comparable.

## Limitations

- WDBC is a small, historical benchmark dataset.
- Differences between models are often only one patient.
- Results should not be interpreted as clinical validation.

## Citation

```text
Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., and Usman, O. L.
Artificial neural network with Taguchi method for robust classification model to
improve classification accuracy of breast cancer.
PeerJ Computer Science, 7, e344, 2021.
https://doi.org/10.7717/peerj-cs.344
```
