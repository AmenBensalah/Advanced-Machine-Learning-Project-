# From ANN reproduction to deep stacking on WDBC

## Project 1 · Weeks 11 and 12

Open **ml.ipynb** for the complete study. Week 11 is the starting notebook. Week 12 extends the supplied stacking protocol with an ANN that has four hidden layers and a separate pre-stacking experiment. The notebook includes the computed tables and figures.

### Run locally

Use Python 3.11 or 3.12. From the project folder run

```bash
python -m pip install jupyter numpy pandas scipy matplotlib seaborn scikit-learn joblib xgboost shap
jupyter notebook ml.ipynb
```

Select **Kernel → Restart Kernel and Run All Cells**. In Colab upload the notebook, install missing packages and run all cells. No API key is required. A local WDBC file is optional. Without one, the notebook uses the dataset bundled with scikit-learn. The identifier is excluded and malignant is coded as 1. Expect 569 rows, 30 predictors, 357 benign and 212 malignant cases.

Week 12 can also run from its own import cell. Reduce WORKERS from 5 to 2 if memory is limited. The defaults are 30 runs and 10 robustness trials. Keep them for the reported protocol. N_RUNS and N_ROB can be reduced through environment variables for debugging. The written interpretation refers to the full run. Rerunning replaces the CSV outputs in the current directory.

## Week 11 · Reference experiments

- Verify data, class balance, missing values, scales and correlations.
- Apply a stratified 70/15/15 split. Fit scaling on training observations.
- Screen 10–20 hidden units on validation data. This is a simplified Taguchi-style screen.
- Run the 15-unit logistic ANN 30 times and perform ten-fold cross-validation.
- Compare Gradient Boosting, Random Forest, AdaBoost, SVM, Bagging, XGBoost, stacking and the IANN. Discuss the published benchmark and limitations.

## Week 12 · Experimental design

The new ANN uses 64 → 32 → 16 → 8 hidden units, ReLU, Adam, learning rate 0.002, L2 penalty 0.01 and at most 800 iterations. Its single sigmoid output estimates the probability of malignancy. The five-unit meta-MLP belongs to the original comparison. It is separate from the deep base network.

| Experiment | Implementation |
|---|---|
| E1 | ANN4, RF, XGB and the LR + RF Week 11 control |
| E2 | RF + XGB, RF + ANN4, XGB + ANN4 and all three with LR |
| E3 | Compare LR, depth-limited RF and a five-unit MLP as meta-models |
| E4 | RF, XGB and ANN4 → LR, RF and MLP → LR |
| E4b | Pre-stacking adds five-fold out-of-fold RF, XGB and RBF-SVM probabilities to 30 measurements before ANN4 |
| E5 | 10 seeds × 5 models × 3 training fractions × 4 Gaussian noise levels |
| E6 | Permutation importance, Spearman agreement, top-five Jaccard stability and Kernel SHAP |

Seeds 42–71 define matched test sets. The full logistic stack is fixed in advance for E5 and E6. Cross-fitting uses five folds. The sequential three-level design reuses the level-zero matrix, so its inner predictions are not fully nested. Validation stays separate in Week 12. Wilcoxon tests are exploratory because repeated holdouts overlap. PR-AUC in the exports is average precision.

## Results

Accuracy is reported as mean ± sample standard deviation in percent. FN totals count test appearances across runs.

| Model | Accuracy | Sensitivity | Specificity | ROC-AUC | FN |
|---|---:|---:|---:|---:|---:|
| Stack RF+XGB+ANN / MLP | 98.02% ± 1.65 | 97.08% | 98.58% | 0.9938 | 28 |
| Stack3 RF+XGB+ANN / LR,RF,MLP -> LR | 98.02% ± 1.76 | 96.98% | 98.64% | 0.9940 | 29 |
| Stack RF+XGB+ANN / LR | 98.02% ± 1.70 | 96.98% | 98.64% | 0.9938 | 29 |
| Stack RF+XGB+ANN / RF | 97.83% ± 1.69 | 96.56% | 98.58% | 0.9921 | 33 |
| Stack W11 (LR+RF / LR) | 97.79% ± 1.60 | 96.35% | 98.64% | 0.9950 | 35 |
| Stack XGB+ANN / LR | 97.79% ± 1.60 | 96.25% | 98.70% | 0.9936 | 36 |
| Stack RF+ANN / LR | 97.67% ± 1.67 | 96.04% | 98.64% | 0.9938 | 38 |
| ANN | 97.56% ± 1.74 | 95.94% | 98.52% | 0.9898 | 39 |
| Pre-ANN4 | 97.29% ± 1.57 | 95.73% | 98.21% | 0.9903 | 41 |
| Stack RF+XGB / LR | 96.51% ± 2.03 | 94.69% | 97.59% | 0.9926 | 51 |
| XGB | 96.43% ± 2.16 | 94.69% | 97.47% | 0.9922 | 51 |
| RF | 96.40% ± 1.89 | 94.48% | 97.53% | 0.9917 | 53 |

## Interpretation of paired experiments
Differences are in percentage points (first model minus comparator). A positive change favours the first model. These verdicts describe the observed means. See the paired tests above for uncertainty.

| Hypothesis | Observed result | Interpretation |
|---|---|---|
| H1 · Adding ANN4 improves recall | +2.29 recall and +1.51 accuracy | Supported on mean recall. |
| H2 · Full stack matches the strongest individual | +0.47 vs ANN | Matches or exceeds the highest observed individual mean. |
| H3 · Logistic meta-model leads | +0.19 vs RF and +0.00 vs MLP | LR has the highest or tied mean. |
| H4 · Third level adds no accuracy | +0.00 | No observed gain. |
| H4d · Pre-stacking improves ANN4 | -0.27 | No higher mean accuracy with the three extra probabilities. |

A single changed decision moves accuracy by 1.16 points on a test set of 86. A small mean difference can therefore come from just a few discordant decisions across partitions. The best individual mean is descriptive and is not a model-selection rule.

## H5 and H6 · Reading the stress tests and explanations
**H5.** At maximum noise with full training data, the full LR stack loses 3.72 points versus 3.60 for ANN4. With only one quarter of training data and no noise, the losses are 2.09 and 2.33 points respectively. The stack has a smaller loss than ANN4 in 1 of these two scenarios. Noise measures sensitivity to perturbed inputs, while subsampling changes what the models can learn.

**H6.** Spearman agreement with the stack is 0.38 for ANN4, 0.47 for RF and 0.61 for XGB. Mean top-five Jaccard overlap is 0.23. The highest SHAP magnitude belongs to **perimeter_worst** and the largest permutation loss to **texture_worst**. Their full rankings correlate at 0.78. The two methods measure different quantities, so these rankings do not establish causal relevance.

## Conclusion
The original IANN15 scored 97.83% on average. ANN4 reached 97.56% ± 1.74, the full logistic stack 98.02% ± 1.70, three levels 98.02% ± 1.76 and pre-stacking 97.29% ± 1.57. Mean accuracy is only one criterion. The full logistic stack missed 29 malignant test appearances compared with 39 for ANN4. Reused observations prevent interpreting these counts as unique patients. Independent external data would be needed to assess clinical generalization.

## Files

- `ml.ipynb` contains both weeks, code, figures and interpretations.
- `week11_summary.csv` and `week11_runs.csv` contain the eight baseline models. The original `week11_complete_model_comparison.csv` export is also retained.
- `week12_stacking_summary.csv` and `week12_stacking_runs.csv` contain 12 configurations and 360 evaluations.
- `week12_stacking_robustness.csv` contains 600 evaluations.
- `week12_permutation.csv`, `week12_spearman.csv` and `week12_top5.csv` describe importance and agreement.
- `week12_shap.csv` and `week12_shap_values.csv` contain the SHAP comparison and the 30 local explanations.

## Sources

- [Rahman et al. (2021), PeerJ Computer Science 7:e344](https://doi.org/10.7717/peerj-cs.344)
- [UCI Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- Supplied group materials, original Week 11 ml.ipynb and Hanin’s Week 12 stacking notebook.
