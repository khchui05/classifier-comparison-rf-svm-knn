# Comparing Supervised Classifiers Across Datasets
### Five Classifiers on Four UCI Binary Classification Problems
**COGS 118A — Supervised Machine Learning Algorithms | UC San Diego**

---

## Overview

This project is a small-scale replication of the empirical comparison in
**Caruana & Niculescu-Mizil (2006)**, *"An Empirical Comparison of Supervised Learning
Algorithms."* Five classifiers are tuned with cross-validation and compared on four binary
classification datasets from the UCI repository: **Random Forest (RF)**, **SVM with an RBF
kernel**, **k-Nearest Neighbors (KNN)**, **Logistic Regression (LR)** and **Boosted Trees (BST)**.

That's **180 experiments** (4 datasets × 5 models × 3 train/test partitions × 3 trials).

- **Notebook:** [`final_project/118proj.ipynb`](final_project/118proj.ipynb)
- **Report (LaTeX source):** [`report/main.tex`](report/main.tex)

The project began as a smaller comparison of RF, SVM and KNN on three datasets, which is
summarized under [Original Version](#original-version).

---

## Research Questions

> 1. *Which classifier is best on each dataset, and does the overall ranking agree with the
>    2006 paper?*
> 2. *How does each classifier's test performance change as the amount of training data grows?*

---

## Key Findings

- **Tree ensembles do best overall.** RF has the highest mean accuracy and AUC, and BST has the
  best mean accuracy rank.
- **The order matches the 2006 paper.** By mean accuracy: RF > BST > SVM > KNN > LR.
- **The best model still depends on the dataset.** By mean accuracy rank: RF on Wine, BST on
  Adult, SVM on Bank, LR on Student. The Student differences aren't statistically significant.
- **More data helps.** Going from 20% to 80% training data raised accuracy in 18 of 20
  dataset–classifier pairs and AUC in all 20.
- **Accuracy alone can mislead on imbalanced data.** On Student with 20% training data, RF's
  accuracy (0.847) is about the same as always predicting "pass" (0.846), but its AUC is 0.782,
  so it has learned something accuracy doesn't show.

### Overall results

| Model | Mean test accuracy | Mean test AUC | Mean accuracy rank | Mean AUC rank |
|---|---|---|---|---|
| RF | **0.864** | **0.841** | 2.67 | **1.67** |
| BST | 0.863 | 0.823 | **2.42** | 2.33 |
| SVM | 0.860 | 0.810 | 2.75 | 3.50 |
| KNN | 0.858 | 0.795 | 3.75 | 4.17 |
| LR | 0.851 | 0.809 | 3.08 | 3.33 |

*Averaged over all datasets, partitions and trials. Rank 1 = best.*

### Mean test accuracy with 80% training data

| Dataset | RF | SVM | KNN | LR | BST | Majority baseline |
|---|---|---|---|---|---|---|
| Bank | 0.890 | 0.894 | 0.884 | **0.895** | 0.890 | 0.883 |
| Wine | **0.889** | 0.872 | 0.881 | 0.810 | 0.879 | 0.803 |
| Student | 0.851 | 0.851 | 0.849 | 0.864 | **0.867** | 0.846 |
| Adult | 0.863 | 0.854 | 0.843 | 0.850 | **0.867** | 0.761 |

![Classifier ranks by accuracy and AUC](final_project/figures/fig_rank_heatmap.png)

All 180 runs: [`final_project/results.csv`](final_project/results.csv)

---

## Datasets

| Dataset | Source | Rows used | Features | Positive class | Positive rate |
|---|---|---|---|---|---|
| Bank Marketing | UCI #222 | 5,000* | 15 (mixed) | subscribed to term deposit | 11.7% |
| Wine Quality | UCI #186 | 6,497 | 11 (numeric) | quality ≥ 7 | 19.7% |
| Student Performance | UCI #320 | 649 | 30 (mixed) | final grade ≥ 10 (pass) | 84.6% |
| Adult | UCI #2 | 5,000* | 12 (mixed) | income > $50K | 23.9% |

\*Stratified subsamples of 45,211 (Bank) and 48,842 (Adult) rows, to keep the grid searches fast.
See [`data/README.md`](data/README.md) for preprocessing details, including the leakage-prone
columns that were removed.

---

## Methods

- **Train/test partitions:** 20/80, 50/50 and 80/20, stratified by label.
- **Trials:** 3 random splits per partition (seeds 0, 1 and 2). Every classifier sees the same splits.
- **Hyperparameter tuning:** `GridSearchCV` with stratified 5-fold CV on the training set,
  scored by accuracy.
- **Pipelines:** one-hot encoding for categorical features. Numeric features are standardized
  for SVM, KNN and LR. Preprocessing is fit inside each CV fold, so nothing leaks from validation data.
- **Evaluation:** test accuracy and ROC AUC, compared with a majority-class baseline, plus paired
  t-tests and Wilcoxon signed-rank tests.

| Model | Hyperparameter grid |
|---|---|
| Random Forest (500 trees) | `max_features` ∈ {1, 2, 4, 6, 8, 10} |
| SVM (RBF kernel) | `C` ∈ {0.01, 0.1, 1, 10}, `gamma` ∈ {0.001, 0.01, 0.1, 1} |
| KNN | `n_neighbors` ∈ {1, 3, 5, 9, 15, 25, 35, 51}, `weights` ∈ {uniform, distance} |
| Logistic Regression (L2) | `C` ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000} |
| Boosted Trees (200 iterations) | `learning_rate` ∈ {0.03, 0.1, 0.3}, `max_depth` ∈ {2, 4, 8} |

---

## Limitations

- **Three trials** per setting, so the significance tests have limited power. They also aren't
  corrected for multiple comparisons.
- **Subsampled data.** Bank and Adult use 5,000 rows each.
- **Smaller grids and fewer metrics** than the original paper, and no probability calibration.

---

## Original Version

[`01-ClassifierComparison.ipynb`](01-ClassifierComparison.ipynb) compares RF, SVM and KNN on Bank,
Wine and Student (81 runs, accuracy only). It uses 10,000 Bank rows and also tries `C` = 100 for
SVM, so its Bank and SVM numbers differ a little from the final project's.

<details>
<summary>Results: mean test accuracy over 3 trials</summary>

| Dataset | Train % | RF | SVM | KNN | Majority baseline |
|---|---|---|---|---|---|
| Bank | 20 | 0.892 | **0.895** | 0.886 | 0.883 |
| Bank | 50 | 0.892 | **0.894** | 0.887 | 0.883 |
| Bank | 80 | **0.897** | 0.896 | 0.890 | 0.883 |
| Wine | 20 | **0.844** | 0.829 | 0.840 | 0.803 |
| Wine | 50 | **0.873** | 0.857 | 0.867 | 0.803 |
| Wine | 80 | **0.889** | 0.873 | 0.881 | 0.803 |
| Student | 20 | **0.847** | 0.846 | 0.842 | 0.846 |
| Student | 50 | 0.846 | 0.847 | **0.858** | 0.846 |
| Student | 80 | 0.851 | **0.859** | 0.848 | 0.846 |

Full per-trial results: [`results/test_accuracy_by_trial.csv`](results/test_accuracy_by_trial.csv)

![Test accuracy by training size](results/test_accuracy_by_partition.png)

</details>

---

## Repository Structure

```
├── 01-ClassifierComparison.ipynb    # Original version: 3 classifiers × 3 datasets
├── data/
│   ├── README.md                    # Dataset descriptions and preprocessing
│   ├── 00-raw/                      # Downloaded data (not committed)
│   ├── 01-interim/
│   └── 02-processed/
├── modules/
│   └── get_data.py                  # Downloads the four UCI datasets
├── results/                         # Results of the original version
│   ├── test_accuracy_by_partition.png
│   ├── test_accuracy_by_trial.csv   # All 81 runs
│   └── test_accuracy_summary.csv    # Mean ± SD per dataset/model/partition
├── final_project/                   # Final version: 5 classifiers × 4 datasets
│   ├── 118proj.ipynb                # Full experiment and analysis
│   ├── make_figures.py              # Rebuilds the report figures and LaTeX tables
│   ├── checkpoint.pkl, cv_store.pkl # Saved runs, so nothing has to be retrained
│   ├── *.csv                        # Per-run results, summaries, ranks, significance tests
│   └── figures/
├── report/                          # LaTeX source and figures for the written report
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/khchui05/classifier-comparison-rf-svm-knn.git
cd classifier-comparison-rf-svm-knn
pip install -r requirements.txt
```

**Final project.** Run it from inside its folder so it finds the saved results:

```bash
cd final_project
jupyter notebook 118proj.ipynb            # loads saved results
python make_figures.py checkpoint.pkl     # rebuilds figures/ and tables/
```

To retrain from scratch, set `RUN_EXPERIMENTS = True` in the notebook and move `checkpoint.pkl`
out of the folder. Otherwise the notebook resumes from it and skips every finished run.

**Original version.** Run `jupyter notebook 01-ClassifierComparison.ipynb` from the repository
root. This retrains all 81 runs, which takes a while.

**Report.** To compile it, put `neurips_2023.sty` (from the NeurIPS 2023 style files) in `report/`.

---

## Stack

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Pandas](https://img.shields.io/badge/Pandas-data-lightblue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

- **scikit-learn**: pipelines, `GridSearchCV`, Random Forest, SVM, KNN, logistic regression, gradient boosting
- **SciPy**: paired t-tests and Wilcoxon signed-rank tests
- **Pandas / NumPy**: data wrangling
- **ucimlrepo**: dataset loading
- **Matplotlib / Seaborn**: visualization

---

## Author

**Katherine Chui**, COGS 118A, UC San Diego

---

## References

1. Caruana, R., & Niculescu-Mizil, A. (2006). An empirical comparison of supervised learning algorithms. *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 161–168.
2. Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. (Bank Marketing)
3. Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4), 547–553. (Wine Quality)
4. Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. *Proceedings of 5th Future Business Technology Conference*. (Student Performance)
5. Kohavi, R. (1996). Scaling up the accuracy of naive-Bayes classifiers: a decision-tree hybrid. *Proceedings of the 2nd International Conference on Knowledge Discovery and Data Mining (KDD)*, 202–207. (Adult)
6. UCI Machine Learning Repository. https://archive.ics.uci.edu
