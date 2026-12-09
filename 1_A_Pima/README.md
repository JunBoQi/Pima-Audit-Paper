# Preprocessing choices dominate reported performance on the Pima diabetes benchmark

**Author.** Junbo Qi, College of Art and Information Engineering, Dalian Polytechnic University,
Dalian, China. ORCID [0009-0007-0428-5954](https://orcid.org/0009-0007-0428-5954) · carter_2025@qq.com

> ORCID is the authoritative identifier for this author; the romanised name is not unique.
> Work published under a different ORCID is not part of this record.

A reproducibility audit of a workflow of the kind routinely produced with WEKA. The
claim is narrow and checkable: **a single preprocessing option changes the reported
AUC more than the choice of classifier does.**

> **Status.** Manuscript in preparation. This work has not yet been peer reviewed. The repository is published so that the claims can be checked and the analysis re-run before submission.

## Result

| Classifier | Audited pipeline (nominal features, zeros kept) | Corrected pipeline (numeric, median-imputed) | Gap |
|---|---|---|---|
| Naive Bayes | 0.739 | 0.813 | +0.074 |
| Decision tree | 0.572 | 0.699 | +0.127 |
| Random forest | 0.643 | 0.823 | +0.181 |
| Linear SVM | 0.831 | 0.828 | -0.003 |
| Logistic regression | 0.835 | 0.830 | -0.005 |

Encoding accounts for 89-100% of the total gap for the three cardinality-sensitive
classifiers and for none of it for the two linear ones. That contrast is the negative
control, and it identifies the mechanism: the loss of order information available to
the learner, not any property of the data.

## Reproduce

```bash
pip install -r requirements.txt
python run_cond.py 1     # audited pipeline
python run_cond.py 2
python run_cond.py 3
python run_cond.py 4     # corrected pipeline
python analyse.py        # tables and figures
```

Each condition runs ten stratified 10-fold cross-validations, 100 estimates per cell.
A few minutes on a laptop CPU; no GPU, no network.

`analyse.py` alone reproduces every table and figure from the committed fold files
in `results/` and needs no model fitting.

## Layout

```
run_cond.py     one preprocessing condition: the classifiers, the CV driver
analyse.py      merges the fold files, runs the exact paired tests, draws the figures
charts.py       a small Pillow chart helper
data/           the dataset exactly as used (768 records, no header row)
results/        fold-level metrics for every condition and classifier
manuscript/     the manuscript
```

## Three artefacts this audit found

1. The CSV has no header, so the first record became the column names; the sample
   count is 767 rather than 768, and the record lost is a positive case.
2. `NumericToNominal` was applied to every attribute, so the tree learners can no
   longer express a threshold such as `glucose > 140`.
3. The impossible zeros were described as imputed but are still present.

## Limitations

One dataset, one workflow. The magnitudes are specific to a small tabular problem
with high-cardinality features. Hyper-parameters were fixed a priori and not tuned,
so that differences between cells reflect preprocessing alone.

## Citation and license

See `CITATION.cff`. The dataset is the Pima Indians Diabetes dataset from the UCI
Machine Learning Repository; please cite the original source as well. Code is MIT.
