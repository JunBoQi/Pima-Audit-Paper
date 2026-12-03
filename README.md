# Preprocessing, Not Classifier Choice, Dominates Reported Performance on the Pima Indians Diabetes Benchmark

**Author:** Junbo Qi (Dalian Polytechnic University)

## About this Repository
This repository hosts the manuscript for the reproducibility audit of a common WEKA workflow on the Pima Indians Diabetes dataset.

* **Manuscript (PDF):** [Manuscript_Pima_Audit_20261203173744.pdf](./Manuscript_Pima_Audit_20261203173744.pdf)

## Abstract
The Pima Indians Diabetes dataset is one of the most widely used benchmarks in applied machine learning. This study audits a common WEKA workflow and finds that a default discretisation filter (NumericToNominal) reduced random-forest AUC from 0.823 to 0.643, accounting for 99% of the total gap, while imputation of impossible zeros had minimal effect. At the conventional 0.5 threshold, the audited random forest detected 17.6% of diabetic cases, against 61.4% after correction.
