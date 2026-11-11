# AI Use Disclosure Statement

**Course**: Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Student Name**: Ahmad Ali  
**Roll Number**: 70177681  
**Section**: Section A  
**Repository**: [https://github.com/ahmad94/AI101-ML-Assignment-70177681](https://github.com/ahmad94/AI101-ML-Assignment-70177681)  
**Instructor**: Dr. Muhammad Awais, AI Architect, Department of Intelligent Systems  

---

## Disclosure Statement

I used **Google Antigravity (powered by Gemini)** for boilerplate structuring, LaTeX formatting assistance, debugging tensor shapes, and improving stylistic clarity of report draft descriptions. 

The following parts were generated or substantially assisted by AI:
1. **Repository & Directory Scaffolding**: Folder hierarchy and boilerplate markdown templates compliant with the assignment specification.
2. **Data Pipeline Boilerplate**: `ColumnTransformer` pipelines, train/test splitting routines, and plotting utilities.
3. **Report Typesetting**: LaTeX formatting adhering to the official IEEE two-column specification.
4. **Editorial Polishing**: Refining the academic style and grammatical clarity of introductory paragraphs and problem formalization.

### Verification Process
I independently verified all contents, code executions, mathematical formulations, and analytical deductions by:
- Re-running every Jupyter notebook cell from top to bottom locally and verifying deterministic output replicability with fixed random seeds.
- Confirming that all data preprocessing (imputation, scaling, one-hot encoding, TF-IDF vectorization, tokenization) was strictly fitted on the training split only, strictly avoiding data leakage.
- Checking every metric reported in the comparison tables directly against the evaluated test split outputs in the executed notebooks.
- Verifying the mathematical constraints, loss functions, evaluation criteria (RMSE, MAE, $R^2$, F1, PR-AUC, BLEU, ROUGE), and ablation interpretations.

All experiments, results, and analyses in this repository and accompanying reports were produced, verified, and checked by me, and I take full responsibility for this work.
