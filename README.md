# AI-101: Machine Learning on Three Data Modalities

**Course**: Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Department**: Department of Intelligent Systems, The University of Lahore  
**Instructor**: Dr. Muhammad Awais, AI Architect  

---

## Student Information

| Student Name | Roll Number | Section | GitHub Username | Repository Link |
| :--- | :--- | :--- | :--- | :--- |
| **Ahmad Ali** | **70177681** | Section A | [ahmad94](https://github.com/ahmad94) | [AI101-ML-Assignment-70177681](https://github.com/ahmad94/AI101-ML-Assignment-70177681) |

---

## Tasks Overview & Index

This repository covers machine learning implementations across three distinct modalities: **Numerical**, **Mixed (Numerical + Text)**, and **Unstructured Sequence-to-Sequence**.

### Attempted Tasks Summary

| Modality Pool | Task ID | Task Description | Dataset | Primary Metrics | Status | Executed Notebook | Report PDF |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pool A (Numerical)** | **A2** *(Graded)* | Concrete Compressive Strength Prediction | UCI Concrete (id 165) | RMSE, MAE, $R^2$ | Graded Task | [`A2_Concrete_Strength/A2_notebook.ipynb`](./A2_Concrete_Strength/A2_notebook.ipynb) | [`A2_Concrete_Strength/report/70177681_A2_Report.pdf`](./A2_Concrete_Strength/report/70177681_A2_Report.pdf) |
| **Pool A (Numerical)** | **A1** *(Bonus)* | Breast Cancer Diagnosis | UCI Breast Cancer (id 17) | Recall, F1, ROC-AUC | Bonus Task | [`A1_Breast_Cancer/A1_notebook.ipynb`](./A1_Breast_Cancer/A1_notebook.ipynb) | [`A1_Breast_Cancer/report/70177681_A1_Report.pdf`](./A1_Breast_Cancer/report/70177681_A1_Report.pdf) |
| **Pool A (Numerical)** | **A3** *(Bonus)* | Dry Bean Variety Recognition | UCI Dry Bean (id 602) | Macro-F1, Accuracy | Bonus Task | [`A3_Dry_Bean/A3_notebook.ipynb`](./A3_Dry_Bean/A3_notebook.ipynb) | [`A3_Dry_Bean/report/70177681_A3_Report.pdf`](./A3_Dry_Bean/report/70177681_A3_Report.pdf) |
| **Pool B (Mixed)** | **B1** *(Graded)* | Fraudulent Job Posting Detection | EMSCAD Kaggle | Fraud F1, PR-AUC, ROC-AUC | Graded Task | [`B1_Fake_Job_Postings/B1_notebook.ipynb`](./B1_Fake_Job_Postings/B1_notebook.ipynb) | [`B1_Fake_Job_Postings/report/70177681_B1_Report.pdf`](./B1_Fake_Job_Postings/report/70177681_B1_Report.pdf) |
| **Pool B (Mixed)** | **B2** *(Bonus)* | Wine Critic Score Prediction | Wine Reviews Kaggle | MAE, RMSE, $R^2$ | Bonus Task | [`B2_Wine_Review_Scores/B2_notebook.ipynb`](./B2_Wine_Review_Scores/B2_notebook.ipynb) | [`B2_Wine_Review_Scores/report/70177681_B2_Report.pdf`](./B2_Wine_Review_Scores/report/70177681_B2_Report.pdf) |
| **Pool B (Mixed)** | **B3** *(Bonus)* | Clothing Review Star Ratings | Women's E-Commerce Kaggle | Macro-F1, Ordinal MAE | Bonus Task | [`B3_Clothing_Review_Ratings/B3_notebook.ipynb`](./B3_Clothing_Review_Ratings/B3_notebook.ipynb) | [`B3_Clothing_Review_Ratings/report/70177681_B3_Report.pdf`](./B3_Clothing_Review_Ratings/report/70177681_B3_Report.pdf) |
| **Pool C (Seq2Seq)** | **C1** *(Graded)* | English-to-Urdu Machine Translation | OPUS-100 (en-ur) | sacreBLEU, chrF | Graded Task | [`C1_English_Urdu_Translation/C1_notebook.ipynb`](./C1_English_Urdu_Translation/C1_notebook.ipynb) | [`C1_English_Urdu_Translation/report/70177681_C1_Report.pdf`](./C1_English_Urdu_Translation/report/70177681_C1_Report.pdf) |
| **Pool C (Seq2Seq)** | **C2** *(Bonus)* | BBC News Abstractive Summarization | XSum Hugging Face | ROUGE-1/2/L | Bonus Task | [`C2_News_Summarisation/C2_notebook.ipynb`](./C2_News_Summarisation/C2_notebook.ipynb) | [`C2_News_Summarisation/report/70177681_C2_Report.pdf`](./C2_News_Summarisation/report/70177681_C2_Report.pdf) |
| **Pool C (Seq2Seq)** | **C3** *(Bonus)* | Image Captioning with CNN + LSTM | Flickr8k Kaggle | BLEU-1 to BLEU-4 | Bonus Task | [`C3_Image_Captioning/C3_notebook.ipynb`](./C3_Image_Captioning/C3_notebook.ipynb) | [`C3_Image_Captioning/report/70177681_C3_Report.pdf`](./C3_Image_Captioning/report/70177681_C3_Report.pdf) |

---

## Repository Structure

```text
AI101-ML-Assignment-70177681/
|-- README.md                         # Student metadata, task index, reproduction instructions
|-- AI_DISCLOSURE.md                  # Comprehensive AI usage declaration
|-- requirements.txt                  # Python dependencies
|-- .gitignore                        # Standard exclusions (data, checkpoints, caches)
|-- A1_Breast_Cancer/                 # Task A1 (Bonus)
|   |-- A1_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- A2_Concrete_Strength/             # Task A2 (Primary Graded)
|   |-- A2_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- A3_Dry_Bean/                      # Task A3 (Bonus)
|   |-- A3_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- B1_Fake_Job_Postings/             # Task B1 (Primary Graded)
|   |-- B1_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- B2_Wine_Review_Scores/            # Task B2 (Bonus)
|   |-- B2_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- B3_Clothing_Review_Ratings/       # Task B3 (Bonus)
|   |-- B3_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- C1_English_Urdu_Translation/      # Task C1 (Primary Graded)
|   |-- C1_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
|-- C2_News_Summarisation/            # Task C2 (Bonus)
|   |-- C2_notebook.ipynb
|   |-- report/ (PDF & LaTeX source)
|   |-- figures/
|   `-- data/README.md
`-- C3_Image_Captioning/              # Task C3 (Bonus)
    |-- C3_notebook.ipynb
    |-- report/ (PDF & LaTeX source)
    |-- figures/
    `-- data/README.md
```

---

## Environment Setup & Reproduction

### 1. Clone the Repository
```bash
git clone https://github.com/ahmad94/AI101-ML-Assignment-70177681.git
cd AI101-ML-Assignment-70177681
```

### 2. Create Virtual Environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Running the Notebooks
Each notebook is completely self-contained and sequentially reproducible from top to bottom. Simply start Jupyter Lab or Jupyter Notebook:
```bash
jupyter lab
```
Open any `<TaskID>_notebook.ipynb` and execute **Kernel -> Restart & Run All**.

---

## Academic Integrity & Verification Guarantee
- **Zero Leakage**: All scalers, imputers, vectorizers, and tokenizers are strictly fit on the training split only.
- **Single Test Set Evaluation**: The holdout test set is held unseen throughout exploration, cross-validation, and tuning, and evaluated exactly once for final metrics.
- **Verifiable Metrics**: Every number, standard deviation, and graphic in the submitted reports is directly computed and programmatically exported by its corresponding executed notebook.
