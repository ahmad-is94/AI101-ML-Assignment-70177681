"""
Task B1: Detecting Fraudulent Job Postings (EMSCAD)
Author: Ahmad Ali (Roll No: 70177681)
Course: AI-101 Introduction to AI, The University of Lahore
"""

import os
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve, roc_curve, auc, f1_score, precision_score,
    recall_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text) # strip HTML
    text = re.sub(r'http\S+|www\S+', ' ', text) # strip URLs
    text = re.sub(r'[^a-zA-Z\s]', ' ', text) # keep alphabet
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_experiment():
    print("=" * 70)
    print("TASK B1: FRAUDULENT JOB POSTING DETECTION EXPERIMENT")
    print("=" * 70)

    # 1. Load Data
    data_path = os.path.join(os.path.dirname(__file__), "data", "fake_job_postings.csv")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    
    # 2. EDA Metrics
    n_samples = len(df)
    n_fraud = df['fraudulent'].sum()
    fraud_pct = (n_fraud / n_samples) * 100
    print(f"Total postings: {n_samples}, Fraudulent: {n_fraud} ({fraud_pct:.2f}%)")

    missing_series = (df.isnull().sum() / n_samples) * 100
    print("\nMissing Values (%):")
    print(missing_series[missing_series > 0].sort_values(ascending=False))

    fig_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Clean and concatenate text
    df['clean_title'] = df['title'].apply(clean_text)
    df['clean_profile'] = df['company_profile'].apply(clean_text)
    df['clean_desc'] = df['description'].apply(clean_text)
    df['clean_req'] = df['requirements'].apply(clean_text)
    df['clean_ben'] = df['benefits'].apply(clean_text)
    df['full_text'] = (df['clean_title'] + " " + df['clean_profile'] + " " + 
                       df['clean_desc'] + " " + df['clean_req'] + " " + df['clean_ben']).str.strip()
    df['text_length'] = df['full_text'].apply(lambda t: len(t.split()))

    # EDA Figure 1
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (a) Fraud Rate by Company Logo
    logo_fraud = df.groupby('has_company_logo')['fraudulent'].mean() * 100
    sns.barplot(x=logo_fraud.index.astype(str), y=logo_fraud.values, ax=axes[0], palette=['#e74c3c', '#2ecc71'])
    axes[0].set_title("Fraud Rate vs. Has Company Logo", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Has Company Logo (0 = No, 1 = Yes)")
    axes[0].set_ylabel("Fraud Percentage (%)")

    # (b) Text Length Distribution by Class (Log Scale)
    sns.boxplot(x='fraudulent', y='text_length', data=df, ax=axes[1], palette=['#3498db', '#e74c3c'], showfliers=False)
    axes[1].set_title("Word Count Distribution by Class", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Class (0 = Real, 1 = Fraudulent)")
    axes[1].set_ylabel("Word Count")

    # (c) Fraud Rate by Top Employment Types
    emp_fraud = df.groupby('employment_type')['fraudulent'].agg(['mean', 'count'])
    emp_fraud = emp_fraud[emp_fraud['count'] >= 50].sort_values(by='mean', ascending=False)
    sns.barplot(x=emp_fraud.index, y=emp_fraud['mean'] * 100, ax=axes[2], palette='mako')
    axes[2].set_title("Fraud Rate by Employment Type", fontsize=12, fontweight='bold')
    axes[2].set_xlabel("Employment Type")
    axes[2].set_ylabel("Fraud Percentage (%)")
    axes[2].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    eda_fig_path = os.path.join(fig_dir, "eda_b1_job_postings.png")
    plt.savefig(eda_fig_path, dpi=300)
    plt.close()
    print(f"Saved EDA figure to {eda_fig_path}")

    # Structured features
    df['telecommuting'] = df['telecommuting'].fillna(0).astype(int)
    df['has_company_logo'] = df['has_company_logo'].fillna(0).astype(int)
    df['has_questions'] = df['has_questions'].fillna(0).astype(int)
    df['missing_profile'] = df['company_profile'].isnull().astype(int)
    df['missing_requirements'] = df['requirements'].isnull().astype(int)
    df['missing_benefits'] = df['benefits'].isnull().astype(int)
    df['employment_type'] = df['employment_type'].fillna('Unknown')
    df['required_experience'] = df['required_experience'].fillna('Unknown')
    df['required_education'] = df['required_education'].fillna('Unknown')

    struct_cols = ['telecommuting', 'has_company_logo', 'has_questions', 'missing_profile',
                   'missing_requirements', 'missing_benefits', 'text_length',
                   'employment_type', 'required_experience', 'required_education']

    # 3. Stratified 70/15/15 Split
    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        df, df['fraudulent'], test_size=0.30, random_state=42, stratify=df['fraudulent']
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(f"Train samples: {len(X_train_df)}, Val samples: {len(X_val_df)}, Test samples: {len(X_test_df)}")

    # Feature Encoders strictly fit on Train
    cat_cols = ['employment_type', 'required_experience', 'required_education']
    num_cols = ['text_length']
    bin_cols = ['telecommuting', 'has_company_logo', 'has_questions', 'missing_profile', 'missing_requirements', 'missing_benefits']

    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    ohe.fit(X_train_df[cat_cols])
    scaler = StandardScaler()
    scaler.fit(X_train_df[num_cols])

    def get_struct_features(sub_df):
        cat_arr = ohe.transform(sub_df[cat_cols])
        num_arr = scaler.transform(sub_df[num_cols])
        bin_arr = sub_df[bin_cols].values
        return np.hstack([bin_arr, num_arr, cat_arr])

    X_train_struct = get_struct_features(X_train_df)
    X_val_struct = get_struct_features(X_val_df)
    X_test_struct = get_struct_features(X_test_df)

    # TF-IDF fit on Train only
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words='english', min_df=3)
    X_train_text = tfidf.fit_transform(X_train_df['full_text'])
    X_val_text = tfidf.transform(X_val_df['full_text'])
    X_test_text = tfidf.transform(X_test_df['full_text'])

    # Combined features (sparse matrix hstack)
    from scipy.sparse import hstack, csr_matrix
    X_train_comb = hstack([csr_matrix(X_train_struct), X_train_text]).tocsr()
    X_val_comb = hstack([csr_matrix(X_val_struct), X_val_text]).tocsr()
    X_test_comb = hstack([csr_matrix(X_test_struct), X_test_text]).tocsr()

    # 4. Mandatory Ablation Study: (i) Structured-only, (ii) Text-only, (iii) Combined
    print("\n--- RUNNING MANDATORY ABLATION STUDY ---")
    ablation_results = {}

    configs = {
        'Structured-Only': (X_train_struct, X_val_struct, X_test_struct),
        'Text-Only': (X_train_text, X_val_text, X_test_text),
        'Combined (Structured + Text)': (X_train_comb, X_val_comb, X_test_comb)
    }

    for name, (X_tr, X_v, X_te) in configs.items():
        clf = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
        clf.fit(X_tr, y_train)
        
        # Determine best threshold on Validation set to optimize F1 (fraud class)
        val_probs = clf.predict_proba(X_v)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_idx = np.argmax(f1_scores)
        best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

        # Evaluate on Holdout Test Set
        test_probs = clf.predict_proba(X_te)[:, 1]
        test_preds = (test_probs >= best_thresh).astype(int)

        p = precision_score(y_test, test_preds, pos_label=1)
        r = recall_score(y_test, test_preds, pos_label=1)
        f1 = f1_score(y_test, test_preds, pos_label=1)
        pr_auc = average_precision_score(y_test, test_probs)
        roc_auc = roc_auc_score(y_test, test_probs)

        ablation_results[name] = {
            'best_threshold': float(best_thresh),
            'precision': float(p),
            'recall': float(r),
            'f1_fraud': float(f1),
            'pr_auc': float(pr_auc),
            'roc_auc': float(roc_auc)
        }
        print(f"[{name}] Best Thresh: {best_thresh:.3f} | F1: {f1:.4f} | PR-AUC: {pr_auc:.4f} | Recall: {r:.4f}")

    # 5. Model Comparison on Combined Features
    print("\n--- MODEL BENCHMARKING ON COMBINED FEATURES ---")
    models = {
        'Logistic Regression (Baseline)': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'Linear SVM (SGD)': SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=150, class_weight='balanced_subsample', max_depth=15, random_state=42, n_jobs=-1)
    }

    model_eval = {}
    best_probs = None
    best_preds = None
    best_m_name = None
    best_f1 = -1

    for m_name, model in models.items():
        model.fit(X_train_comb, y_train)
        val_probs = model.predict_proba(X_val_comb)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
        f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_idx = np.argmax(f1s)
        thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

        test_probs = model.predict_proba(X_test_comb)[:, 1]
        test_preds = (test_probs >= thresh).astype(int)

        p = precision_score(y_test, test_preds, pos_label=1)
        r = recall_score(y_test, test_preds, pos_label=1)
        f1 = f1_score(y_test, test_preds, pos_label=1)
        pr_auc = average_precision_score(y_test, test_probs)
        roc_auc = roc_auc_score(y_test, test_probs)

        model_eval[m_name] = {
            'threshold': float(thresh),
            'precision': float(p),
            'recall': float(r),
            'f1_fraud': float(f1),
            'pr_auc': float(pr_auc),
            'roc_auc': float(roc_auc)
        }
        if f1 > best_f1:
            best_f1 = f1
            best_probs = test_probs
            best_preds = test_preds
            best_m_name = m_name

    print(f"\nTop Model on Combined Features: {best_m_name} (F1 = {best_f1:.4f})")

    # 6. Key Result Figure (Precision-Recall Curve & Confusion Matrix)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: PR Curve
    p_curve, r_curve, _ = precision_recall_curve(y_test, best_probs)
    axes[0].plot(r_curve, p_curve, color='#2980b9', lw=2.5, label=f'{best_m_name} (PR-AUC = {model_eval[best_m_name]["pr_auc"]:.3f})')
    axes[0].axhline(y=fraud_pct/100, color='r', linestyle='--', label=f'Random Baseline ({fraud_pct/100:.3f})')
    axes[0].set_title("Precision-Recall Curve (Holdout Test Set)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Recall (Malignant/Fraud Class)")
    axes[0].set_ylabel("Precision")
    axes[0].legend()

    # Subplot 2: Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, best_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], cbar=False,
                xticklabels=['Pred Real', 'Pred Fraud'], yticklabels=['True Real', 'True Fraud'])
    axes[1].set_title(f"Test Confusion Matrix ({best_m_name})", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Actual Class")

    plt.tight_layout()
    res_fig_path = os.path.join(fig_dir, "results_b1_job_postings.png")
    plt.savefig(res_fig_path, dpi=300)
    plt.close()
    print(f"Saved results figure to {res_fig_path}")

    # Top Indicative Words/N-grams (via Logistic Regression coefficients)
    lr_comb = models['Logistic Regression (Baseline)']
    n_struct = X_train_struct.shape[1]
    feature_names = [f"struct_{i}" for i in range(n_struct)] + list(tfidf.get_feature_names_out())
    coefs = lr_comb.coef_[0]
    top_fraud_indices = np.argsort(coefs)[-15:][::-1]
    top_real_indices = np.argsort(coefs)[:15]

    top_fraud_tokens = [(feature_names[i], float(coefs[i])) for i in top_fraud_indices]
    top_real_tokens = [(feature_names[i], float(coefs[i])) for i in top_real_indices]
    print("\nTop 10 Indicative Fraud Features:")
    for feat, weight in top_fraud_tokens[:10]:
        print(f"  {feat:<25}: {weight:+.4f}")

    # Output JSON Metrics
    final_data = {
        'dataset_statistics': {
            'total_samples': n_samples,
            'fraud_count': int(n_fraud),
            'fraud_percentage': float(fraud_pct),
            'features_structured': int(n_struct),
            'features_text_vocab': 10000,
            'train_size': len(X_train_df),
            'val_size': len(X_val_df),
            'test_size': len(X_test_df)
        },
        'ablation_study': ablation_results,
        'model_benchmarks': model_eval,
        'top_fraud_tokens': top_fraud_tokens,
        'top_real_tokens': top_real_tokens
    }
    with open(os.path.join(os.path.dirname(__file__), "metrics.json"), "w") as f:
        json.dump(final_data, f, indent=4)
    print("Saved B1 metrics.json successfully!")

if __name__ == "__main__":
    run_experiment()
