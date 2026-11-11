"""
Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements
Author: Ahmad Ali (Roll No: 70177681)
Course: AI-101 Introduction to AI, The University of Lahore
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve
)

def run_experiment():
    print("=" * 70)
    print("TASK A1: BREAST CANCER DIAGNOSIS EXPERIMENT")
    print("=" * 70)

    # 1. Load Data
    cancer = load_breast_cancer(as_frame=True)
    df = cancer.frame.copy()
    
    # Note: in sklearn load_breast_cancer, 0 = malignant, 1 = benign.
    # The assignment specifies: malignant = positive class (1), benign = negative class (0).
    # Let's map target so malignant = 1, benign = 0 to strictly follow assignment guidelines!
    df['target'] = 1 - df['target'] # Now 1 = malignant (212), 0 = benign (357)
    
    X = df.drop(columns=['target'])
    y = df['target']

    print(f"Dataset shape: {X.shape}")
    print(f"Malignant (Positive = 1): {y.sum()}, Benign (Negative = 0): {len(y) - y.sum()}")

    fig_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 2. EDA: Class distribution & correlation heatmap
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) Class Distribution
    counts = y.value_counts().rename({0: 'Benign (0)', 1: 'Malignant (1)'})
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], palette=['#2ecc71', '#e74c3c'])
    axes[0].set_title("Class Distribution (Malignant vs. Benign)", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Count")

    # (b) Strongly Correlated Groups (mean radius, perimeter, area)
    corr_subset = df[['mean radius', 'mean perimeter', 'mean area', 'mean compactness', 'mean concavity', 'target']].corr()
    sns.heatmap(corr_subset, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1], cbar=True)
    axes[1].set_title("Correlation Heatmap: Nucleus Size Properties", fontsize=12, fontweight='bold')

    plt.tight_layout()
    eda_fig_path = os.path.join(fig_dir, "eda_breast_cancer.png")
    plt.savefig(eda_fig_path, dpi=300)
    plt.close()
    print(f"Saved EDA figure to {eda_fig_path}")

    # 3. Stratified 80/20 Split with fixed seed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train samples: {len(X_train)} (Malignant: {y_train.sum()}), Test samples: {len(X_test)} (Malignant: {y_test.sum()})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 4. Models and Hyperparameter Tuning
    results = {}

    # (A) Logistic Regression (Baseline)
    pipe_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(random_state=42, max_iter=1000))
    ])
    param_grid_lr = {'model__C': [0.01, 0.1, 1.0, 10.0, 100.0]}
    grid_lr = GridSearchCV(pipe_lr, param_grid_lr, cv=cv, scoring='recall')
    grid_lr.fit(X_train, y_train)
    y_pred_lr = grid_lr.best_estimator_.predict(X_test)
    y_prob_lr = grid_lr.best_estimator_.predict_proba(X_test)[:, 1]

    results['Logistic Regression (Baseline)'] = {
        'best_params': grid_lr.best_params_,
        'cv_recall_mean': float(grid_lr.best_score_),
        'cv_recall_std': float(grid_lr.cv_results_['std_test_score'][grid_lr.best_index_]),
        'accuracy': float(accuracy_score(y_test, y_pred_lr)),
        'precision': float(precision_score(y_test, y_pred_lr)),
        'recall': float(recall_score(y_test, y_pred_lr)),
        'f1': float(f1_score(y_test, y_pred_lr)),
        'roc_auc': float(roc_auc_score(y_test, y_prob_lr)),
        'model_obj': grid_lr.best_estimator_
    }

    # (B) Support Vector Classifier (RBF)
    pipe_svm = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVC(probability=True, random_state=42))
    ])
    param_grid_svm = {'model__C': [0.1, 1.0, 10.0], 'model__gamma': ['scale', 'auto', 0.01, 0.1]}
    grid_svm = GridSearchCV(pipe_svm, param_grid_svm, cv=cv, scoring='recall')
    grid_svm.fit(X_train, y_train)
    y_pred_svm = grid_svm.best_estimator_.predict(X_test)
    y_prob_svm = grid_svm.best_estimator_.predict_proba(X_test)[:, 1]

    results['SVM (RBF Kernel)'] = {
        'best_params': grid_svm.best_params_,
        'cv_recall_mean': float(grid_svm.best_score_),
        'cv_recall_std': float(grid_svm.cv_results_['std_test_score'][grid_svm.best_index_]),
        'accuracy': float(accuracy_score(y_test, y_pred_svm)),
        'precision': float(precision_score(y_test, y_pred_svm)),
        'recall': float(recall_score(y_test, y_pred_svm)),
        'f1': float(f1_score(y_test, y_pred_svm)),
        'roc_auc': float(roc_auc_score(y_test, y_prob_svm)),
        'model_obj': grid_svm.best_estimator_
    }

    # (C) Random Forest Classifier
    rf = RandomForestClassifier(random_state=42)
    param_grid_rf = {'n_estimators': [100, 200], 'max_depth': [5, 10, None], 'min_samples_split': [2, 5]}
    grid_rf = GridSearchCV(rf, param_grid_rf, cv=cv, scoring='recall')
    grid_rf.fit(X_train, y_train)
    y_pred_rf = grid_rf.best_estimator_.predict(X_test)
    y_prob_rf = grid_rf.best_estimator_.predict_proba(X_test)[:, 1]

    results['Random Forest'] = {
        'best_params': grid_rf.best_params_,
        'cv_recall_mean': float(grid_rf.best_score_),
        'cv_recall_std': float(grid_rf.cv_results_['std_test_score'][grid_rf.best_index_]),
        'accuracy': float(accuracy_score(y_test, y_pred_rf)),
        'precision': float(precision_score(y_test, y_pred_rf)),
        'recall': float(recall_score(y_test, y_pred_rf)),
        'f1': float(f1_score(y_test, y_pred_rf)),
        'roc_auc': float(roc_auc_score(y_test, y_prob_rf)),
        'model_obj': grid_rf.best_estimator_
    }

    # Best Model Selection based on Recall and ROC-AUC
    best_name = max(results.keys(), key=lambda k: results[k]['recall'] + results[k]['roc_auc'])
    best_model = results[best_name]['model_obj']
    best_probs = best_model.predict_proba(X_test)[:, 1]
    print(f"\nBest Model: {best_name}")

    # 5. Threshold Study (moving decision threshold until recall >= 0.95)
    precisions, recalls, thresholds = precision_recall_curve(y_test, best_probs)
    # Find lowest threshold where recall >= 0.95
    target_indices = np.where(recalls >= 0.95)[0]
    chosen_idx = target_indices[-1] if len(target_indices) > 0 else 0
    shifted_thresh = thresholds[chosen_idx] if chosen_idx < len(thresholds) else 0.5
    
    shifted_preds = (best_probs >= shifted_thresh).astype(int)
    shifted_recall = recall_score(y_test, shifted_preds)
    shifted_precision = precision_score(y_test, shifted_preds)
    default_precision = results[best_name]['precision']
    precision_cost = default_precision - shifted_precision

    print(f"Default Threshold: 0.50 | Recall: {results[best_name]['recall']:.4f} | Precision: {default_precision:.4f}")
    print(f"Shifted Threshold: {shifted_thresh:.4f} | Recall: {shifted_recall:.4f} | Precision: {shifted_precision:.4f} | Cost: {precision_cost:.4f}")

    # 6. Figures: ROC Curves & Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC Curves
    for m_name, d in results.items():
        fpr, tpr, _ = roc_curve(y_test, d['model_obj'].predict_proba(X_test)[:, 1])
        axes[0].plot(fpr, tpr, lw=2, label=f"{m_name} (AUC = {d['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], 'k--', lw=1.5)
    axes[0].set_title("Test Set ROC Curves", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc='lower right')

    # Confusion Matrix for Best Model (Shifted Threshold)
    cm = confusion_matrix(y_test, shifted_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=axes[1], cbar=False,
                xticklabels=['Pred Benign', 'Pred Malignant'], yticklabels=['True Benign', 'True Malignant'])
    axes[1].set_title(f"Confusion Matrix ({best_name}, Thresh={shifted_thresh:.2f})", fontsize=12, fontweight='bold')

    plt.tight_layout()
    res_fig_path = os.path.join(fig_dir, "results_breast_cancer.png")
    plt.savefig(res_fig_path, dpi=300)
    plt.close()
    print(f"Saved results figure to {res_fig_path}")

    # Save metrics JSON
    metrics = {
        'dataset_statistics': {
            'total_samples': len(df),
            'features': X.shape[1],
            'malignant': int(y.sum()),
            'benign': int(len(y) - y.sum()),
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        },
        'results': {
            k: {kk: vv for kk, vv in v.items() if kk != 'model_obj'} for k, v in results.items()
        },
        'threshold_study': {
            'default_threshold': 0.5,
            'shifted_threshold': float(shifted_thresh),
            'shifted_recall': float(shifted_recall),
            'shifted_precision': float(shifted_precision),
            'precision_cost': float(precision_cost)
        }
    }
    with open(os.path.join(os.path.dirname(__file__), "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    print("Saved A1 metrics.json successfully!")

if __name__ == "__main__":
    run_experiment()
