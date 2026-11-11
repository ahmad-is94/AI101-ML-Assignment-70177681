"""
Task A2: Predicting Concrete Compressive Strength
Author: Ahmad Ali (Roll No: 70177681)
Course: AI-101 Introduction to AI, The University of Lahore
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def run_experiment():
    print("=" * 70)
    print("TASK A2: CONCRETE COMPRESSIVE STRENGTH PREDICTION EXPERIMENT")
    print("=" * 70)

    # 1. Load Data
    data_path = os.path.join(os.path.dirname(__file__), "data", "Concrete_Data.csv")
    df = pd.read_csv(data_path)
    
    # Rename columns to clean, standard identifiers
    col_mapping = {
        df.columns[0]: 'cement',
        df.columns[1]: 'slag',
        df.columns[2]: 'fly_ash',
        df.columns[3]: 'water',
        df.columns[4]: 'superplasticizer',
        df.columns[5]: 'coarse_agg',
        df.columns[6]: 'fine_agg',
        df.columns[7]: 'age',
        df.columns[8]: 'strength'
    }
    df = df.rename(columns=col_mapping)
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values count: {df.isnull().sum().sum()}")
    
    # Check duplicates
    n_dupes = df.duplicated().sum()
    print(f"Duplicate rows detected: {n_dupes}")
    # Deduplicate as standard hygiene while keeping first occurrence
    df = df.drop_duplicates().reset_index(drop=True)
    n_samples = len(df)
    print(f"Samples after deduplication: {n_samples}")

    # Summary statistics
    summary_stats = df.describe().T[['mean', 'std', 'min', '50%', 'max']]
    print("\nSummary Statistics:")
    print(summary_stats)

    os.makedirs(os.path.join(os.path.dirname(__file__), "figures"), exist_ok=True)
    fig_dir = os.path.join(os.path.dirname(__file__), "figures")

    # 2. EDA Figure
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (a) Target Distribution
    sns.histplot(df['strength'], kde=True, ax=axes[0], color='#1f77b4', bins=25)
    axes[0].set_title("Concrete Strength Distribution", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Compressive Strength (MPa)")
    axes[0].set_ylabel("Frequency")

    # (b) Strength vs Age (demonstrating non-linear plateau)
    sns.scatterplot(x='age', y='strength', data=df, ax=axes[1], alpha=0.6, color='#2ca02c')
    axes[1].set_title("Strength vs. Age (Curing Days)", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Age (days)")
    axes[1].set_ylabel("Compressive Strength (MPa)")

    # (c) Strength vs Water/Cement Ratio (Abrams' Law)
    w_c = df['water'] / df['cement']
    sns.scatterplot(x=w_c, y=df['strength'], ax=axes[2], alpha=0.6, color='#d62728')
    axes[2].set_title("Strength vs. Water/Cement Ratio", fontsize=12, fontweight='bold')
    axes[2].set_xlabel("Water / Cement Ratio")
    axes[2].set_ylabel("Compressive Strength (MPa)")

    plt.tight_layout()
    eda_fig_path = os.path.join(fig_dir, "eda_concrete.png")
    plt.savefig(eda_fig_path, dpi=300)
    plt.close()
    print(f"Saved EDA figure to {eda_fig_path}")

    # Correlation Matrix
    corr_matrix = df.corr()
    print("\nCorrelation with Compressive Strength:")
    print(corr_matrix['strength'].sort_values(ascending=False))

    # 3. Feature Engineering
    # Adding water/cement ratio and log(age)
    df_fe = df.copy()
    df_fe['w_c_ratio'] = df_fe['water'] / df_fe['cement']
    df_fe['log_age'] = np.log(df_fe['age'])

    raw_features = ['cement', 'slag', 'fly_ash', 'water', 'superplasticizer', 'coarse_agg', 'fine_agg', 'age']
    fe_features = raw_features + ['w_c_ratio', 'log_age']

    # 4. Train / Test Split (80 / 20) with fixed seed = 42
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df[raw_features], df['strength'], test_size=0.20, random_state=42
    )

    X_train_fe, X_test_fe, _, _ = train_test_split(
        df_fe[fe_features], df_fe['strength'], test_size=0.20, random_state=42
    )

    print(f"\nTrain set: {len(X_train_raw)} samples, Test set: {len(X_test_raw)} samples")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # 5. Model Definitions and Hyperparameter Tuning
    results = {}
    best_models = {}

    # (A) Linear Regression Baseline
    pipe_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ])
    # 5-fold CV RMSE
    cv_scores_lr_raw = -cross_val_score(pipe_lr, X_train_raw, y_train, cv=cv, scoring='neg_root_mean_squared_error')
    pipe_lr.fit(X_train_raw, y_train)
    y_pred_lr_raw = pipe_lr.predict(X_test_raw)
    
    cv_scores_lr_fe = -cross_val_score(pipe_lr, X_train_fe, y_train, cv=cv, scoring='neg_root_mean_squared_error')
    pipe_lr.fit(X_train_fe, y_train)
    y_pred_lr_fe = pipe_lr.predict(X_test_fe)

    results['Linear Regression (Raw)'] = {
        'cv_rmse_mean': float(np.mean(cv_scores_lr_raw)),
        'cv_rmse_std': float(np.std(cv_scores_lr_raw)),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_lr_raw))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_lr_raw)),
        'test_r2': float(r2_score(y_test, y_pred_lr_raw))
    }

    results['Linear Regression (FE)'] = {
        'cv_rmse_mean': float(np.mean(cv_scores_lr_fe)),
        'cv_rmse_std': float(np.std(cv_scores_lr_fe)),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_lr_fe))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_lr_fe)),
        'test_r2': float(r2_score(y_test, y_pred_lr_fe))
    }

    # (B) Polynomial + Ridge Regression
    pipe_poly_ridge = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', Ridge())
    ])
    param_grid_ridge = {'ridge__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
    grid_ridge_raw = GridSearchCV(pipe_poly_ridge, param_grid_ridge, cv=cv, scoring='neg_root_mean_squared_error')
    grid_ridge_raw.fit(X_train_raw, y_train)
    y_pred_ridge_raw = grid_ridge_raw.best_estimator_.predict(X_test_raw)

    grid_ridge_fe = GridSearchCV(pipe_poly_ridge, param_grid_ridge, cv=cv, scoring='neg_root_mean_squared_error')
    grid_ridge_fe.fit(X_train_fe, y_train)
    y_pred_ridge_fe = grid_ridge_fe.best_estimator_.predict(X_test_fe)

    results['Poly + Ridge (Raw)'] = {
        'best_params': grid_ridge_raw.best_params_,
        'cv_rmse_mean': float(-grid_ridge_raw.best_score_),
        'cv_rmse_std': float(grid_ridge_raw.cv_results_['std_test_score'][grid_ridge_raw.best_index_]),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_ridge_raw))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_ridge_raw)),
        'test_r2': float(r2_score(y_test, y_pred_ridge_raw))
    }

    results['Poly + Ridge (FE)'] = {
        'best_params': grid_ridge_fe.best_params_,
        'cv_rmse_mean': float(-grid_ridge_fe.best_score_),
        'cv_rmse_std': float(grid_ridge_fe.cv_results_['std_test_score'][grid_ridge_fe.best_index_]),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_ridge_fe))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_ridge_fe)),
        'test_r2': float(r2_score(y_test, y_pred_ridge_fe))
    }

    # (C) Random Forest Regressor
    rf = RandomForestRegressor(random_state=42)
    param_grid_rf = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    grid_rf_raw = GridSearchCV(rf, param_grid_rf, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_rf_raw.fit(X_train_raw, y_train)
    y_pred_rf_raw = grid_rf_raw.best_estimator_.predict(X_test_raw)

    grid_rf_fe = GridSearchCV(rf, param_grid_rf, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_rf_fe.fit(X_train_fe, y_train)
    y_pred_rf_fe = grid_rf_fe.best_estimator_.predict(X_test_fe)

    results['Random Forest (Raw)'] = {
        'best_params': grid_rf_raw.best_params_,
        'cv_rmse_mean': float(-grid_rf_raw.best_score_),
        'cv_rmse_std': float(grid_rf_raw.cv_results_['std_test_score'][grid_rf_raw.best_index_]),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_rf_raw))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_rf_raw)),
        'test_r2': float(r2_score(y_test, y_pred_rf_raw))
    }

    results['Random Forest (FE)'] = {
        'best_params': grid_rf_fe.best_params_,
        'cv_rmse_mean': float(-grid_rf_fe.best_score_),
        'cv_rmse_std': float(grid_rf_fe.cv_results_['std_test_score'][grid_rf_fe.best_index_]),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_rf_fe))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_rf_fe)),
        'test_r2': float(r2_score(y_test, y_pred_rf_fe))
    }

    # (D) Gradient Boosting Regressor
    gb = GradientBoostingRegressor(random_state=42)
    param_grid_gb = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    grid_gb_raw = GridSearchCV(gb, param_grid_gb, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_gb_raw.fit(X_train_raw, y_train)
    y_pred_gb_raw = grid_gb_raw.best_estimator_.predict(X_test_raw)

    grid_gb_fe = GridSearchCV(gb, param_grid_gb, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid_gb_fe.fit(X_train_fe, y_train)
    y_pred_gb_fe = grid_gb_fe.best_estimator_.predict(X_test_fe)

    results['Gradient Boosting (Raw)'] = {
        'best_params': grid_gb_raw.best_params_,
        'cv_rmse_mean': float(-grid_gb_raw.best_score_),
        'cv_rmse_std': float(grid_gb_raw.cv_results_['std_test_score'][grid_gb_raw.best_index_]),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_gb_raw))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_gb_raw)),
        'test_r2': float(r2_score(y_test, y_pred_gb_raw))
    }

    results['Gradient Boosting (FE)'] = {
        'best_params': grid_gb_fe.best_params_,
        'cv_rmse_mean': float(-grid_gb_fe.best_score_),
        'cv_rmse_std': float(grid_gb_fe.cv_results_['std_test_score'][grid_gb_fe.best_index_]),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_gb_fe))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_gb_fe)),
        'test_r2': float(r2_score(y_test, y_pred_gb_fe))
    }

    # (E) MLP Regressor (Neural model recommended in PDF)
    pipe_mlp = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42, early_stopping=True, n_iter_no_change=20))
    ])
    cv_scores_mlp_fe = -cross_val_score(pipe_mlp, X_train_fe, y_train, cv=cv, scoring='neg_root_mean_squared_error')
    pipe_mlp.fit(X_train_fe, y_train)
    y_pred_mlp_fe = pipe_mlp.predict(X_test_fe)

    results['MLP Regressor (FE)'] = {
        'architecture': 'Input(10) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Output(1)',
        'cv_rmse_mean': float(np.mean(cv_scores_mlp_fe)),
        'cv_rmse_std': float(np.std(cv_scores_mlp_fe)),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_mlp_fe))),
        'test_mae': float(mean_absolute_error(y_test, y_pred_mlp_fe)),
        'test_r2': float(r2_score(y_test, y_pred_mlp_fe))
    }

    # Identify best overall model on test set RMSE
    model_preds = {
        'Linear Regression (Baseline)': y_pred_lr_raw,
        'Linear Regression (FE)': y_pred_lr_fe,
        'Poly + Ridge (FE)': y_pred_ridge_fe,
        'Random Forest (FE)': y_pred_rf_fe,
        'Gradient Boosting (FE)': y_pred_gb_fe,
        'MLP Regressor (FE)': y_pred_mlp_fe
    }

    best_model_name = min(['Random Forest (FE)', 'Gradient Boosting (FE)', 'Poly + Ridge (FE)', 'Linear Regression (FE)'],
                          key=lambda m: results[m]['test_rmse'])
    print(f"\nWinning Model: {best_model_name} with Test RMSE: {results[best_model_name]['test_rmse']:.3f} MPa")

    best_pred = model_preds[best_model_name]

    # 6. Generate Key Results Figure (Predicted vs Actual & Residual Plot)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Subplot 1: Predicted vs Actual
    axes[0].scatter(y_test, best_pred, color='#1f77b4', edgecolors='k', alpha=0.7, s=40)
    min_val = min(y_test.min(), best_pred.min()) - 2
    max_val = max(y_test.max(), best_pred.max()) + 2
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal Fit ($y = \\hat{y}$)')
    axes[0].set_title(f"Predicted vs. Actual ({best_model_name})", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Actual Compressive Strength (MPa)")
    axes[0].set_ylabel("Predicted Compressive Strength (MPa)")
    axes[0].set_xlim(min_val, max_val)
    axes[0].set_ylim(min_val, max_val)
    axes[0].legend()

    # Subplot 2: Residual Plot
    residuals = y_test - best_pred
    axes[1].scatter(best_pred, residuals, color='#d62728', edgecolors='k', alpha=0.7, s=40)
    axes[1].axhline(0, color='black', linestyle='--', lw=2)
    axes[1].set_title(f"Residual Plot ({best_model_name})", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Predicted Compressive Strength (MPa)")
    axes[1].set_ylabel("Residual (Actual - Predicted) [MPa]")
    axes[1].axhspan(-5, 5, color='gray', alpha=0.15, label='$\\pm 5$ MPa Error Band')
    axes[1].legend()

    plt.tight_layout()
    result_fig_path = os.path.join(fig_dir, "results_concrete.png")
    plt.savefig(result_fig_path, dpi=300)
    plt.close()
    print(f"Saved results figure to {result_fig_path}")

    # Feature Importance Plot (for best ensemble model)
    best_rf_estimator = grid_rf_fe.best_estimator_
    importances = best_rf_estimator.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(8, 4.5))
    sns.barplot(x=importances[indices], y=[fe_features[i] for i in indices], palette="viridis")
    plt.title("Random Forest Feature Importances (Engineered)", fontsize=12, fontweight='bold')
    plt.xlabel("Gini Relative Importance")
    plt.tight_layout()
    fi_fig_path = os.path.join(fig_dir, "feature_importance_concrete.png")
    plt.savefig(fi_fig_path, dpi=300)
    plt.close()
    print(f"Saved feature importance figure to {fi_fig_path}")

    # Save metrics JSON for direct report injection
    metrics_summary = {
        'dataset_statistics': {
            'samples_total': int(n_samples),
            'features_count': int(len(raw_features)),
            'target_range': f"{df['strength'].min():.2f} - {df['strength'].max():.2f} MPa",
            'target_mean': float(df['strength'].mean()),
            'target_std': float(df['strength'].std()),
            'missing_values_pct': 0.0,
            'train_samples': int(len(X_train_raw)),
            'test_samples': int(len(X_test_raw))
        },
        'results': results,
        'best_model': best_model_name
    }
    with open(os.path.join(os.path.dirname(__file__), "metrics.json"), "w") as f:
        json.dump(metrics_summary, f, indent=4)
    print("Saved metrics.json successfully!")

    print("\n--- TEST SET EVALUATION TABLE ---")
    print(f"{'Model':<30} | {'CV RMSE (MPa)':<16} | {'Test RMSE':<10} | {'Test MAE':<10} | {'Test R2':<10}")
    print("-" * 85)
    for m, d in results.items():
        cv_str = f"{d['cv_rmse_mean']:.3f} +- {d['cv_rmse_std']:.3f}"
        print(f"{m:<30} | {cv_str:<16} | {d['test_rmse']:<10.3f} | {d['test_mae']:<10.3f} | {d['test_r2']:<10.3f}")

if __name__ == "__main__":
    run_experiment()
