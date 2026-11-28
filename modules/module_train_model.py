import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
)

def train_classifier():
    dataset_path = os.path.join("outputs", "master_dataset.csv")
    rf_model_path = os.path.join("outputs", "random_forest_model.pkl")
    ensemble_model_path = os.path.join("outputs", "ensemble_model.pkl")
    metrics_json_path = os.path.join("outputs", "model_metrics.json")
    
    # Statistical Plot Paths
    fi_plot_path = os.path.join("outputs", "feature_importance_plot.png")
    roc_plot_path = os.path.join("outputs", "roc_curve_plot.png")
    pr_plot_path = os.path.join("outputs", "precision_recall_plot.png")
    cm_plot_path = os.path.join("outputs", "confusion_matrix_plot.png")
    dist_plot_path = os.path.join("outputs", "biophysical_distributions.png")

    # 1. Dataset Existence Check
    if not os.path.exists(dataset_path):
        print(f"[!] Master dataset not found at {dataset_path}.")
        return

    df = pd.read_csv(dataset_path)

    # 2. Guardrails
    if len(df) < 5 or df['label'].nunique() < 2:
        print("[!] Insufficient samples or missing classes to train model.")
        return

    # Drop non-feature columns
    X = df.drop(columns=["variant_id", "label", "protein_name"], errors="ignore").copy()
    y = df["label"].astype(int).values

    # ---------------------------------------------------------------
    # LEAKAGE FIX
    # Controls (label=0, no junction) have NaN for all junction features.
    # Previously inter_domain_coupling was hardcoded to 0.0 for controls,
    # giving the model a near-perfect structural discriminator (0 = control).
    # Fix: ratio features get neutral value 1.0; inter_domain_coupling and
    # other junction NaNs stay as NaN and are imputed with the COHORT MEDIAN
    # inside the sklearn Pipeline. Controls no longer trivially broadcast 0.
    # ---------------------------------------------------------------
    fill_values = {
        "rmsf_ratio":          1.0,    # 1.0 = no ratio difference (neutral)
        "sasa_ratio":          1.0,
        "max_pocket_vol":      0.0,
        "pocket_persistence":  0.0,
        "plddt_drop":          0.0,
    }
    for col, val in fill_values.items():
        if col in X.columns:
            X[col] = X[col].fillna(val)

    # Remaining non-junction NaNs -> 0; junction features (incl inter_domain_coupling)
    # are left as NaN so the SimpleImputer inside the Pipeline handles them.
    JUNCTION_COLS = [
        "junction_mean_rmsf", "junction_mean_sasa", "junction_mean_rg",
        "junction_mean_plddt", "inter_domain_coupling"
    ]
    non_junction = [c for c in X.columns if c not in JUNCTION_COLS]
    X[non_junction] = X[non_junction].fillna(0.0)

    class_counts = pd.Series(y).value_counts().to_dict()

    # ---------------------------------------------------------------
    # HELD-OUT TEST SET — set aside BEFORE any model fitting.
    # This gives a true generalisation estimate separate from CV.
    # ---------------------------------------------------------------
    if len(df) >= 20:
        X_dev, X_test, y_dev, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42
        )
        has_holdout = True
        print(f"[+] Held-out test set: {len(y_test)} samples "
              f"({int((y_test==1).sum())} drivers / {int((y_test==0).sum())} controls)")
    else:
        X_dev, y_dev = X, y
        X_test, y_test = None, None
        has_holdout = False

    n_splits = min(5, min(pd.Series(y_dev).value_counts().values))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    print(f"\n[+] Training Biophysical Ensemble on {len(X_dev)} dev samples across {X.shape[1]} features...")
    print(f"[+] Class Balance: Benign (0) = {class_counts.get(0, 0)} | Oncogenic (1) = {class_counts.get(1, 0)}")
    print(f"[+] Leakage fix: inter_domain_coupling NaN -> median imputation via Pipeline")

    # 3. Model Optimization: Random Forest (in Pipeline with median imputer)
    rf_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(random_state=42))
    ])
    rf_param_grid = {
        'clf__n_estimators':     [100, 200],
        'clf__max_depth':        [None, 4, 8],
        'clf__min_samples_split':[2, 5],
        'clf__max_features':     ['sqrt', 'log2']
    }
    grid_search = GridSearchCV(
        rf_pipe,
        param_grid=rf_param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1
    )
    grid_search.fit(X_dev, y_dev)
    best_rf_pipe = grid_search.best_estimator_
    best_rf = best_rf_pipe.named_steps["clf"]  # bare RF (for feature importance)

    # 4. Gradient Boosting Classifier (also in Pipeline)
    gb_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
        ))
    ])

    # 5. Soft-Voting Ensemble (Pipelines inside VotingClassifier)
    ensemble = VotingClassifier(
        estimators=[('rf', best_rf_pipe), ('gb', gb_pipe)],
        voting='soft'
    )

    # 6. Stratified K-Fold Cross-Validation Evaluation & ROC Curves (on dev set)
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)

    cv_accs = []
    cv_f1s = []
    cv_precs = []
    cv_recs = []

    y_true_all = []
    y_pred_all = []
    y_prob_all = []

    plt.figure(figsize=(8, 6), dpi=300)

    for i, (train_idx, val_idx) in enumerate(cv.split(X_dev, y_dev)):
        X_train, X_val = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        y_train, y_val = y_dev[train_idx], y_dev[val_idx]

        ensemble.fit(X_train, y_train)
        y_prob = ensemble.predict_proba(X_val)[:, 1]
        y_pred = ensemble.predict(X_val)

        fpr, tpr, _ = roc_curve(y_val, y_prob)
        fold_auc = auc(fpr, tpr)
        aucs.append(fold_auc)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

        plt.plot(fpr, tpr, lw=1.2, alpha=0.5, label=f'Fold {i+1} (AUC = {fold_auc:.3f})')

        cv_accs.append(accuracy_score(y_val, y_pred))
        cv_f1s.append(f1_score(y_val, y_pred, zero_division=0))
        cv_precs.append(precision_score(y_val, y_pred, zero_division=0))
        cv_recs.append(recall_score(y_val, y_pred, zero_division=0))

        y_true_all.extend(y_val)
        y_pred_all.extend(y_pred)
        y_prob_all.extend(y_prob)

    # --- PLOT 1: ROC CURVE ---
    plt.plot([0, 1], [0, 1], linestyle='--', lw=1.5, color='gray', label='Random Guess (AUC = 0.50)')
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc = np.std(aucs)
    plt.plot(mean_fpr, mean_tpr, color='#1f77b4', lw=2.5,
             label=f'Mean Ensemble ROC (AUC = {mean_auc:.3f} $\\pm$ {std_auc:.3f})')

    std_tpr = np.std(tprs, axis=0)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
    plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='#1f77b4', alpha=0.18, label=r'$\pm$ 1 std. dev.')

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold')
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11, fontweight='bold')
    plt.title(f'Stratified {n_splits}-Fold CV ROC (dev set, leakage-corrected)', fontsize=12, fontweight='bold', pad=12)
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(roc_plot_path)
    plt.close()
    print(f"[+] Saved ROC curve to {roc_plot_path}")

    # --- PLOT 2: PRECISION-RECALL CURVE ---
    plt.figure(figsize=(8, 6), dpi=300)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true_all, y_prob_all)
    ap = average_precision_score(y_true_all, y_prob_all)
    plt.plot(recall_curve, precision_curve, color='#2ca02c', lw=2.5, label=f'Ensemble (AP = {ap:.3f})')
    baseline = class_counts.get(1, 0) / len(df)
    plt.axhline(y=baseline, color='gray', linestyle='--', label=f'Baseline ({baseline:.2f})')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel('Recall (Sensitivity)', fontsize=11, fontweight='bold')
    plt.ylabel('Precision (Positive Predictive Value)', fontsize=11, fontweight='bold')
    plt.title('Cross-Validation Precision-Recall Curve', fontsize=12, fontweight='bold', pad=12)
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(pr_plot_path)
    plt.close()
    print(f"[+] Saved Precision-Recall curve to {pr_plot_path}")

    # --- PLOT 3: CONFUSION MATRIX ---
    cm = confusion_matrix(y_true_all, y_pred_all)
    plt.figure(figsize=(6, 5), dpi=300)
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Cross-Validated Confusion Matrix (dev set)', fontsize=12, fontweight='bold', pad=12)
    plt.colorbar()
    tick_marks = np.arange(2)
    classes = ['Benign (0)', 'Oncogenic (1)']
    plt.xticks(tick_marks, classes, fontsize=10)
    plt.yticks(tick_marks, classes, fontsize=10)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = count / cm[i].sum() * 100
            plt.text(j, i, f"{count}\n({pct:.1f}%)",
                     horizontalalignment="center",
                     verticalalignment="center",
                     fontsize=11, fontweight='bold',
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Biological Label', fontsize=11, fontweight='bold')
    plt.xlabel('Predicted Classifier Label', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(cm_plot_path)
    plt.close()
    print(f"[+] Saved Confusion Matrix to {cm_plot_path}")

    # --- PLOT 4: FEATURE IMPORTANCE ---
    # Refit on full dev set for final importances
    ensemble.fit(X_dev, y_dev)
    # Extract RF and GB from their pipelines
    final_rf = ensemble.estimators_[0].named_steps["clf"]
    final_gb = ensemble.estimators_[1].named_steps["clf"]

    combined_importances = (final_rf.feature_importances_ + final_gb.feature_importances_) / 2.0
    fi_series = pd.Series(combined_importances, index=X_dev.columns).sort_values(ascending=True)

    plt.figure(figsize=(9, 6.5), dpi=300)
    bars = plt.barh(fi_series.index, fi_series.values, color='#1f77b4', edgecolor='black', linewidth=0.5)
    plt.xlabel('Combined Ensemble Feature Importance', fontsize=11, fontweight='bold')
    plt.ylabel('Biophysical Metric', fontsize=11, fontweight='bold')
    plt.title('Ensemble Feature Importance (RF + GB, median-imputed)', fontsize=12, fontweight='bold', pad=12)
    plt.grid(axis='x', linestyle='--', alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.004, bar.get_y() + bar.get_height()/2, f"{w:.3f}",
                 va='center', ha='left', fontsize=9, fontweight='bold')

    plt.xlim(0, max(fi_series.values) * 1.15)
    plt.tight_layout()
    plt.savefig(fi_plot_path)
    plt.close()
    print(f"[+] Saved Feature Importance to {fi_plot_path}")

    # --- PLOT 5: BIOPHYSICAL DISTRIBUTIONS ---
    top_4_feats = list(fi_series.sort_values(ascending=False).index[:4])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)
    axes = axes.flatten()

    for ax, feat in zip(axes, top_4_feats):
        data_0 = df[df['label'] == 0][feat].dropna()
        data_1 = df[df['label'] == 1][feat].dropna()

        box = ax.boxplot([data_0, data_1], tick_labels=['Benign (0)', 'Oncogenic (1)'],
                         patch_artist=True, widths=0.5)
        colors = ['#aec7e8', '#ff9896']
        for patch, col in zip(box['boxes'], colors):
            patch.set_facecolor(col)
            patch.set_edgecolor('black')

        ax.set_title(f'{feat} Distribution', fontsize=11, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.suptitle('Biophysical Cohort Comparison (Benign Controls vs Oncogenic Drivers)',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(dist_plot_path)
    plt.close()
    print(f"[+] Saved Biophysical Distribution boxplots to {dist_plot_path}")

    # --- 7. HELD-OUT TEST SET EVALUATION ---
    holdout_metrics = {}
    if has_holdout and X_test is not None:
        y_test_prob = ensemble.predict_proba(X_test)[:, 1]
        y_test_pred = ensemble.predict(X_test)
        ht_fpr, ht_tpr, _ = roc_curve(y_test, y_test_prob)
        holdout_metrics = {
            "holdout_accuracy":  float(accuracy_score(y_test, y_test_pred)),
            "holdout_roc_auc":   float(auc(ht_fpr, ht_tpr)),
            "holdout_f1":        float(f1_score(y_test, y_test_pred, zero_division=0)),
            "holdout_precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
            "holdout_recall":    float(recall_score(y_test, y_test_pred, zero_division=0)),
            "holdout_n":         int(len(y_test)),
        }
        print(f"\n[+] Held-out Test Set Results ({len(y_test)} samples, NEVER seen during training):")
        print(f"    Accuracy   : {holdout_metrics['holdout_accuracy']*100:.2f}%")
        print(f"    ROC-AUC    : {holdout_metrics['holdout_roc_auc']:.4f}")
        print(f"    F1 Score   : {holdout_metrics['holdout_f1']*100:.2f}%")

    # Retrain final ensemble on ALL data for deployment
    ensemble.fit(X, y)

    # --- 8. SAVE MODEL CHECKPOINTS ---
    joblib.dump(ensemble.estimators_[0], rf_model_path)   # full RF pipeline
    joblib.dump(ensemble, ensemble_model_path)
    print(f"[+] Saved model checkpoints to {rf_model_path} and {ensemble_model_path}")

    # --- 9. SAVE METRICS SUMMARY JSON ---
    metrics_data = {
        "accuracy_mean":     float(np.mean(cv_accs)),
        "accuracy_std":      float(np.std(cv_accs)),
        "roc_auc_mean":      float(mean_auc),
        "roc_auc_std":       float(std_auc),
        "f1_mean":           float(np.mean(cv_f1s)),
        "f1_std":            float(np.std(cv_f1s)),
        "precision_mean":    float(np.mean(cv_precs)),
        "recall_mean":       float(np.mean(cv_recs)),
        "average_precision": float(ap),
        "total_samples":     int(len(df)),
        "drivers_count":     int(class_counts.get(1, 0)),
        "controls_count":    int(class_counts.get(0, 0)),
        "best_rf_params":    grid_search.best_params_,
        "top_features":      {k: float(v) for k, v in fi_series.sort_values(ascending=False).items()},
        "leakage_fix":       "inter_domain_coupling NaN->median via Pipeline; held-out 20% test split",
        **holdout_metrics,
    }

    with open(metrics_json_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)
    print(f"[+] Saved model metrics summary to {metrics_json_path}")

    print("\n" + "="*55)
    print(f" MODEL TRAINING COMPLETE")
    print(f" Dev {n_splits}-Fold Accuracy  : {metrics_data['accuracy_mean']*100:.2f}% (+/- {metrics_data['accuracy_std']*100:.2f}%)")
    print(f" Dev {n_splits}-Fold ROC-AUC   : {metrics_data['roc_auc_mean']:.4f} (+/- {metrics_data['roc_auc_std']:.4f})")
    print(f" Dev {n_splits}-Fold F1 Score  : {metrics_data['f1_mean']*100:.2f}%")
    if holdout_metrics:
        print(f" Held-out Test AUC    : {holdout_metrics['holdout_roc_auc']:.4f}  <-- true generalisation")
        print(f" Held-out Test Acc    : {holdout_metrics['holdout_accuracy']*100:.2f}%")
    print("="*55)

if __name__ == "__main__":
    train_classifier()
