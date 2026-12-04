import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import preprocess_fold
from src.models import StackedDiabetesModel, get_base_models


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def evaluate_single_split(X, y, test_size=0.10, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_tr, y_tr, X_te, info = preprocess_fold(
        X_train, X_test, y_train, use_smote=True, random_state=random_state
    )

    stacked = StackedDiabetesModel(random_state=random_state)
    stacked.fit_oof(X_tr, y_tr, n_splits=5)

    results = {}
    probs = {}

    for name, model in stacked.base_models.items():
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = model.predict(X_te)
        results[name.upper()] = compute_metrics(y_test, y_pred, y_prob)
        probs[name.upper()] = y_prob

    stack_prob = stacked.predict_proba(X_te)[:, 1]
    stack_pred = stacked.predict(X_te)
    results["Stacked (CatBoost)"] = compute_metrics(y_test, stack_pred, stack_prob)
    probs["Stacked (CatBoost)"] = stack_prob

    return {
        "results": results,
        "probs": probs,
        "y_test": np.asarray(y_test),
        "X_train_proc": X_tr,
        "y_train_proc": y_tr,
        "X_test_proc": X_te,
        "model": stacked,
        "artifacts": info,
    }


def evaluate_cross_validation(X, y, n_splits=10, random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    model_names = ["RF", "GB", "SVC", "Stacked (CatBoost)"]
    fold_scores = {m: {k: [] for k in metric_names} for m in model_names}
    total_cm = np.zeros((2, 2), dtype=int)

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        X_tr, y_tr, X_te, _ = preprocess_fold(
            X_train, X_test, y_train, use_smote=True, random_state=random_state + fold_idx
        )

        stacked = StackedDiabetesModel(random_state=random_state)
        stacked.fit_oof(X_tr, y_tr, n_splits=5)

        for name, base_model in stacked.base_models.items():
            prob = base_model.predict_proba(X_te)[:, 1]
            pred = base_model.predict(X_te)
            m = compute_metrics(y_test, pred, prob)
            for k in metric_names:
                fold_scores[name.upper()][k].append(m[k])

        stack_prob = stacked.predict_proba(X_te)[:, 1]
        stack_pred = stacked.predict(X_te)
        stack_m = compute_metrics(y_test, stack_pred, stack_prob)
        for k in metric_names:
            fold_scores["Stacked (CatBoost)"][k].append(stack_m[k])
        total_cm += stack_m["confusion_matrix"]

    summary = {}
    for m in model_names:
        summary[m] = {
            k: {
                "mean": float(np.mean(fold_scores[m][k])),
                "std": float(np.std(fold_scores[m][k])),
            }
            for k in metric_names
        }

    return {
        "summary": summary,
        "fold_scores": fold_scores,
        "confusion_matrix": total_cm,
    }


def run_ablation_study(X, y, n_splits=10, random_state=42):
    configs = [
        ("RF", ["rf"], False),
        ("GB", ["gb"], False),
        ("SVC", ["svc"], False),
        ("RF + GB (CatBoost)", ["rf", "gb"], True),
        ("RF + SVC (CatBoost)", ["rf", "svc"], True),
        ("GB + SVC (CatBoost)", ["gb", "svc"], True),
        ("RF + GB + SVC (CatBoost)", ["rf", "gb", "svc"], True),
    ]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        X_tr, y_tr, X_te, _ = preprocess_fold(
            X_train, X_test, y_train, use_smote=True, random_state=random_state + fold_idx
        )
        folds.append((X_tr, y_tr, X_te, np.asarray(y_test)))

    rows = []
    for label, base_names, use_meta in configs:
        accs, f1s, aucs = [], [], []
        for X_tr, y_tr, X_te, y_te in folds:
            if not use_meta:
                learner = get_base_models(random_state, base_names)[base_names[0]]
                learner.fit(X_tr, y_tr)
                prob = learner.predict_proba(X_te)[:, 1]
                pred = learner.predict(X_te)
            else:
                model = StackedDiabetesModel(base_names=base_names, random_state=random_state)
                model.fit_oof(X_tr, y_tr, n_splits=5)
                prob = model.predict_proba(X_te)[:, 1]
                pred = model.predict(X_te)

            accs.append(accuracy_score(y_te, pred))
            f1s.append(f1_score(y_te, pred, zero_division=0))
            aucs.append(roc_auc_score(y_te, prob))

        rows.append(
            {
                "configuration": label,
                "catboost_meta": "Yes" if use_meta else "No",
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_std": float(np.std(accs)),
                "f1_mean": float(np.mean(f1s)),
                "auc_mean": float(np.mean(aucs)),
            }
        )

    return rows
