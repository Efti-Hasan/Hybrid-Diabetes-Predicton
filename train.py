from pathlib import Path
import joblib
import matplotlib
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_dataset, replace_zeros
from src.evaluate import evaluate_cross_validation, evaluate_single_split, run_ablation_study
from src.explain import generate_lime_explanation, generate_shap_summary
from src.models import StackedDiabetesModel


def plot_confusion_matrix(cm, title, output_path):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Diabetic", "Diabetic"],
        yticklabels=["Non-Diabetic", "Diabetic"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_roc_curves(y_test, probs_dict, results_dict, output_path):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for name, y_prob in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = results_dict[name]["roc_auc"]
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Stratified 90/10 Split)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def save_model_bundle(X, y, selected_features, output_path):
    X_sel = replace_zeros(X[selected_features])
    medians = X_sel.median().to_dict()
    X_imp = X_sel.fillna(medians)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_scaled, y)

    model = StackedDiabetesModel(random_state=42)
    model.fit_oof(X_res, y_res, n_splits=5)

    bundle = {
        "model": model,
        "selected_features": selected_features,
        "medians": medians,
        "scaler": scaler,
        "background": X_scaled,
    }
    joblib.dump(bundle, output_path)


def main():
    out_dir = Path("outputs")
    art_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    art_dir.mkdir(exist_ok=True)

    X, y = load_dataset("diabetes.csv")
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Classes: {y.value_counts().to_dict()}\n")

    split_res = evaluate_single_split(X, y, test_size=0.10, random_state=42)
    f_scores = split_res["artifacts"]["f_scores"]
    selected_features = split_res["artifacts"]["selected_features"]

    print("ANOVA F-scores:")
    for feat, score in sorted(f_scores.items(), key=lambda x: x[1], reverse=True):
        mark = "*" if feat in selected_features else " "
        print(f"  {mark} {feat:<26} {score:.2f}")
    print(f"Selected features: {selected_features}\n")

    print("90/10 Stratified Split:")
    for name, m in split_res["results"].items():
        print(
            f"  {name:<20} Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} "
            f"| Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | AUC: {m['roc_auc']:.4f}"
        )

    plot_roc_curves(
        split_res["y_test"],
        split_res["probs"],
        split_res["results"],
        out_dir / "roc_curves.png",
    )

    print("\n10-Fold Stratified CV (mean +/- std):")
    cv_res = evaluate_cross_validation(X, y, n_splits=10, random_state=42)
    for name, metrics in cv_res["summary"].items():
        print(
            f"  {name:<20} "
            f"Acc: {metrics['accuracy']['mean']:.4f} +/- {metrics['accuracy']['std']:.4f} | "
            f"Prec: {metrics['precision']['mean']:.4f} +/- {metrics['precision']['std']:.4f} | "
            f"Rec: {metrics['recall']['mean']:.4f} +/- {metrics['recall']['std']:.4f} | "
            f"F1: {metrics['f1']['mean']:.4f} +/- {metrics['f1']['std']:.4f} | "
            f"AUC: {metrics['roc_auc']['mean']:.4f} +/- {metrics['roc_auc']['std']:.4f}"
        )

    plot_confusion_matrix(
        cv_res["confusion_matrix"],
        "Confusion Matrix (10-Fold CV)",
        out_dir / "confusion_matrix.png",
    )

    print("\nAblation study (10-Fold CV):")
    ablation = run_ablation_study(X, y, n_splits=10, random_state=42)
    ablation_df = pd.DataFrame(ablation)
    ablation_df.to_csv(out_dir / "ablation_results.csv", index=False)
    print(ablation_df.to_string(index=False))

    print("\nGenerating SHAP and LIME plots...")
    generate_shap_summary(
        split_res["model"],
        split_res["X_train_proc"],
        split_res["X_test_proc"],
        selected_features,
        out_dir / "shap_summary.png",
    )
    generate_lime_explanation(
        split_res["model"],
        split_res["X_train_proc"],
        split_res["X_test_proc"][0],
        selected_features,
        out_dir / "lime_example.png",
    )

    save_model_bundle(X, y, selected_features, art_dir / "diabetes_bundle.joblib")
    print("Done.")


if __name__ == "__main__":
    main()
