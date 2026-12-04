import lime.lime_tabular
import matplotlib
import numpy as np
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_shap_summary(model, X_background, X_eval, feature_names, output_path):
    bg = shap.kmeans(X_background, min(50, len(X_background)))
    explainer = shap.KernelExplainer(lambda d: model.predict_proba(d)[:, 1], bg)
    shap_values = explainer.shap_values(X_eval[:100], silent=True)

    plt.figure(figsize=(8, 4.5))
    shap.summary_plot(shap_values, X_eval[:100], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return shap_values


def get_patient_shap_values(model, X_background, patient_scaled):
    bg = shap.kmeans(X_background, min(40, len(X_background)))
    explainer = shap.KernelExplainer(lambda d: model.predict_proba(d)[:, 1], bg)
    sample = np.asarray(patient_scaled).reshape(1, -1)
    vals = explainer.shap_values(sample, silent=True)
    return np.asarray(vals).flatten()


def generate_lime_explanation(model, X_train, patient_scaled, feature_names, output_path=None):
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.asarray(X_train),
        feature_names=feature_names,
        class_names=["Non-Diabetic", "Diabetic"],
        mode="classification",
        random_state=42,
    )
    exp = explainer.explain_instance(
        np.asarray(patient_scaled).flatten(),
        model.predict_proba,
        num_features=len(feature_names),
    )

    if output_path is not None:
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(7, 3.8)
        plt.tight_layout()
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(fig)

    return exp.as_list()
