import unittest
import numpy as np

from app import app
from src.data import TOP_FEATURES, load_dataset, preprocess_fold, replace_zeros
from src.models import StackedDiabetesModel


class TestDiabetesPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_dataset("diabetes.csv")

    def test_dataset_shape(self):
        self.assertEqual(self.X.shape, (768, 8))
        self.assertEqual(len(self.y), 768)

    def test_zero_replacement_keeps_pregnancies(self):
        sample = self.X.iloc[:20].copy()
        sample.loc[sample.index[0], "Pregnancies"] = 0
        sample.loc[sample.index[0], "Glucose"] = 0
        cleaned = replace_zeros(sample)
        self.assertEqual(cleaned.loc[sample.index[0], "Pregnancies"], 0)
        self.assertTrue(np.isnan(cleaned.loc[sample.index[0], "Glucose"]))

    def test_preprocess_fold_balances_training_only(self):
        X_tr, X_te = self.X.iloc[:600], self.X.iloc[600:]
        y_tr = self.y.iloc[:600]
        X_tr_proc, y_tr_proc, X_te_proc, info = preprocess_fold(X_tr, X_te, y_tr)

        self.assertEqual(X_tr_proc.shape[1], len(TOP_FEATURES))
        self.assertEqual(X_te_proc.shape, (len(X_te), len(TOP_FEATURES)))
        self.assertEqual(info["selected_features"], TOP_FEATURES)
        _, counts = np.unique(y_tr_proc, return_counts=True)
        self.assertEqual(counts[0], counts[1])

    def test_stacked_model_oof(self):
        X_tr, X_te = self.X.iloc[:200], self.X.iloc[200:230]
        y_tr = self.y.iloc[:200]
        X_tr_proc, y_tr_proc, X_te_proc, _ = preprocess_fold(X_tr, X_te, y_tr)

        model = StackedDiabetesModel(random_state=42).fit_oof(X_tr_proc, y_tr_proc, n_splits=3)
        probs = model.predict_proba(X_te_proc)
        preds = model.predict(X_te_proc)

        self.assertEqual(probs.shape, (30, 2))
        self.assertTrue(np.all((probs >= 0) & (probs <= 1)))
        self.assertEqual(preds.shape, (30,))

    def test_web_routes(self):
        client = app.test_client()
        home = client.get("/")
        self.assertEqual(home.status_code, 200)

        ok = client.post(
            "/predict",
            json={"Glucose": 148, "BMI": 33.6, "Age": 50, "Pregnancies": 6},
        )
        self.assertEqual(ok.status_code, 200)
        data = ok.get_json()
        self.assertIn(data["label"], ("Diabetic", "Non-Diabetic"))
        self.assertEqual(len(data["contributions"]), 4)

        bad = client.post("/predict", json={"Glucose": "invalid"})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
