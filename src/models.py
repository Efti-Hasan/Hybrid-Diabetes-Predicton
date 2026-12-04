import warnings
import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)


def get_base_models(random_state=42, names=None):
    models = {
        "rf": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=random_state),
        "gb": GradientBoostingClassifier(n_estimators=150, learning_rate=0.01, random_state=random_state),
        "svc": SVC(C=1.2, gamma="scale", probability=True, random_state=random_state),
    }
    if names is None:
        return models
    return {k: models[k] for k in names}


def get_meta_model(random_state=42):
    return CatBoostClassifier(
        learning_rate=0.0001,
        max_depth=5,
        iterations=200,
        random_state=random_state,
        verbose=0,
        allow_writing_files=False,
    )


class StackedDiabetesModel:
    def __init__(self, base_names=None, random_state=42):
        self.base_names = base_names or ["rf", "gb", "svc"]
        self.random_state = random_state
        self.base_models = {}
        self.meta_model = None

    def fit_oof(self, X_train, y_train, n_splits=5):
        X_arr = np.asarray(X_train)
        y_arr = np.asarray(y_train)

        learners = get_base_models(self.random_state, self.base_names)
        oof_preds = np.zeros((len(y_arr), len(self.base_names)))

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in skf.split(X_arr, y_arr):
            for j, name in enumerate(self.base_names):
                clf = clone(learners[name])
                clf.fit(X_arr[train_idx], y_arr[train_idx])
                oof_preds[val_idx, j] = clf.predict_proba(X_arr[val_idx])[:, 1]

        self.meta_model = get_meta_model(self.random_state)
        self.meta_model.fit(oof_preds, y_arr)

        self.base_models = {}
        for name in self.base_names:
            clf = clone(learners[name])
            clf.fit(X_arr, y_arr)
            self.base_models[name] = clf

        return self

    def _get_meta_input(self, X):
        X_arr = np.asarray(X)
        preds = [self.base_models[name].predict_proba(X_arr)[:, 1] for name in self.base_names]
        return np.column_stack(preds)

    def predict_proba(self, X):
        return self.meta_model.predict_proba(self._get_meta_input(X))

    def predict(self, X):
        return self.meta_model.predict(self._get_meta_input(X)).astype(int)
