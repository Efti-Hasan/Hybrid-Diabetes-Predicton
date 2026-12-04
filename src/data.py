import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
TOP_FEATURES = ["Glucose", "BMI", "Age", "Pregnancies"]


def load_dataset(csv_path="diabetes.csv"):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]
    return X, y


def replace_zeros(df):
    data = df.copy()
    for col in ZERO_COLS:
        if col in data.columns:
            data[col] = data[col].replace(0, np.nan)
    return data


def get_anova_scores(X_train, y_train):
    selector = SelectKBest(score_func=f_classif, k=4)
    selector.fit(X_train, y_train)
    return dict(zip(X_train.columns, selector.scores_))


def preprocess_fold(X_train, X_test, y_train, features=None, use_smote=True, random_state=42):
    cols = features or TOP_FEATURES
    f_scores = get_anova_scores(X_train, y_train)

    X_tr = replace_zeros(X_train[cols])
    X_te = replace_zeros(X_test[cols])

    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_tr)
    X_te = imputer.transform(X_te)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    if use_smote:
        smote = SMOTE(random_state=random_state)
        X_tr, y_tr = smote.fit_resample(X_tr, y_train)
    else:
        y_tr = np.asarray(y_train)

    info = {
        "imputer": imputer,
        "scaler": scaler,
        "selected_features": cols,
        "f_scores": f_scores,
    }
    return X_tr, np.asarray(y_tr), X_te, info
