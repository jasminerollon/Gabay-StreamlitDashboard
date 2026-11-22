from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def majority():
    return DummyClassifier(strategy="prior")


def education_only():
    onehot = ColumnTransformer([("educ", OneHotEncoder(handle_unknown="ignore"), ["educ"])])
    return make_pipeline(onehot, LogisticRegression(class_weight="balanced", max_iter=300))


def logreg(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=200))