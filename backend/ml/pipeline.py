"""Pipeline construction shared by training, model comparison and tests."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ml.features import add_features


def build_pipeline(estimator) -> Pipeline:
    """Feature engineering + estimator in ONE object, so inference can never drift from training."""
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("model", estimator),
    ])


def make_random_forest(seed: int = 42, n_estimators: int = 300, class_weight: str = "balanced", **params) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, class_weight=class_weight,
                                  random_state=seed, n_jobs=-1, **params)
