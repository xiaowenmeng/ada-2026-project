"""Training-only preprocessing shared by model selection and context ablation.

OpenAI Codex assisted with implementation and consolidation.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def fit_feature_preprocessor(train_features, family):
    """Fit the supplied ordered feature subset; callers enforce their whitelist."""
    numerical = [name for name in train_features.columns if name != "area_id"]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if family == "Ridge":
        steps.append(("scale", StandardScaler()))
    transformers = [("numeric", Pipeline(steps), numerical)]
    if "area_id" in train_features.columns:
        transformers.append(
            (
                "area",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant", fill_value="__missing__"
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float64,
                            ),
                        ),
                    ]
                ),
                ["area_id"],
            )
        )
    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)
    transformed = preprocessor.fit_transform(train_features)
    return preprocessor, np.asarray(transformed, dtype=float)
