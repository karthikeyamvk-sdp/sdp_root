import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler


def build_preprocessing_pipeline(metadata: dict, decisions: dict):
    """
    Builds sklearn pipeline based on LLM decisions.
    """

    num_features = metadata.get("numerical_features", [])
    cat_features = metadata.get("categorical_features", [])

    transformers = []
    if num_features:
        num_steps = []

        num_imp = decisions["imputation"]["numerical"]
        if num_imp != "none":
            num_steps.append(
                ("imputer", SimpleImputer(strategy=num_imp))
            )

        scale = decisions["scaling"]

        if scale == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif scale == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))

        transformers.append(
            ("num", Pipeline(num_steps), num_features)
        )
    if cat_features:
        cat_steps = []

        cat_imp = decisions["imputation"]["categorical"]
        if cat_imp != "none":
            cat_steps.append(
                ("imputer", SimpleImputer(strategy=cat_imp))
            )

        enc = decisions["encoding"]["categorical"]

        if enc == "one_hot":
            cat_steps.append(
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            )

        transformers.append(
            ("cat", Pipeline(cat_steps), cat_features)
        )

    return ColumnTransformer(transformers)
