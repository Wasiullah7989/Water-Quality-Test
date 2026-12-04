import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class WaterQualityFeatureEngineer(BaseEstimator, TransformerMixin):
    feature_groups = {
        "heavy_metals": ["arsenic", "cadmium", "chromium", "lead", "mercury"],
        "chemical": [
            "aluminium",
            "ammonia",
            "chloramine",
            "flouride",
            "nitrates",
            "nitrites",
            "perchlorate",
        ],
        "biological": ["bacteria", "viruses"],
        "toxic_elements": ["arsenic", "cadmium", "lead", "mercury", "uranium"],
    }

    engineered_column_names = {
        "heavy_metals": "heavy_metals_mean",
        "chemical": "chemical_contamination_mean",
        "biological": "biological_contamination_mean",
        "toxic_elements": "toxic_elements_mean",
    }

    def __init__(self, mi_features):
        self.mi_features = mi_features

    def fit(self, X, y=None):
        self._validate_input(X)
        self.feature_names_in_ = list(X.columns)

        self.engineering_stats_ = {}
        for name, columns in self.feature_groups.items():
            medians = X[columns].median()
            filled = X[columns].fillna(medians)
            self.engineering_stats_[name] = {
                "medians": medians,
                "means": filled.mean(),
                "stds": filled.std().replace(0, 1),
            }

        self.count_columns_ = list(
            dict.fromkeys(
                self.feature_groups["heavy_metals"]
                + self.feature_groups["chemical"]
                + self.feature_groups["biological"]
                + ["uranium"]
            )
        )
        self.count_medians_ = X[self.count_columns_].median()
        self.count_thresholds_ = (
            X[self.count_columns_]
            .fillna(self.count_medians_)
            .quantile(0.75)
        )
        return self

    def transform(self, X):
        check_is_fitted(self, "engineering_stats_")
        self._validate_input(X)

        features = X.copy()
        if "ammonia" in features.columns:
            features["ammonia"] = pd.to_numeric(
                features["ammonia"], errors="coerce"
            )

        engineered = pd.DataFrame(index=features.index)
        for name, columns in self.feature_groups.items():
            stats = self.engineering_stats_[name]
            filled = features[columns].fillna(stats["medians"])
            standardized = (filled - stats["means"]) / stats["stds"]
            engineered[self.engineered_column_names[name]] = standardized.mean(
                axis=1
            )

        filled_counts = features[self.count_columns_].fillna(
            self.count_medians_
        )
        engineered["high_relative_contaminant_count"] = (
            filled_counts.gt(self.count_thresholds_).sum(axis=1)
        )
        return pd.concat([features[self.mi_features], engineered], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "engineering_stats_")
        return self.mi_features + list(self.engineered_column_names.values()) + [
            "high_relative_contaminant_count"
        ]

    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected input features as a pandas DataFrame.")
        required = set(self.mi_features)
        for columns in self.feature_groups.values():
            required.update(columns)
        missing = sorted(required.difference(X.columns))
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
