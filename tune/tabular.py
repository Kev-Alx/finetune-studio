from collections import Counter
from statistics import mean

from .data import feature_value
from .metrics import supervised

# The pinned serializer reports numpy.dtype for the fitted scaler and encoder.
REVIEWED_TYPES = {"numpy.dtype", "sklearn.compose._column_transformer._RemainderColsList"}


def matrix(rows, features):
    import numpy as np

    names = sorted(features)
    return np.array([[np.nan if features[name] == "numeric" and row.get(name) is None else row.get(name)
                      for name in names] for row in rows], dtype=object)


def pipeline(task, feature_schema, strength, seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    names = sorted(feature_schema)
    numeric = [index for index, name in enumerate(names) if feature_schema[name] == "numeric"]
    categorical = [index for index, name in enumerate(names) if feature_schema[name] == "categorical"]
    columns = []
    if numeric:
        columns.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        columns.append(("categorical", Pipeline([
            ("impute", SimpleImputer(missing_values=None, strategy="constant", fill_value="\u0000missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    model = LogisticRegression(C=strength, random_state=seed, max_iter=400) if task.endswith("classification") else Ridge(alpha=strength)
    return Pipeline([("features", ColumnTransformer(columns)), ("estimator", model)])


def reviewed_artifact(path):
    import skops.io

    types = set(skops.io.get_untrusted_types(file=path))
    if not types <= REVIEWED_TYPES:
        raise ValueError("Unreviewed types in tabular model artifact.")
    return sorted(types)


def regularizations(task, preset):
    trials = preset.get("trials", 3)
    if trials < 3:
        return [1.0]
    candidates = [0.25, 1.0, 4.0] if task.endswith("classification") else [0.1, 1.0, 10.0]
    return [candidates[0] / 10, *candidates, candidates[-1] * 10] if trials == 5 else candidates


def candidate_predictions(task, features, train, validation, strength, seed, labels):
    model = pipeline(task, features, strength, seed)
    model.fit(matrix([row["features"] for row in train], features), [row["target"] for row in train])
    predictions = model.predict(matrix([row["features"] for row in validation], features)).tolist()
    if not labels:
        return predictions
    indexes = {label: index for index, label in enumerate(labels)}
    return [indexes[label] for label in predictions]


def fit(task, dataset, preset, output, progress, selection=None):
    import skops.io

    partitions, schema = dataset["partitions"], dataset["schema"]["features"]
    xs = {key: matrix([row["features"] for row in rows], schema) for key, rows in partitions.items()}
    ys = {key: [row["target"] for row in rows] for key, rows in partitions.items()}
    classification = task.endswith("classification")
    candidates = regularizations(task, preset) if selection is None else [selection["strength"]]
    best_quality, best, best_validation, selected = float("-inf"), None, None, None
    for i, strength in enumerate(candidates):
        model = pipeline(task, schema, strength, preset["seed"])
        model.fit(xs["train"], ys["train"])
        metrics = supervised(task, ys["validation"], model.predict(xs["validation"]))
        quality = metrics["macro_f1"] if classification else -metrics["mae"]
        if quality > best_quality:
            best_quality, best, best_validation, selected = quality, model, metrics, strength
        progress(0.2 + 0.5 * (i + 1) / len(candidates))
    if selection and any(abs(best_validation[key] - value) > 1e-8 * max(1, abs(value))
                         for key, value in selection["metrics"].items()):
        # A paired runner may use a different numerical runtime. Re-evaluate locally on disagreement.
        return fit(task, dataset, preset, output, progress)
    y_test = ys["test"]
    predictions = best.predict(xs["test"]).tolist()
    baseline = Counter(ys["train"]).most_common(1)[0][0] if classification else mean(ys["train"])
    path = output / "pipeline.skops"
    skops.io.dump(best, path)
    reviewed_artifact(path)
    samples = [{"input": row["features"], "reference": row["target"], "prediction": answer, "baseline": baseline}
               for row, answer in zip(partitions["test"][:5], predictions)]
    return {"metrics": supervised(task, y_test, predictions), "validation_metrics": best_validation,
            "baseline": supervised(task, y_test, [baseline] * len(y_test)),
            "baseline_name": "Training-set majority class" if classification else "Training-set mean",
            "samples": samples, "selected_regularization": selected,
            "feature_policy": {"missing_numeric": "training median", "missing_categorical": "reserved category when present during training",
                               "unseen_category": "all-zero categorical block"}}


class TabularModel:
    def __init__(self, task, directory, schema):
        import skops.io

        self.task = task
        self.features = schema["features"]
        path = directory / "pipeline.skops"
        self.model = skops.io.load(path, trusted=reviewed_artifact(path))

    def predict(self, payload):
        if set(payload) != {"features"} or not isinstance(payload["features"], dict) or set(payload["features"]) - self.features.keys():
            raise ValueError("Provide a features object containing known feature names.")
        try:
            for name, value in payload["features"].items():
                if self.features[name] == "numeric" and value is not None and type(value) not in (int, float):
                    raise ValueError()
            row = {name: feature_value(payload["features"].get(name), kind) for name, kind in self.features.items()}
        except (ValueError, OverflowError):
            raise ValueError("Feature values must match the declared numeric or categorical types.") from None
        values = matrix([row], self.features)
        if self.task.endswith("classification"):
            scores = self.model.predict_proba(values)[0]
            i = scores.argmax()
            return {"label": str(self.model.classes_[i]), "score": float(scores[i])}
        return {"value": float(self.model.predict(values)[0])}
