import json
import re
from collections import Counter
from statistics import mean


def supervised(task, expected, predicted):
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error

    if task.endswith("classification"):
        return {"accuracy": float(accuracy_score(expected, predicted)),
                "macro_f1": float(f1_score(expected, predicted, average="macro", zero_division=0))}
    return {"mae": float(mean_absolute_error(expected, predicted)), "rmse": float(root_mean_squared_error(expected, predicted))}


def tokens(value):
    return re.findall(r"\w+", value.lower())


def qa_metrics(expected, predicted):
    def normalized(text):
        return [word for word in tokens(text) if word not in {"a", "an", "the"}]

    def f1(left, right):
        overlap = sum((Counter(left) & Counter(right)).values())
        return 2 * overlap / (len(left) + len(right)) if overlap else float(left == right)

    pairs = [(normalized(left), normalized(right)) for left, right in zip(expected, predicted)]
    return {"exact_match": mean(float(left == right) for left, right in pairs),
            "token_f1": mean(f1(left, right) for left, right in pairs)}


def rouge_l(reference, generated):
    expected, predicted = tokens(reference), tokens(generated)
    if not expected or not predicted:
        return 0.0
    previous = [0] * (len(predicted) + 1)
    for word in expected:
        current = [0]
        for i, candidate in enumerate(predicted):
            current.append(previous[i] + 1 if word == candidate else max(current[-1], previous[i + 1]))
        previous = current
    return 2 * previous[-1] / (len(expected) + len(predicted))


def seq_metrics(task, expected, predicted):
    if task == "translation":
        from sacrebleu import corpus_bleu
        return {"sacrebleu": corpus_bleu(predicted, [expected]).score}
    return {"rouge_l": mean(rouge_l(left, right) for left, right in zip(expected, predicted))}


def llm_rubric(reference, response):
    reference_tokens = set(tokens(reference)) - {"a", "an", "the", "to", "of", "and"}
    coverage = len(reference_tokens & set(tokens(response))) / max(len(reference_tokens), 1)
    try:
        expected = json.loads(reference)
    except (ValueError, RecursionError):
        expected = None
    format_matches = bool(response.strip())
    if "\n" not in reference.strip():
        format_matches = format_matches and "\n" not in response.strip()
    if isinstance(expected, (dict, list)):
        try:
            actual = json.loads(response)
            format_matches = type(actual) is type(expected) and (not isinstance(expected, dict) or set(actual) == set(expected))
        except (ValueError, RecursionError):
            format_matches = False
    return {"reference_coverage": coverage, "format_match": float(format_matches)}
