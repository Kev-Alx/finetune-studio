import math
import random
import re
from collections import Counter
from contextlib import nullcontext
from statistics import mean

from .catalog import CLASSIFICATION, TASKS
from .metrics import llm_rubric, qa_metrics, seq_metrics, supervised
from .neural import INPUTS, OUTPUT, PREFIX, NeuralModel


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def target_field(task):
    return {"llm": "response", "summarization": "summary", "question-answering": "answer",
            "image-classification": "label"}.get(task, "target")


def evaluate(trainer, rows, directory, samples=False):
    task = trainer.task
    if task == "llm":
        metrics = {"completion_loss": trainer.completion_loss(rows)}
        rows = rows[:5] if samples else []
    else:
        metrics = {}
    output_field = OUTPUT.get(task, "answer" if task == "question-answering" else "label" if task in CLASSIFICATION else "value")
    options = [answer for group in batches(rows, trainer.preset["batch_size"]) for answer in trainer.outputs(group, directory)]
    expected = [row[target_field(task)] for row in rows]
    predicted = [item[output_field] for item in options]
    rubric = []
    if task == "llm" and samples:
        rubric = [llm_rubric(reference, answer) for reference, answer in zip(expected, predicted)]
        metrics.update({name: mean(score[name] for score in rubric) for name in rubric[0]})
    elif task == "question-answering":
        metrics = qa_metrics(expected, predicted)
    elif task in PREFIX:
        metrics = seq_metrics(task, expected, predicted)
    elif task != "llm":
        metrics = supervised(task, expected, predicted)
    details = []
    if samples:
        for index, (row, output, reference) in enumerate(zip(rows[:5], options, expected)):
            inputs = {key: row[key][:480] for key in INPUTS.get(task, ())}
            if "image" in row:
                inputs = {"image": row["image"][:24] + "…"}
            detail = {"input": inputs, "prediction": output[output_field], "reference": reference}
            if task == "summarization":
                added = set(re.findall(r"\b\d+\b", output["summary"])) - set(re.findall(r"\b\d+\b", row["document"]))
                detail["review"] = {"numbers_absent_from_source": sorted(added)}
            if rubric:
                detail["rubric"] = rubric[index]
            details.append(detail)
    return metrics, details


def fit(task, dataset, preset, directory, output, base_root, progress):
    import torch

    schema, splits = dataset["schema"], dataset["partitions"]
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    seed = preset["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    trainer = NeuralModel(task, schema, preset, output, base_root, training=True)
    majority, baseline_samples = None, []
    if task in CLASSIFICATION or task == "text-regression":
        targets = [row[target_field(task)] for row in train]
        majority = Counter(targets).most_common(1)[0][0] if task in CLASSIFICATION else mean(targets)
        baseline = supervised(task, [row[target_field(task)] for row in test], [majority] * len(test))
        baseline_name = "Training-set majority class" if task in CLASSIFICATION else "Training-set mean"
    elif task != "llm":
        baseline, baseline_samples = evaluate(trainer, test, directory, samples=True)
        baseline_name = "Pretrained model before fine-tuning"
    else:
        baseline_name = "Base Qwen without the LoRA adapter"
    parameters = [param for param in trainer.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=preset["learning_rate"])
    mixed = preset["precision"] == "fp16" and trainer.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    optimizer.zero_grad(set_to_none=True)
    steps = math.ceil(len(train) / preset["batch_size"])
    accumulation = preset["accumulation"]
    best, selected, validation_metrics = float("-inf"), 0, {}
    metric = TASKS[task]["metric"]
    for epoch in range(preset["epochs"]):
        shuffled = list(train)
        rng.shuffle(shuffled)
        trainer.model.train()
        for i, group in enumerate(batches(shuffled, preset["batch_size"])):
            divisor = min(accumulation, steps - i // accumulation * accumulation)
            with torch.autocast(device_type="cuda", dtype=torch.float16) if mixed else nullcontext():
                loss = trainer.loss(group, directory)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Training produced a non-finite loss.")
            scaler.scale(loss / divisor).backward()
            if (i + 1) % accumulation == 0 or i + 1 == steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            progress(0.12 + 0.64 * (epoch * steps + i + 1) / (steps * preset["epochs"]))
        trainer.model.eval()
        scores, _ = evaluate(trainer, validation, directory)
        quality = -scores[metric] if metric in {"mae", "completion_loss"} else scores[metric]
        if quality > best:
            selected, best, validation_metrics = epoch + 1, quality, scores
            trainer.save(output)
    if selected != preset["epochs"]:
        del parameters, optimizer, trainer
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        trainer = NeuralModel(task, schema, preset, output, base_root)
        trainer.model.to("cuda:0" if preset["lane"] == "gpu" else "cpu")
        trainer.device = next(trainer.model.parameters()).device
    progress(0.82)
    if task == "llm":
        with trainer.model.disable_adapter():
            baseline, baseline_samples = evaluate(trainer, test, directory, samples=True)
    metrics, samples = evaluate(trainer, test, directory, samples=True)
    for i, sample in enumerate(samples):
        sample["baseline"] = baseline_samples[i]["prediction"] if i < len(baseline_samples) else majority
    return {"metrics": metrics, "validation_metrics": validation_metrics, "baseline": baseline,
            "baseline_name": baseline_name, "selected_epoch": selected, "samples": samples}
