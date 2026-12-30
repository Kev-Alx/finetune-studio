SCHEMA_VERSION = 1
SEED = 42

TASKS = {
    "llm": {
        "name": "LLM Fine-Tuning", "family": "qwen", "model": "Qwen2.5-0.5B-Instruct",
        "description": "Teach a language model to answer in your own style or format.",
        "fields": ["prompt", "response"], "formats": ["jsonl"], "metric": "completion_loss",
        "example": {"prompt": "Write a short greeting for a new customer."},
    },
    "image-classification": {
        "name": "Image Classification", "family": "mobilenet", "model": "MobileNetV3 Small",
        "description": "Assign a label to images using examples you provide.",
        "fields": ["image_id", "label"], "formats": ["jsonl"], "metric": "macro_f1", "example": {},
    },
    "text-classification": {
        "name": "Text Classification", "family": "distilbert", "model": "DistilBERT",
        "description": "Classify feedback, support tickets, or other text.",
        "fields": ["text", "target"], "formats": ["csv", "jsonl"], "metric": "macro_f1",
        "example": {"text": "I was charged twice for my subscription."},
    },
    "question-answering": {
        "name": "Question Answering", "family": "distilbert", "model": "DistilBERT",
        "description": "Find the answer to a question inside a supplied passage.",
        "fields": ["context", "question", "answer", "answer_start"], "formats": ["jsonl"], "metric": "token_f1",
        "example": {"context": "The library opens at nine on weekdays.", "question": "When does the library open?"},
    },
    "translation": {
        "name": "Translation", "family": "t5", "model": "T5 Small",
        "description": "Fine-tune English-to-German translation on paired sentences.",
        "fields": ["source", "target"], "formats": ["csv", "jsonl"], "metric": "sacrebleu",
        "example": {"source": "The next train leaves at noon."},
    },
    "summarization": {
        "name": "Summarization", "family": "t5", "model": "T5 Small",
        "description": "Turn long documents into concise summaries.",
        "fields": ["document", "summary"], "formats": ["csv", "jsonl"], "metric": "rouge_l",
        "example": {"document": "The library extended its hours after a successful pilot. It now closes at 8 pm on weekdays."},
    },
    "text-regression": {
        "name": "Text Regression", "family": "distilbert", "model": "DistilBERT",
        "description": "Predict a numeric value, such as a rating, from text.",
        "fields": ["text", "target"], "formats": ["csv", "jsonl"], "metric": "mae",
        "example": {"text": "Helpful staff and a clean room, but the check-in was slow."},
    },
    "tabular-classification": {
        "name": "Tabular Classification", "family": "sklearn", "model": "Logistic Regression",
        "description": "Predict a category from structured features in a CSV.",
        "fields": ["target"], "formats": ["csv"], "metric": "macro_f1",
        "example": {"features": {"monthly_usage": 28, "plan": "basic"}},
    },
    "tabular-regression": {
        "name": "Tabular Regression", "family": "sklearn", "model": "Ridge Regression",
        "description": "Predict a continuous value from structured features in a CSV.",
        "fields": ["target"], "formats": ["csv"], "metric": "mae",
        "example": {"features": {"distance_km": 8, "zone": "central"}},
    },
}

PINNED_BASES = {
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
    "t5": ("google-t5/t5-small", "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "mobilenet": ("torchvision/mobilenet_v3_small", "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"),
}

PRESETS = {
    "quick": {"name": "Quick", "description": "One pass over a small dataset.", "row_limit": 600, "epochs": 1},
    "standard": {"name": "Standard", "description": "More examples and a longer training budget.", "row_limit": 3000, "epochs": 2},
    "balanced": {"name": "Balanced", "description": "A moderate training budget.", "row_limit": 3000, "epochs": 2, "trials": 3},
    "light": {"name": "Light", "description": "A smaller budget for a faster run.", "row_limit": 600, "epochs": 1, "trials": 1},
    "performance": {"name": "Performance", "description": "A larger budget for training and model selection.", "row_limit": 6000, "epochs": 3, "trials": 5},
}
TASK_PRESETS = ("balanced", "light", "performance")
CLASSIFICATION = {"image-classification", "text-classification", "tabular-classification"}
REGRESSION = {"text-regression", "tabular-regression"}
GENERATIVE = {"llm", "summarization", "translation"}
TEXT_LIMITS = {"prompt": 2400, "response": 1200, "text": 2400, "context": 1500, "question": 200,
               "answer": 200, "source": 1600, "target": 1600, "document": 3000, "summary": 1200,
               "image_id": 180, "label": 80}


def lane_for(task, settings):
    if TASKS[task]["family"] == "sklearn":
        return "cpu"
    if task in settings.gpu_tasks:
        return "gpu"
    return "cpu" if settings.neural_cpu or task in settings.cpu_tasks else None


def inference_devices(task):
    return ["cpu"] if TASKS[task]["family"] == "sklearn" else ["cpu", "gpu"]


def resolved_preset(task, preset, lane, precision):
    is_llm = task == "llm"
    family = TASKS[task]["family"]
    details = {key: value for key, value in PRESETS[preset].items() if key != "trials" or family == "sklearn"}
    return {
        **details, "id": preset, "lane": lane, "seed": SEED,
        "epochs": 1 if is_llm else PRESETS[preset]["epochs"],
        "precision": precision if lane == "gpu" else "fp32",
        "max_tokens": 512 if is_llm else 256,
        "max_new_tokens": 64,
        "batch_size": 1 if is_llm else 4,
        "accumulation": 4 if is_llm else 1,
        "learning_rate": 2e-4 if is_llm else 3e-4 if family == "t5" else 5e-5,
    }


def catalog(settings):
    entries = []
    for key, task in TASKS.items():
        lane = lane_for(key, settings)
        choices = ("quick",) if key == "llm" else TASK_PRESETS
        entries.append({
            "id": key, **task, "schema_version": SCHEMA_VERSION, "lane": lane or "gpu", "available": lane is not None,
            "inference_devices": inference_devices(key), "default_preset": choices[0],
            "presets": [resolved_preset(key, preset, lane or "gpu", settings.gpu_precision) for preset in choices],
        })
    return entries
