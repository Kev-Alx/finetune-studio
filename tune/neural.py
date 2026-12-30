import io

from .catalog import CLASSIFICATION, GENERATIVE, TASKS, TEXT_LIMITS
from .data import text_value
from .images import decode_image

INPUTS = {"llm": ("prompt",), "translation": ("source",), "summarization": ("document",),
          "text-classification": ("text",), "text-regression": ("text",),
          "question-answering": ("context", "question")}
OUTPUT = {"llm": "response", "translation": "translation", "summarization": "summary"}
PREFIX = {"translation": "translate English to German: ", "summarization": "summarize: "}


class MissingBase(RuntimeError):
    pass


def tokenizer_for(path):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError):
        raise MissingBase("The pinned tokenizer is unavailable.") from None


def qa_indices(tokenizer, row):
    encoded = tokenizer(row["question"], row["context"], truncation="only_second", max_length=256,
                        return_offsets_mapping=True)
    offsets = [offset if part == 1 and offset[1] > offset[0] else None
               for part, offset in zip(encoded.sequence_ids(), encoded.pop("offset_mapping"))]
    indices = None
    if "answer_start" in row:
        start, end = row["answer_start"], row["answer_start"] + len(row["answer"])
        first = next((i for i, offset in enumerate(offsets) if offset and offset[0] == start), None)
        last = next((i for i, offset in enumerate(offsets) if offset and offset[1] == end), None)
        if first is not None and last is not None and first <= last < first + 32:
            indices = (first, last)
    return encoded, indices, offsets


def best_span(context, offsets, starts, ends):
    best, start, end = float("-inf"), 0, 0
    for i, offset in enumerate(offsets):
        if not offset:
            continue
        for j in range(i, min(i + 32, len(offsets))):
            if not offsets[j]:
                break
            score = starts[i] + ends[j]
            if score > best:
                best, start, end = score, offset[0], offsets[j][1]
    return {"answer": context[start:end], "start": start, "end": end}


def prompt_ids(tokenizer, prompt, limit):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                       add_generation_prompt=True)
    if len(ids) > limit:
        return ids[: limit - 20] + ids[-20:]
    return ids


def create_model(task, directory, base_root, schema, training=False):
    import torch
    from safetensors.torch import load_file
    from transformers import (AutoModelForCausalLM, AutoModelForQuestionAnswering, AutoModelForSeq2SeqLM,
                              AutoModelForSequenceClassification)

    family = TASKS[task]["family"]
    base_path = base_root / family
    model_path = base_path if training else directory
    if (family == "qwen" or training) and not (base_path / "model.safetensors").is_file():
        raise MissingBase("The pinned model weights are unavailable.")
    hf = {"use_safetensors": True, "local_files_only": True, "trust_remote_code": False}
    if family == "mobilenet":
        from torchvision.models import mobilenet_v3_small

        model = mobilenet_v3_small()
        if training:
            model.load_state_dict(load_file(base_path / "model.safetensors"))
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(schema["labels"]))
        if not training:
            model.load_state_dict(load_file(directory / "model.safetensors"))
        return model, None
    if family == "qwen":
        from peft import LoraConfig, PeftModel, get_peft_model

        tokenizer = tokenizer_for(base_path)
        model = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32, **hf)
        if training:
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                                   target_modules=["q_proj", "v_proj"], lora_dropout=0.05))
        else:
            model = PeftModel.from_pretrained(model, directory, local_files_only=True)
        return model, tokenizer
    tokenizer = tokenizer_for(model_path)
    if family == "t5":
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **hf)
    elif task == "question-answering":
        model = AutoModelForQuestionAnswering.from_pretrained(model_path, **hf)
    else:
        names = schema["labels"]
        kwargs = {}
        if training:
            kwargs = {"num_labels": len(names) or 1, "problem_type": "single_label_classification" if names else "regression"}
        model = AutoModelForSequenceClassification.from_pretrained(model_path, **hf, **kwargs)
    return model, tokenizer


class NeuralModel:
    def __init__(self, task, schema, preset, directory, base_root, training=False, inference_device="cpu"):
        import torch

        self.task, self.family, self.schema, self.preset = task, TASKS[task]["family"], schema, preset
        self.model, self.tokenizer = create_model(task, directory, base_root, schema, training)
        lane = preset["lane"] if training else inference_device
        self.device = torch.device("cuda:0" if lane == "gpu" else "cpu")
        self.model.to(self.device).eval()
        if self.family == "mobilenet":
            from torchvision.transforms import Compose, Normalize, Resize, ToTensor

            self.transform = Compose([Resize((224, 224)), ToTensor(),
                                      Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def save(self, path):
        if self.family == "mobilenet":
            from safetensors.torch import save_file

            save_file({key: value.detach().cpu().contiguous() for key, value in self.model.state_dict().items()},
                      path / "model.safetensors")
        else:
            self.model.save_pretrained(path, safe_serialization=True, max_shard_size="1GB")
            if self.family != "qwen":
                self.tokenizer.save_pretrained(path)

    def batch(self, rows, directory, labels=True):
        import torch

        task, tokenizer, preset = self.task, self.tokenizer, self.preset
        offsets = None
        if task == "llm":
            row = rows[0]
            answer_ids = []
            if labels:
                answer_ids = tokenizer.encode(row["response"], add_special_tokens=False)[:127] + [tokenizer.eos_token_id]
            prefix = prompt_ids(tokenizer, row["prompt"], preset["max_tokens"] - len(answer_ids))
            ids = prefix + answer_ids
            tensors = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
            if labels:
                tensors["labels"] = torch.tensor([[-100] * len(prefix) + answer_ids])
        elif task in PREFIX:
            tensors = tokenizer([PREFIX[task] + row[INPUTS[task][0]] for row in rows], padding=True,
                                truncation=True, max_length=preset["max_tokens"], return_tensors="pt")
            if labels:
                field = "target" if task == "translation" else "summary"
                target_ids = tokenizer(text_target=[row[field] for row in rows], truncation=True, padding=True,
                                       max_length=64, return_tensors="pt")["input_ids"]
                target_ids[target_ids == tokenizer.pad_token_id] = -100
                tensors["labels"] = target_ids
        elif task == "question-answering":
            triples = [qa_indices(tokenizer, row) for row in rows]
            tensors = tokenizer.pad([item[0] for item in triples], padding=True, return_tensors="pt")
            offsets = [item[2] for item in triples]
            if labels:
                tensors["start_positions"] = torch.tensor([item[1][0] for item in triples])
                tensors["end_positions"] = torch.tensor([item[1][1] for item in triples])
        elif task == "image-classification":
            images = []
            for row in rows:
                source = (directory / row["image"]).open("rb") if directory else io.BytesIO(row["image"])
                with source:
                    images.append(self.transform(decode_image(source)))
            tensors = {"images": torch.stack(images)}
            if labels:
                tensors["labels"] = torch.tensor([self.schema["labels"].index(row["label"]) for row in rows])
        else:
            tensors = tokenizer([row["text"] for row in rows], truncation=True, padding=True,
                                max_length=preset["max_tokens"], return_tensors="pt")
            if labels:
                target = [row["target"] for row in rows]
                if task in CLASSIFICATION:
                    target = [self.schema["labels"].index(label) for label in target]
                tensors["labels"] = torch.tensor(target)
        return {key: value.to(self.device) for key, value in tensors.items()}, offsets

    def loss(self, rows, directory):
        import torch

        batch, _ = self.batch(rows, directory)
        if self.family == "mobilenet":
            return torch.nn.functional.cross_entropy(self.model(batch["images"]), batch["labels"])
        return self.model(**batch).loss

    def completion_loss(self, rows):
        import torch

        loss, count = 0.0, 0
        with torch.inference_mode():
            for row in rows:
                batch, _ = self.batch([row], None)
                tokens = int((batch["labels"] != -100).sum().item())
                loss += float(self.model(**batch).loss.item()) * tokens
                count += tokens
        return loss / count

    def outputs(self, rows, directory):
        import torch

        batch, offsets = self.batch(rows, directory, labels=False)
        with torch.inference_mode():
            if self.task in GENERATIVE:
                output = self.model.generate(**batch, max_new_tokens=self.preset["max_new_tokens"], do_sample=False,
                                             num_beams=1, max_time=12, pad_token_id=self.tokenizer.pad_token_id)
                if self.task == "llm":
                    output = output[:, batch["input_ids"].shape[1]:]
                return [{OUTPUT[self.task]: text.strip()} for text in self.tokenizer.batch_decode(output, skip_special_tokens=True)]
            if self.task == "question-answering":
                result = self.model(**batch)
                return [best_span(row["context"], spans, left, right) for row, spans, left, right
                        in zip(rows, offsets, result.start_logits.tolist(), result.end_logits.tolist())]
            scores = self.model(batch["images"]) if self.family == "mobilenet" else self.model(**batch).logits
            if self.task in CLASSIFICATION:
                values, indices = scores.softmax(dim=1).max(dim=1)
                return [{"label": self.schema["labels"][i], "score": float(value)} for i, value in zip(indices.tolist(), values.tolist())]
            return [{"value": float(value)} for value in scores.flatten().tolist()]

    def predict(self, payload):
        if self.task == "image-classification":
            if set(payload) != {"image"} or not isinstance(payload["image"], bytes) or not payload["image"]:
                raise ValueError("Upload a JPEG or PNG image.")
        else:
            fields = INPUTS[self.task]
            if set(payload) != set(fields):
                raise ValueError("Provide these fields: " + ", ".join(fields) + ".")
            try:
                payload = {field: text_value(payload[field], TEXT_LIMITS[field]) for field in fields}
            except ValueError:
                raise ValueError("Text fields must be non-empty and within their length limits.") from None
        return self.outputs([payload], None)[0]
