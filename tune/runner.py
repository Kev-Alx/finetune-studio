import argparse
import importlib.metadata
import json
import os
import platform
import resource
import signal
import time
from pathlib import Path

from .catalog import TASKS
from .config import ATTEMPT_SECONDS, GPU_PREDICTION_SECONDS, MAX_ARTIFACT_FILE
from .data import InvalidData, preview, validate
from .neural import MissingBase


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_prediction(args, request):
    import torch

    from .neural import NeuralModel
    from .serving import decode_payload

    signal.alarm(GPU_PREDICTION_SECONDS)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "2")))
    if not torch.cuda.is_available():
        raise MissingBase("CUDA was not available for prediction.")
    model = NeuralModel(request["task"], request["schema"], request["preset"], args.inputs, args.bases,
                        inference_device="gpu")
    try:
        result = model.predict(decode_payload(request["task"], request["payload"]))
    except ValueError:
        write_json(args.output / "result.json", {"invalid_input": True})
    else:
        write_json(args.output / "result.json", {"result": result})


def run(args):
    start = time.monotonic()
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_ARTIFACT_FILE, MAX_ARTIFACT_FILE))
    signal.alarm(ATTEMPT_SECONDS)
    request = json.loads(args.request.read_text())
    task, kind = request["task"], request["kind"]
    family = TASKS[task]["family"]
    next_tick = 0

    def progress(value):
        nonlocal next_tick
        now = time.monotonic()
        if now >= next_tick:
            write_json(args.output / "progress.json", value)
            next_tick = now + 0.4

    gpu_memory = 0
    try:
        progress(0.08)
        if kind == "prediction":
            run_prediction(args, request)
            return
        if kind == "preview":
            result = preview(args.inputs, task)
        elif kind == "validation":
            result = validate(args.inputs, args.output, args.bases, task, request["config"])
        elif kind == "score":
            from .sweeps import score

            result = score(task, request["expected"], request["predicted"])
        elif kind == "candidate":
            from .tabular import candidate_predictions

            dataset = json.loads((args.inputs / "dataset.json").read_text())
            partitions = dataset["partitions"]
            result = {"predictions": candidate_predictions(task, dataset["schema"]["features"], partitions["train"],
                                                           partitions["validation"], request["strength"], request["preset"]["seed"],
                                                           dataset["schema"]["labels"])}
        else:
            dataset = json.loads((args.inputs / "dataset.json").read_text())
            preset = request["preset"]
            if family == "sklearn":
                from .tabular import fit
                result = fit(task, dataset, preset, args.output, progress, request.get("selection"))
                packages = ["scikit-learn", "numpy", "skops"]
            else:
                import torch

                from .training import fit

                torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "2")))
                torch.set_num_interop_threads(1)
                if preset["lane"] == "gpu":
                    if not torch.cuda.is_available():
                        raise MissingBase("CUDA was not available in the selected runner.")
                    torch.cuda.reset_peak_memory_stats()
                result = fit(task, dataset, preset, args.inputs, args.output, args.bases, progress)
                if preset["lane"] == "gpu":
                    gpu_memory = torch.cuda.max_memory_reserved() / 1024**2
                packages = ["torch", "transformers", "safetensors"]
                if family == "qwen":
                    packages.append("peft")
                elif family == "mobilenet":
                    packages.append("torchvision")
                elif task == "translation":
                    packages.append("sacrebleu")
            result.update({"task": task, "runtime": {"python": platform.python_version(),
                           **{name: importlib.metadata.version(name) for name in packages}}})
        stats = {"seconds": time.monotonic() - start, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                 "peak_vram_mib": gpu_memory}
        write_json(args.output / "result.json", {"result": result, "stats": stats})
    except InvalidData as error:
        write_json(args.output / "result.json", {"code": "invalid_data", "detail": str(error)[:1800]})
    except MissingBase:
        write_json(args.output / "result.json", {"code": "missing_base"})
    except (MemoryError, FloatingPointError):
        write_json(args.output / "result.json", {"code": "resource_limit"})
    except Exception as error:
        if "out of memory" in str(error).lower():
            write_json(args.output / "result.json", {"code": "resource_limit"})
        else:
            if os.getenv("TUNE_RUNNER_DEBUG") == "1":
                raise
            write_json(args.output / "result.json", {"code": "transient"})


def main():
    if parent := os.environ.pop("TUNE_SUPERVISOR_PID", None):
        import ctypes

        # Local development runners die when their supervisor dies.
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0 or os.getppid() != int(parent):
            raise SystemExit(1)
    parser = argparse.ArgumentParser()
    for name in ("request", "inputs", "output", "bases"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
