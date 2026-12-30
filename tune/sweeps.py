import json
import math
from collections import Counter
from statistics import mean

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from . import queue
from .db import new_id
from .tabular import regularizations


def score(task, expected, predicted):
    if task.endswith("classification"):
        actual, guessed = Counter(expected), Counter(predicted)
        correct = Counter(left for left, right in zip(expected, predicted, strict=True) if left == right)
        return {"accuracy": sum(correct.values()) / len(expected),
                "macro_f1": mean(2 * correct[label] / (actual[label] + guessed[label]) for label in sorted(actual.keys() | guessed.keys()))}
    errors = [abs(a - b) for a, b in zip(expected, predicted, strict=True)]
    return {"mae": mean(errors), "rmse": math.sqrt(mean(error**2 for error in errors))}


def insert_work(tx, parent, kind, index, work):
    tx.execute("""INSERT INTO jobs(id,project_id,dataset_id,dataset_version_id,kind,lane,request,parent_job_id,candidate_index)
                  VALUES (%s,%s,%s,%s,%s,'cpu',%s,%s,%s)""",
               (new_id("job"), parent["project_id"], parent["dataset_id"], parent["dataset_version_id"],
                kind, Jsonb(work), parent["id"], index))


def submit_candidates(tx, parent_id, project_id, dataset_id, version_id, inputs, use_devices):
    parent = {"id": parent_id, "project_id": project_id, "dataset_id": dataset_id, "dataset_version_id": version_id}
    for index, strength in enumerate(regularizations(inputs["task"], inputs["preset"])):
        insert_work(tx, parent, "candidate", index, {**inputs, "strength": strength, "use_devices": use_devices})
    queue.event(tx, parent_id, "queued", "Candidates are ready for separate CPU workers.")


def validation_dataset(store, request):
    entry = next(file for file in request["inputs"] if file["name"] == "dataset.json")
    with store.path(entry["object_key"]).open(encoding="utf-8") as source:
        return json.load(source)


def candidate_result(request, result):
    values = result.get("predictions")
    if not isinstance(values, list) or len(values) != request["dataset"]["splits"]["validation"]:
        raise HTTPException(422, "Expected one prediction for each validation example.")
    labels = request["dataset"]["schema"]["labels"]
    if labels:
        if any(type(value) is not int or not 0 <= value < len(labels) for value in values):
            raise HTTPException(422, "One or more predicted classes are invalid.")
    elif any(type(value) not in (int, float) or not -1e40 <= value <= 1e40 for value in values):
        raise HTTPException(422, "One or more regression predictions are invalid.")
    return {"predictions": values}


def complete_work(tx, job, result, stats):
    request = job["request"]
    if job["kind"] == "candidate":
        checked = candidate_result(request, result)
    else:
        checked = score(request["task"], request["expected"], request["predicted"])
        if (checked.keys() != result.keys() or
                any(type(result[key]) not in (int, float) or not 0 <= result[key] <= 1e41
                    or not math.isclose(value, result[key], rel_tol=1e-8, abs_tol=1e-12)
                    for key, value in checked.items())):
            raise HTTPException(422, "The validation scores did not match the assigned work.")
    tx.execute("UPDATE jobs SET work_result=%s WHERE id=%s", (Jsonb(checked), job["id"]))
    queue.finish(tx, job, None, stats)


def for_scoring(dataset, values):
    expected = [row["target"] for row in dataset["partitions"]["validation"]]
    labels = dataset["schema"]["labels"]
    if labels:
        indexes = {label: index for index, label in enumerate(labels)}
        return [indexes[value] for value in expected], values
    return expected, values


def advance(tx, store):
    parents = tx.execute("""SELECT j.* FROM jobs j JOIN projects p ON p.id=j.project_id
                            WHERE j.status='queued' AND j.request ? 'collecting' AND p.deleted_at IS NULL
                            ORDER BY j.updated_at LIMIT 25 FOR UPDATE OF j SKIP LOCKED""").fetchall()
    for parent in parents:
        children = tx.execute("""SELECT id,kind,candidate_index,request->'strength' AS strength,progress,status,work_result FROM jobs
                                 WHERE parent_job_id=%s ORDER BY candidate_index""", (parent["id"],)).fetchall()
        candidates = [row for row in children if row["kind"] == "candidate"]
        scores = [row for row in children if row["kind"] == "score"]
        if any(row["status"] in {"failed", "canceled"} for row in children):
            reason = "A candidate or its validation could not be completed."
            queue.cancel_children(tx, parent, reason)
            tx.execute("""UPDATE jobs SET status='failed',error=%s,completed_at=clock_timestamp(),
                              updated_at=clock_timestamp() WHERE id=%s""", (reason, parent["id"]))
            queue.event(tx, parent["id"], "failed", reason)
            continue
        request = parent["request"]
        use_devices = request["use_devices"]
        fit_progress = mean(row["progress"] for row in candidates)
        progress = 0.55 * fit_progress + (0.25 * sum(row["progress"] for row in scores) / len(candidates))
        tx.execute("""UPDATE jobs SET progress=%s,updated_at=clock_timestamp() WHERE id=%s""", (progress, parent["id"]))
        if not all(row["status"] == "succeeded" for row in candidates):
            continue
        if use_devices and not scores:
            dataset = validation_dataset(store, request)
            for candidate in candidates:
                values = candidate["work_result"]["predictions"]
                expected, predicted = for_scoring(dataset, values)
                insert_work(tx, parent, "score", candidate["candidate_index"],
                            {"task": request["task"], "inputs": [], "use_devices": True,
                             "expected": expected, "predicted": predicted})
            queue.event(tx, parent["id"], "queued", "Candidate predictions are ready for validation.")
            continue
        if use_devices and not all(row["status"] == "succeeded" for row in scores):
            continue
        if use_devices:
            metrics = [row["work_result"] for row in scores]
        else:
            dataset = validation_dataset(store, request)
            metrics = [score(request["task"], *for_scoring(dataset, row["work_result"]["predictions"])) for row in candidates]
        classification = request["task"].endswith("classification")
        # Match the serial loop's strict improvement rule and preserve preset order for ties.
        winner = max(range(len(candidates)), key=lambda i: metrics[i]["macro_f1"] if classification else -metrics[i]["mae"])
        selection = {"strength": candidates[winner]["strength"], "metrics": metrics[winner]}
        tx.execute("""UPDATE jobs SET request=(request-'collecting') || %s,progress=0.80,ready_at=clock_timestamp()
                      WHERE id=%s""", (Jsonb({"selection": selection}), parent["id"]))
        # The run history needs only attempt states and attribution once scoring is complete.
        tx.execute("""UPDATE jobs SET work_result=NULL,request=request-'expected'-'predicted'
                      WHERE parent_job_id=%s""", (parent["id"],))
        queue.event(tx, parent["id"], "queued", "Validation selected a candidate. A server worker will fit and register the final model.")


def history(tx, parent_id):
    rows = tx.execute("""SELECT j.id,j.candidate_index,j.kind,j.status,j.generation,
                                a.state AS attempt_state,a.generation AS attempt_number,a.error AS attempt_error,
                                coalesce(d.name,a.worker) AS worker
                         FROM jobs j LEFT JOIN attempts a ON a.job_id=j.id
                         LEFT JOIN compute_devices d ON d.id=a.worker AND d.project_id=j.project_id
                         WHERE j.parent_job_id=%s ORDER BY j.candidate_index,j.kind,a.generation""", (parent_id,)).fetchall()
    work = {}
    for row in rows:
        item = work.setdefault(row["id"], {"id": row["id"], "candidate": row["candidate_index"] + 1, "kind": row["kind"],
                                          "status": row["status"], "attempts": []})
        if row["attempt_number"]:
            item["attempts"].append({"number": row["attempt_number"], "state": row["attempt_state"],
                                     "error": row["attempt_error"], "worker": row["worker"]})
    return list(work.values())
