from fastapi import HTTPException
from psycopg.types.json import Jsonb

from .config import MAX_ACCOUNT_STORAGE, MAX_ARTIFACT, MAX_ATTEMPTS, MAX_JOBS, MAX_PROJECT_STORAGE
from .db import audit, new_id

FINAL = {"succeeded", "failed", "canceled"}


def event(tx, job_id, state, message):
    tx.execute("INSERT INTO job_events(job_id,state,message) VALUES (%s,%s,%s)", (job_id, state, message))


def reserve_job(tx, owner):
    count = tx.execute("""SELECT count(*) AS count FROM jobs j JOIN projects p ON p.id=j.project_id
                          WHERE p.owner=%s AND j.parent_job_id IS NULL AND j.status IN ('queued','running')""", (owner,)).fetchone()["count"]
    if count >= MAX_JOBS:
        raise HTTPException(429, "Your account has reached its outstanding job limit.")


def reserve_storage(tx, owner, project_id, additional):
    totals = tx.execute("""WITH objects AS (
                              SELECT project_id,size FROM uploads
                              UNION ALL
                              SELECT j.project_id,f.size FROM attempt_files f JOIN jobs j ON j.id=f.job_id
                          )
                          SELECT coalesce(sum(o.size) FILTER (WHERE o.project_id=%s),0) AS project,
                                 coalesce(sum(o.size),0) AS account
                          FROM objects o JOIN projects p ON p.id=o.project_id WHERE p.owner=%s""",
                        (project_id, owner)).fetchone()
    if totals["project"] + additional > MAX_PROJECT_STORAGE or totals["account"] + additional > MAX_ACCOUNT_STORAGE:
        raise HTTPException(413, "The project or account storage limit has been reached.")


def submit(tx, project, dataset, kind, lane, request, version=None, idem=None, fingerprint=None):
    reserve_job(tx, project["owner"])
    job_id = new_id("job")
    tx.execute("""INSERT INTO jobs(id,project_id,dataset_id,dataset_version_id,kind,lane,request,
                                   idempotency_key,request_hash) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
               (job_id, project["id"], dataset, version, kind, lane, Jsonb(request), idem, fingerprint))
    event(tx, job_id, "queued", f"Waiting for a {lane.upper()} worker.")
    audit(tx, project["owner"], f"{kind}.submitted", project["id"], job_id)
    return job_id


def claim(tx, settings, lane, worker, device=None):
    if lane == "gpu":
        slot = tx.execute("SELECT * FROM gpu_slot WHERE id=0 FOR UPDATE").fetchone()
        if slot["state"] != "ready":
            return None
    else:
        tx.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", (worker,))
        current = tx.execute("""SELECT 1 FROM jobs WHERE worker=%s AND lane='cpu' AND status='running'
                              AND lease_until>clock_timestamp() LIMIT 1""", (worker,)).fetchone()
        if current:
            return None
    params = [lane]
    if device:
        kind = "score" if device["kind"] == "browser" else "candidate"
        scope = """AND j.project_id=%s AND j.kind=%s AND (j.request->>'use_devices')::boolean
                   AND j.generation=0"""
        params.extend((device["project_id"], kind))
    else:
        scope = """AND (j.kind NOT IN ('candidate','score') OR j.generation>0
                    OR NOT (j.request->>'use_devices')::boolean
                    OR (j.kind='candidate' AND mod(j.candidate_index, 2)=0)
                    OR j.ready_at <= clock_timestamp()-interval '10 seconds'
                    OR NOT EXISTS (SELECT 1 FROM compute_devices d WHERE d.project_id=j.project_id
                                   AND d.kind=CASE WHEN j.kind='score' THEN 'browser' ELSE 'laptop' END
                                   AND d.revoked_at IS NULL AND d.token_until>clock_timestamp()
                                   AND d.last_seen_at>clock_timestamp()-interval '10 seconds'))"""
    job = tx.execute(f"""SELECT j.* FROM jobs j JOIN projects p ON p.id=j.project_id
                         WHERE j.status='queued' AND j.lane=%s AND j.ready_at <= clock_timestamp()
                           AND p.deleted_at IS NULL AND NOT (j.request ? 'collecting') {scope}
                         ORDER BY j.ready_at,j.created_at,j.candidate_index
                         LIMIT 1 FOR UPDATE OF j SKIP LOCKED""", params).fetchone()
    if not job:
        return None
    generation = job["generation"] + 1
    container = f"tune-{lane}-{job['id']}-{generation}"
    tx.execute("""UPDATE jobs SET status='running',generation=%s,worker=%s,
                       lease_until=clock_timestamp()+(%s*interval '1 second'),updated_at=clock_timestamp(),
                       error=NULL,progress=CASE WHEN request ? 'selection' THEN 0.80 ELSE 0 END WHERE id=%s""", (generation, worker, settings.lease_seconds, job["id"]))
    tx.execute("INSERT INTO attempts(job_id,generation,worker,state,container_id) VALUES (%s,%s,%s,'running',%s)",
               (job["id"], generation, worker, container))
    if lane == "gpu":
        tx.execute("""UPDATE gpu_slot SET state='running',job_id=%s,generation=%s,container_id=%s,
                       reason='GPU attempt in progress',updated_at=clock_timestamp() WHERE id=0""",
                   (job["id"], generation, container))
    event(tx, job["id"], "running", f"Attempt {generation} started on {lane.upper()}.")
    return {**job["request"], "job_id": job["id"], "generation": generation, "kind": job["kind"],
            "lane": lane, "container_id": container, "lease_seconds": settings.lease_seconds}


def active(tx, job_id, lane, worker, generation, allow_success=False):
    job = tx.execute("""SELECT *,lease_until>clock_timestamp() AS live FROM jobs WHERE id=%s FOR UPDATE""",
                     (job_id,)).fetchone()
    if not job or job["lane"] != lane:
        raise HTTPException(404, "Attempt not found.")
    same = job["worker"] == worker and job["generation"] == generation
    if same and allow_success and job["status"] == "succeeded":
        return job
    if not (same and job["live"] and job["status"] == "running"):
        raise HTTPException(409, "The attempt no longer holds the lease.")
    return job


def renew(tx, job, seconds, progress):
    result = tx.execute("""UPDATE jobs SET lease_until=clock_timestamp()+(%s*interval '1 second'),
                            progress=greatest(progress,%s),updated_at=clock_timestamp()
                            WHERE id=%s AND lease_until>clock_timestamp()""", (seconds, progress, job["id"]))
    if result.rowcount != 1:
        raise HTTPException(409, "The attempt no longer holds the lease.")


def fail(tx, job, retry, reason, retry_delay, attempt_state="failed", stopped=True):
    can_retry = retry and job["generation"] < MAX_ATTEMPTS
    state = "queued" if can_retry else "failed"
    tx.execute("""UPDATE attempts SET state=%s,error=%s,ended_at=clock_timestamp(),
                   stopped_at=CASE WHEN %s THEN clock_timestamp() ELSE stopped_at END
                   WHERE job_id=%s AND generation=%s""",
               (attempt_state, reason, stopped, job["id"], job["generation"]))
    delay = retry_delay * 2 ** (job["generation"] - 1)
    tx.execute("""UPDATE jobs SET status=%s,error=%s,worker=NULL,lease_until=NULL,progress=0,
                   updated_at=clock_timestamp(),ready_at=clock_timestamp()+(%s*interval '1 second'),
                   completed_at=CASE WHEN %s THEN NULL ELSE clock_timestamp() END WHERE id=%s""",
               (state, reason, delay, can_retry, job["id"]))
    if not can_retry:
        dataset_failure(tx, job, reason)
    event(tx, job["id"], state, f"{reason} Retrying in {delay}s." if can_retry else reason)


def dataset_failure(tx, job, reason):
    if job["kind"] == "validation":
        tx.execute("UPDATE datasets SET status='invalid',error=%s WHERE validation_job_id=%s", (reason, job["id"]))
    if job["kind"] == "preview":
        tx.execute("UPDATE datasets SET error=%s WHERE preview_job_id=%s AND status='draft'", (reason, job["id"]))


def recover(tx, settings):
    expired = tx.execute("""SELECT * FROM jobs WHERE status='running' AND lease_until<=clock_timestamp()
                            ORDER BY lease_until LIMIT 50 FOR UPDATE SKIP LOCKED""").fetchall()
    for job in expired:
        fail(tx, job, True, "Worker lease expired.", settings.retry_delay, attempt_state="lost", stopped=False)


def mark_gpu_draining(tx):
    slot = tx.execute("SELECT job_id,generation FROM gpu_slot WHERE id=0 AND state='running' FOR UPDATE SKIP LOCKED").fetchone()
    if slot:
        job = tx.execute("SELECT status,generation FROM jobs WHERE id=%s", (slot["job_id"],)).fetchone()
        if not job or job["status"] != "running" or job["generation"] != slot["generation"]:
            tx.execute("""UPDATE gpu_slot SET state='draining',reason='Waiting for the previous workload to release the GPU',
                          updated_at=clock_timestamp() WHERE id=0""")


def cancel_children(tx, job, reason):
    if "collecting" not in job["request"]:
        return
    for child in tx.execute("""SELECT * FROM jobs WHERE parent_job_id=%s AND status IN ('queued','running')
                               ORDER BY id FOR UPDATE""", (job["id"],)).fetchall():
        cancel(tx, child, reason)
    tx.execute("""UPDATE jobs SET work_result=NULL,request=request-'expected'-'predicted'
                  WHERE parent_job_id=%s""", (job["id"],))


def cancel(tx, job, reason="Canceled by the project owner.", actor=None):
    if job["status"] in FINAL:
        return job["status"]
    cancel_children(tx, job, reason)
    tx.execute("""UPDATE jobs SET status='canceled',lease_until=NULL,error=%s,
                   updated_at=clock_timestamp(),completed_at=clock_timestamp() WHERE id=%s""", (reason, job["id"]))
    if job["status"] == "running":
        tx.execute("""UPDATE attempts SET state='canceled',error=%s,ended_at=clock_timestamp()
                       WHERE job_id=%s AND generation=%s""", (reason, job["id"], job["generation"]))
    dataset_failure(tx, job, reason)
    event(tx, job["id"], "canceled", reason)
    if actor:
        audit(tx, actor, "job.canceled", job["project_id"], job["id"])
    return "canceled"


def finish(tx, job, version_id, stats):
    result = tx.execute("""UPDATE jobs SET status='succeeded',progress=1,result_id=%s,lease_until=NULL,
                            completed_at=clock_timestamp(),updated_at=clock_timestamp()
                            WHERE id=%s AND lease_until>clock_timestamp()""", (version_id, job["id"]))
    if result.rowcount != 1:
        raise HTTPException(409, "The attempt no longer holds the lease.")
    tx.execute("""UPDATE attempts SET state='succeeded',ended_at=clock_timestamp(),
                   stopped_at=clock_timestamp(),stats=%s WHERE job_id=%s AND generation=%s""",
               (Jsonb(stats), job["id"], job["generation"]))
    message = {"training": "Model version registered.", "candidate": "Candidate fitted.",
               "score": "Validation score verified."}.get(job["kind"], "Dataset checks completed.")
    event(tx, job["id"], "succeeded", message)
    audit(tx, job["worker"], f"{job['kind']}.succeeded", job["project_id"], version_id or job["id"])


def staged_files(tx, job):
    return tx.execute("""SELECT name,object_key,size,digest FROM attempt_files
                        WHERE job_id=%s AND generation=%s ORDER BY name""",
                      (job["id"], job["generation"])).fetchall()


def ensure_attempt_capacity(tx, job, additional):
    size = tx.execute("SELECT coalesce(sum(size),0) AS size FROM attempt_files WHERE job_id=%s AND generation=%s",
                      (job["id"], job["generation"])).fetchone()["size"]
    if size + additional > MAX_ARTIFACT:
        raise HTTPException(413, "The attempt exceeded its artifact budget.")
