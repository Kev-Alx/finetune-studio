import time

from . import queue, sweeps
from .config import ATTEMPT_SECONDS
from psycopg.types.json import Jsonb


def sweep(db, settings, store, collect=False):
    with db.transaction() as tx:
        queue.recover(tx, settings)
    with db.transaction() as tx:
        queue.mark_gpu_draining(tx)
    with db.transaction() as tx:
        sweeps.advance(tx, store)
    if not collect:
        return
    with db.transaction() as tx:
        tx.execute("DELETE FROM compute_devices WHERE token_digest IS NULL AND pair_until<=clock_timestamp()")
        tx.execute("DELETE FROM login_flows WHERE expires_at<=clock_timestamp()")
        tx.execute("DELETE FROM sessions WHERE expires_at<=clock_timestamp()")
        tx.execute("DELETE FROM predictions_in_flight WHERE expires_at<=clock_timestamp()")
        tx.execute("""DELETE FROM prediction_limits l WHERE l.window_start<clock_timestamp()-interval '1 day'
                      AND NOT EXISTS (SELECT 1 FROM predictions_in_flight f WHERE f.actor=l.actor)""")
        abandoned = tx.execute("""SELECT f.job_id,f.generation,f.name,f.object_key FROM attempt_files f
                                  JOIN attempts a ON a.job_id=f.job_id AND a.generation=f.generation
                                  WHERE a.state IN ('failed','canceled','lost')
                                    AND a.ended_at<clock_timestamp()-interval '1 day'
                                  LIMIT 100 FOR UPDATE OF f SKIP LOCKED""").fetchall()
        for row in abandoned:
            store.delete(row["object_key"])
            tx.execute("DELETE FROM attempt_files WHERE job_id=%s AND generation=%s AND name=%s",
                       (row["job_id"], row["generation"], row["name"]))
        drafts = tx.execute("""SELECT d.id FROM datasets d WHERE d.status IN ('draft','invalid')
                               AND d.created_at<clock_timestamp()-interval '2 days'
                               AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.dataset_id=d.id
                                               AND j.status IN ('queued','running'))
                               AND EXISTS (SELECT 1 FROM uploads u WHERE u.dataset_id=d.id)
                               LIMIT 10 FOR UPDATE OF d SKIP LOCKED""").fetchall()
        for row in drafts:
            for file in tx.execute("DELETE FROM uploads WHERE dataset_id=%s RETURNING object_key", (row["id"],)):
                store.delete(file["object_key"])
            tx.execute("""UPDATE datasets SET status='invalid',preview=NULL,config=NULL,error='The upload expired.'
                          WHERE id=%s""", (row["id"],))
        deleted = tx.execute("""SELECT p.id FROM projects p
                                WHERE p.deleted_at<clock_timestamp()-interval '1 minute' AND p.purged_at IS NULL
                                  AND NOT EXISTS (SELECT 1 FROM jobs j JOIN attempts a ON a.job_id=j.id
                                                  WHERE j.project_id=p.id AND a.stopped_at IS NULL
                                                    AND a.started_at+(%s*interval '1 second')>clock_timestamp())
                                  AND NOT EXISTS (SELECT 1 FROM gpu_slot g JOIN jobs j ON j.id=g.job_id WHERE j.project_id=p.id)
                                LIMIT 4 FOR UPDATE OF p SKIP LOCKED""", (ATTEMPT_SECONDS + 120,)).fetchall()
        for row in deleted:
            purge_project(tx, store, row["id"])


def purge_project(tx, store, project_id):
    for row in tx.execute("""SELECT object_key FROM uploads WHERE project_id=%s
                          UNION ALL SELECT f.object_key FROM attempt_files f JOIN jobs j ON j.id=f.job_id
                          WHERE j.project_id=%s""", (project_id, project_id)):
        store.delete(row["object_key"])
    tx.execute("DELETE FROM inference_keys WHERE endpoint_id IN (SELECT id FROM endpoints WHERE project_id=%s)", (project_id,))
    tx.execute("DELETE FROM endpoints WHERE project_id=%s", (project_id,))
    tx.execute("DELETE FROM compute_devices WHERE project_id=%s", (project_id,))
    tx.execute("DELETE FROM model_versions WHERE project_id=%s", (project_id,))
    tx.execute("UPDATE jobs SET dataset_version_id=NULL WHERE project_id=%s", (project_id,))
    tx.execute("DELETE FROM dataset_versions WHERE project_id=%s", (project_id,))
    for table in ("attempt_files", "job_events", "attempts"):
        tx.execute(f"DELETE FROM {table} WHERE job_id IN (SELECT id FROM jobs WHERE project_id=%s)", (project_id,))
    tx.execute("DELETE FROM jobs WHERE project_id=%s", (project_id,))
    tx.execute("DELETE FROM uploads WHERE project_id=%s", (project_id,))
    tx.execute("DELETE FROM datasets WHERE project_id=%s", (project_id,))
    tx.execute("UPDATE projects SET name='Deleted project',purged_at=clock_timestamp() WHERE id=%s", (project_id,))


def orphans(db, store):
    cutoff = time.time() - 86400
    for path in (store.root / ".incoming").iterdir():
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)
    for path in store.root.glob("prj_*/*/**/*"):
        if not path.is_file() or path.stat().st_mtime >= cutoff:
            continue
        key = path.relative_to(store.root).as_posix()
        with db.transaction() as tx:
            row = tx.execute("""SELECT 1 FROM uploads WHERE object_key=%s
                                UNION ALL SELECT 1 FROM attempt_files WHERE object_key=%s
                                UNION ALL SELECT 1 FROM jobs WHERE status IN ('queued','running')
                                    AND request->'inputs' @> %s""", (key, key, Jsonb([{"object_key": key}]))).fetchone()
        if not row:
            store.delete(key)
