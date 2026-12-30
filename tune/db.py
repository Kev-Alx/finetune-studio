from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row


def new_id(prefix):
    return f"{prefix}_{uuid4().hex}"


class Database:
    def __init__(self, url):
        self.url = url

    @contextmanager
    def transaction(self):
        with psycopg.connect(self.url, row_factory=dict_row, connect_timeout=3,
                             options="-c statement_timeout=10000 -c lock_timeout=5000") as connection:
            yield connection

    def initialize(self):
        with self.transaction() as tx:
            tx.execute("SELECT pg_advisory_xact_lock(681453)")
            tx.execute(Path(__file__).with_name("schema.sql").read_text(), prepare=False)


def audit(tx, actor, action, project=None, subject=None):
    tx.execute("INSERT INTO audit_log(actor,action,project_id,subject) VALUES (%s,%s,%s,%s)",
               (actor, action, project, subject))


def account_lock(tx, owner):
    tx.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (owner,))
