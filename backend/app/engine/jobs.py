import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from uuid import uuid4

from ..services.errors import Problem

LOGGER = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


@dataclass
class Job:
    kind: str
    id: str = field(default_factory=lambda: uuid4().hex)
    status: str = "queued"
    completed: int = 0
    total: int = 0
    message: str = "Queued"
    losses: list[float] = field(default_factory=list)
    error: str | None = None
    result: dict | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    committed: threading.Event = field(default_factory=threading.Event)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled()

    def finalize(self):
        with self.lock:
            self.check()
            self.committed.set()

    def progress(self, completed, total, message, loss=None):
        with self.lock:
            self.completed, self.total, self.message = completed, total, message
            if loss is not None:
                self.losses.append(loss)

    def summary(self):
        with self.lock:
            return {
                "id": self.id, "kind": self.kind, "status": self.status,
                "completed": self.completed, "total": self.total, "message": self.message,
                "losses": self.losses.copy(), "error": self.error, "result": self.result,
            }


class Jobs:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mve")
        self.lock = threading.RLock()
        self.active = None
        self.records = {}

    def require_idle(self):
        if self.active is not None:
            raise Problem("Wait for the current operation to finish or cancel it.", 409)

    def start(self, kind, execute):
        with self.lock:
            self.require_idle()
            if len(self.records) >= 24:
                self.records.pop(next(iter(self.records)))
            job = Job(kind)
            self.records[job.id] = job
            self.active = job
            self.executor.submit(self._execute, job, execute)
            return job

    def get(self, job_id):
        with self.lock:
            if job_id not in self.records:
                raise Problem("Job not found.", 404)
            return self.records[job_id]

    def cancel(self, job_id):
        with self.lock:
            job = self.get(job_id)
            with job.lock:
                if job is not self.active or job.committed.is_set():
                    raise Problem("The job has already finished processing.", 409)
                job.cancelled.set()
                job.message = "Cancellation requested"
                return job

    def _execute(self, job, execute):
        with job.lock:
            job.status, job.message = "running", "Starting"
        status, message, result, error = "completed", "Completed", None, None
        try:
            job.check()
            result = execute(job)
        except Cancelled:
            status, message = "cancelled", "Cancelled"
        except Problem as exc:
            status, message, error = "failed", "Failed", str(exc)
        except Exception:
            LOGGER.exception("Job %s failed", job.kind)
            status, message, error = "failed", "Failed", "The operation failed. See the server logs for details."
        finally:
            with self.lock, job.lock:
                job.status, job.message, job.result, job.error = status, message, result, error
                self.active = None
