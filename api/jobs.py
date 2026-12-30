"""Runs research questions one at a time in the background.

Jobs live in memory, so they are lost when the server stops. One worker is
enough: the specialists share local models and are not safe to run twice
at once.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINISHED = {JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED}


class QueueFull(Exception):
    """Too many questions are already waiting."""


class JobCancelled(Exception):
    """Raised inside a run to stop it between steps."""


class Job:
    def __init__(self, request):
        self.id = uuid4().hex
        self.request = request
        self.status = JobStatus.QUEUED
        self.created_at = datetime.now(timezone.utc)
        self.finished_at = None
        self.progress = []
        self.response = None
        self.cancel_requested = False


class JobRunner:
    def __init__(self, make_supervisor, max_waiting=5, max_kept=50):
        self.make_supervisor = make_supervisor
        self.max_waiting = max_waiting
        self.max_kept = max_kept
        self.jobs = {}
        self.lock = threading.Lock()
        self.supervisor = None
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="research"
        )

    def submit(self, request):
        with self.lock:
            waiting = sum(
                job.status == JobStatus.QUEUED for job in self.jobs.values()
            )
            if waiting >= self.max_waiting:
                raise QueueFull
            self.drop_oldest()
            job = Job(request)
            self.jobs[job.id] = job
        self.worker.submit(self.run, job)
        return job

    def drop_oldest(self):
        """Forget the oldest finished jobs once too many are kept."""
        finished = [
            job.id for job in self.jobs.values() if job.status in FINISHED
        ]
        excess = len(self.jobs) + 1 - self.max_kept
        for job_id in finished[: max(0, excess)]:
            del self.jobs[job_id]

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def cancel(self, job):
        """A queued job stops now. A running one stops after its step."""
        with self.lock:
            if job.status == JobStatus.QUEUED:
                self.finish(job, JobStatus.CANCELLED)
            elif job.status == JobStatus.RUNNING:
                job.cancel_requested = True

    @staticmethod
    def finish(job, status):
        job.status = status
        job.finished_at = datetime.now(timezone.utc)

    def run(self, job):
        with self.lock:
            if job.status != JobStatus.QUEUED:
                return
            job.status = JobStatus.RUNNING

        def on_event(line):
            job.progress.append(line)
            if job.cancel_requested:
                raise JobCancelled

        try:
            if self.supervisor is None:
                self.supervisor = self.make_supervisor()
            response = self.supervisor.research(
                job.request, on_event=on_event
            )
        except JobCancelled:
            status = JobStatus.CANCELLED
        except Exception:
            # The log has the details. The client gets a plain message.
            logger.exception("Research job %s failed", job.id)
            status = JobStatus.FAILED
        else:
            job.response = response
            status = JobStatus.DONE
        with self.lock:
            self.finish(job, status)

    def close(self):
        with self.lock:
            for job in self.jobs.values():
                if job.status == JobStatus.QUEUED:
                    self.finish(job, JobStatus.CANCELLED)
                job.cancel_requested = True
        self.worker.shutdown(wait=False, cancel_futures=True)
