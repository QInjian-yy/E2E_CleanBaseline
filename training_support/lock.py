"""Project-local training exclusion, also used by direct Fit and Test commands."""

from contextlib import contextmanager
import os


@contextmanager
def training_lock(project_root):
    path = project_root / ".training.lock"
    inherited = os.environ.get("E2E_BASELINE_LOCK_FD")
    if os.name == "nt":
        import msvcrt

        with path.open("a+b") as handle:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another CleanBaseline session holds {path}") from exc
            yield
        return

    import fcntl

    if inherited is not None:
        # The launcher owns this descriptor across both phases and all queued runs.
        fd = int(inherited)
        if not os.path.samestat(os.fstat(fd), path.stat()):
            raise RuntimeError("Inherited training lock does not match this project")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    else:
        with path.open("a+b") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another CleanBaseline session holds {path}") from exc
            yield
