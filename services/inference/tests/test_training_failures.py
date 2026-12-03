import errno

import pytest

pytest.importorskip("asyncpg")

from vi_inference import training_worker as worker  # noqa: E402


def failed(returncode, log=""):
    return worker.TrainerFailed(returncode, log)


def wrapped(error):
    try:
        try:
            raise error
        except Exception as exc:
            raise RuntimeError("while preparing the dataset") from exc
    except RuntimeError as outer:
        return outer


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (MemoryError(), worker.OUT_OF_MEMORY),
        (failed(-9), worker.OUT_OF_MEMORY),  # killed by a signal (the kernel OOM killer)
        (failed(137), worker.OUT_OF_MEMORY),
        (
            failed(1, "Traceback ...\ntorch.OutOfMemoryError: CUDA out of memory. Tried to"),
            worker.OUT_OF_MEMORY,
        ),
        (failed(1, "Traceback ...\nMemoryError\n"), worker.OUT_OF_MEMORY),
        (OSError(errno.ENOSPC, "No space left on device"), worker.DISK_FULL),
        (wrapped(OSError(errno.ENOSPC, "No space left on device")), worker.DISK_FULL),
        (failed(1, "OSError: [Errno 28] No space left on device: 'best.zip'"), worker.DISK_FULL),
        (ModuleNotFoundError("No module named 'transformers'"), worker.MISCONFIGURED),
        (wrapped(ImportError("cannot import name 'x'")), worker.MISCONFIGURED),
        (
            failed(1, "Traceback ...\nModuleNotFoundError: No module named 'ultralytics'\n"),
            worker.MISCONFIGURED,
        ),
        (failed(1, "ValueError: RT-DETR returned a non-finite loss"), worker.GENERIC_FAILURE),
        (OSError(errno.EACCES, "Permission denied"), worker.GENERIC_FAILURE),
        (RuntimeError("Detector did not produce a checkpoint"), worker.GENERIC_FAILURE),
    ],
)
def test_failures_are_explained(error, message):
    assert worker.failure_message(error) == message


def test_trainer_failure_keeps_the_log_tail(tmp_path):
    log = tmp_path / "training.log"
    log.write_text("x" * 10_000 + "\nModuleNotFoundError: No module named 'yaml'\n")
    tail = worker.log_tail(log)
    assert len(tail) == 4000 and tail.endswith("No module named 'yaml'\n")
    error = worker.TrainerFailed(1, tail)
    assert "No module named 'yaml'" in str(error)  # logged with the exception
    assert worker.log_tail(tmp_path / "missing.log") == ""
