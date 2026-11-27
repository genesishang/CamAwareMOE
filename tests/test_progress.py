import json
import logging

import pytest

from camawaremoe.generation.progress import ConsoleFilter, Progress


class Collect(logging.Handler):
    def __init__(self, console):
        super().__init__()
        self.records = []
        if console:
            self.addFilter(ConsoleFilter())

    def emit(self, record):
        self.records.append(record.getMessage())


@pytest.fixture
def logger():
    log = logging.getLogger(f"test-progress-{id(object())}")
    log.setLevel(logging.INFO)
    log.propagate = False
    file, console = Collect(console=False), Collect(console=True)
    log.addHandler(file)
    log.addHandler(console)
    return log, file, console


@pytest.mark.parametrize("bar_enabled", [True, False])
def test_progress_json_and_log_lines(tmp_path, logger, bar_enabled):
    log, file, console = logger
    p = Progress(10, tmp_path, log, already_done=90, manifest_total=100, log_every=4, enabled=bar_enabled)
    assert json.loads((tmp_path / "progress.json").read_text())["state"] == "running"
    for _ in range(5):
        p.update(2, peak_vram_gb=27.0)
    p.close()

    data = json.loads((tmp_path / "progress.json").read_text())
    assert data["state"] == "finished"
    assert (data["done"], data["total"]) == (10, 10)
    assert (data["manifest_done"], data["manifest_total"]) == (100, 100)
    assert data["peak_vram_gb"] == 27.0

    # The log file always gets progress lines (first update, every 4 images, and the end).
    assert len(file.records) == 3 and "100/100 done" in file.records[-1]
    # The console gets them only when there is no live bar to show progress instead.
    assert len(console.records) == (0 if bar_enabled else 3)


def test_close_records_stopped_state(tmp_path, logger):
    p = Progress(5, tmp_path, logger[0], enabled=False)
    p.update(1)
    p.close("stopped")
    assert json.loads((tmp_path / "progress.json").read_text())["state"] == "stopped"
