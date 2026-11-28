"""Progress reporting for long generation runs.

Three outputs, each for a different reader:
- A live tqdm bar on the terminal (only when it is a real terminal, e.g. inside tmux).
  When output is piped or redirected, the bar is off and progress lines are printed
  occasionally instead, so logs don't fill up with partial bar redraws.
- Progress lines in generate.log every `log_every` images, for `tail -f` and a record.
- progress.json, rewritten after every batch, for tools (e.g. the remote terminal UI).
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

# tqdm inserts ", " before {postfix}, so it follows the percentage directly: "42%, 9,850 img/h ..."
BAR_FORMAT = "Generating {bar} {n_fmt}/{total_fmt} {percentage:3.0f}%{postfix}"


class TqdmHandler(logging.Handler):
    """Logging handler that prints above an active tqdm bar instead of breaking it."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record), file=sys.stdout)
        except Exception:
            self.handleError(record)


class Progress:
    def __init__(self, total, out_dir, logger, *, already_done=0, manifest_total=None,
                 log_every=1000, enabled=None):
        """total: images in this run; already_done/manifest_total: the whole manifest."""
        self.total, self.done = total, 0
        self.already_done = already_done
        self.manifest_total = manifest_total if manifest_total is not None else total
        self.log, self.log_every = logger, log_every
        self.next_log = 1
        self.path = Path(out_dir) / "progress.json"
        self.started = time.time()
        self.peak_vram_gb = None
        self.enabled = sys.stderr.isatty() if enabled is None else enabled
        # The bar shows overall progress (incl. images from earlier sessions) so a resumed
        # run reads e.g. 48,000/115,000 rather than restarting from zero.
        self.bar = tqdm(initial=already_done, total=already_done + total, bar_format=BAR_FORMAT,
                        dynamic_ncols=True, smoothing=0.05, disable=not self.enabled)
        self._write("running")

    def stats(self):
        elapsed = max(time.time() - self.started, 1e-9)
        rate = self.done / elapsed * 3600
        eta_h = (self.total - self.done) / rate if rate else None
        return {
            "done": self.done, "total": self.total,
            "manifest_done": self.already_done + self.done, "manifest_total": self.manifest_total,
            "img_per_h": round(rate, 1), "eta_h": round(eta_h, 3) if eta_h is not None else None,
            "elapsed_h": round(elapsed / 3600, 3), "peak_vram_gb": self.peak_vram_gb,
        }

    def update(self, n, peak_vram_gb=None):
        self.done += n
        if peak_vram_gb is not None:
            self.peak_vram_gb = peak_vram_gb
        s = self.stats()
        eta = f"{s['eta_h']:.1f}h" if s["eta_h"] is not None else "?"
        vram = f"  VRAM {self.peak_vram_gb:.1f}GB" if self.peak_vram_gb is not None else ""
        self.bar.set_postfix_str(f"{s['img_per_h']:,.0f} img/h  ETA {eta}{vram}", refresh=False)
        self.bar.update(n)
        self._write("running", s)
        if self.done >= self.next_log or self.done == self.total:
            self.next_log = self.done + self.log_every
            line = (f"{s['manifest_done']}/{s['manifest_total']} done ({self.done}/{self.total} this run)  "
                    f"{s['img_per_h']:.0f} img/h  ETA {eta}{vram}")
            # Into generate.log always; onto the console only when there is no live bar.
            self.log.info(line, extra={"to_console": not self.enabled})

    def close(self, state="finished"):
        self.bar.close()
        self._write(state)

    def _write(self, state, s=None):
        data = {"state": state, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), **(s or self.stats())}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path)


class ConsoleFilter(logging.Filter):
    """Drop records marked to_console=False (progress lines while a bar is showing)."""

    def filter(self, record):
        return getattr(record, "to_console", True)
