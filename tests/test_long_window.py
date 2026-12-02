"""Long-window replay must stay within a bounded amount of memory.

The original implementation stored one N-entry look-back window tuple per
trading day, i.e. O(days * N) objects, so 12000 days at N=500 exhausted a
256 MiB address space twice over. These tests cap the address space with
RLIMIT_AS in a child process and replay the bundled synthetic dataset on
both pages; they fail outright on an O(days * N) implementation (or with a
MemoryError / crash under the cap).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SYNTH = ROOT / "examples" / "synthetic_12000.csv"
ADDRESS_SPACE = 256 * 1024 * 1024


def _run_child(script: str) -> subprocess.CompletedProcess:
    """Run a script in a child process capped at 256 MiB of address space."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".py", delete=False, encoding="utf-8"
    ) as handle:
        handle.write(
            "import resource, sys\n"
            f"resource.setrlimit(resource.RLIMIT_AS, ({ADDRESS_SPACE}, {ADDRESS_SPACE}))\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            + textwrap.dedent(script)
        )
        path = handle.name
    try:
        return subprocess.run(
            [sys.executable, path],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            env=dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(
                    p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p
                ),
                PYTHONDONTWRITEBYTECODE="1",
            ),
        )
    finally:
        os.unlink(path)


@pytest.mark.skipif(not SYNTH.exists(), reason="synthetic dataset missing")
def test_long_window_replay_fits_in_256_mib():
    result = _run_child(
        """
        import time
        from app.core import (
            build_dataset_from_csv, replay, divergence_count,
            STREAM_DECISION, STREAM_FINAL,
        )
        text = open("examples/synthetic_12000.csv", encoding="utf-8").read()
        ds = build_dataset_from_csv(text)
        assert len(ds.days) == 12000, len(ds.days)
        t = time.time()
        left = replay(ds, 500, STREAM_DECISION)
        right = replay(ds, 500, STREAM_FINAL)
        assert len(left.days) == len(right.days) == 12000
        assert divergence_count(left, right) > 0
        first = [d for d in left.days if not d.carried][0]
        assert first.average is not None
        # The lazy window detail on the first divergence must be cheap too.
        i = next(i for i, (a, b) in enumerate(zip(left.days, right.days)) if a.position != b.position)
        detail = left.days[i].window
        assert len(detail) == 500
        print("OK", round(time.time() - t, 2))
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


@pytest.mark.skipif(not SYNTH.exists(), reason="synthetic dataset missing")
def test_both_pages_render_under_256_mib():
    result = _run_child(
        """
        import re
        from fastapi.testclient import TestClient
        from app.core import build_dataset_from_csv
        from app.store import store
        from app.web import app

        text = open("examples/synthetic_12000.csv", encoding="utf-8").read()
        ds = build_dataset_from_csv(text)
        store.clear()
        session = store.create(ds, name="synthetic_12000.csv")
        client = TestClient(app)

        for path, needle in [
            ("/session/%s/replay?window=500&page=1" % session.id, "首次仓位分歧"),
            ("/session/%s/replay?window=500&jump=601" % session.id, "#601"),
            ("/session/%s/replay?window=500&page=120" % session.id, "#12000"),
            ("/session/%s/divergence?window=500" % session.id, "回看窗口"),
        ]:
            response = client.get(path)
            assert response.status_code == 200, (path, response.status_code)
            assert needle in response.text, (path, needle)
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_concurrent_pages_stay_under_256_mib():
    """FastAPI must not fan page replays out over 40 default-size threads."""
    result = _run_child(
        """
        import os, re, resource, sys, threading, time, urllib.request
        import concurrent.futures

        import uvicorn
        from app.core import build_dataset_from_csv
        from app.store import store
        from app.web import app

        ds = build_dataset_from_csv(
            open("examples/synthetic_12000.csv", encoding="utf-8").read()
        )
        session = store.create(ds, name="synthetic_12000.csv")
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=8199, workers=1, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        while not server.started:
            time.sleep(0.05)
        base = "http://127.0.0.1:8199"

        def status():
            raw = open("/proc/self/status").read()
            return (
                int(re.search(r"VmPeak:\\s+(\\d+)", raw).group(1)) / 1024,
                int(re.search(r"Threads:\\s+(\\d+)", raw).group(1)),
            )

        def hit(_):
            try:
                url = base + "/session/" + session.id + "/divergence?window=500"
                with urllib.request.urlopen(url, timeout=60) as resp:
                    return resp.status
            except Exception:
                return "error"

        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            statuses = list(pool.map(hit, range(12)))
        peak, threads = status()
        assert all(code == 200 for code in statuses), statuses
        assert threads <= 10, threads
        assert peak < 256, peak
        print("OK", round(peak, 1), threads)
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_window_detail_is_lazy_and_bounded_by_days_plus_n():
    """Per-day results must not carry an eager O(N) window tuple around."""
    from dataclasses import fields

    from app.core import DayResult, build_dataset_from_csv, replay, STREAM_DECISION

    if not SYNTH.exists():
        pytest.skip("synthetic dataset missing")
    # ``window`` is a computed property: DayResult stores only small
    # back-references (dataset, stream, window size, index).
    assert "window" not in {f.name for f in fields(DayResult)}
    ds = build_dataset_from_csv(SYNTH.read_text(encoding="utf-8"))
    result = replay(ds, 500, STREAM_DECISION)
    assert result.days[0].window == ()
    assert len(result.days[600].window) == 500
    assert len(result.days[600].missing_dates) <= 501
