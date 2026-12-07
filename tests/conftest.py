import os
from pathlib import Path

# Small matrices: BLAS threading only adds overhead.
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")


def pytest_xdist_auto_num_workers(config):
    """-n auto: one worker per core but one, so the machine stays usable and
    the workers don't contend with everything else (all cores: about 50% slower)."""
    return max(1, (os.cpu_count() or 2) - 1)


# Session files are saved after every answer with an fsync; in throwaway test
# folders that's all cost (about 13 ms a save).
import flatiron.session.store  # noqa: E402

flatiron.session.store.fsync = lambda fd: None


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_browser(monkeypatch):
    """report and compare open their HTML unless -H: never in tests."""
    monkeypatch.setattr("webbrowser.open", lambda *_: None)


@pytest.fixture(autouse=True)
def _private_dirs(tmp_path_factory):
    """No test touches the real data folder or TinCan's: XDG_DATA_HOME and
    XDG_STATE_HOME point at a folder of the test's own, and the data folder
    follows XDG_DATA_HOME on every platform (on macOS it normally ignores it).
    A test can set XDG_DATA_HOME itself to put the data where it wants. A
    MonkeyPatch of its own, so a test's monkeypatch.undo() leaves it in place."""
    base = tmp_path_factory.mktemp("home")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("XDG_DATA_HOME", str(base / "data"))
        mp.setenv("XDG_STATE_HOME", str(base / "state"))
        mp.setattr("flatiron.paths.data_dir", lambda: Path(os.environ.get("XDG_DATA_HOME", base / "data")) / "flatiron")
        yield


@pytest.fixture
def tmp_path(tmp_path):
    """Tests often use tmp_path as a listener's folder (Profile.open(name,
    root=tmp_path)), and listener_of() takes the listener's data folder to be
    two levels up: with pytest's own layout that's the run's base folder,
    shared by every xdist worker, so two tests whose folders got the same name
    raced on one listener.json. One level more makes it the test's own."""
    path = tmp_path / "data" / "listeners" / "default"
    path.mkdir(parents=True)
    return path
