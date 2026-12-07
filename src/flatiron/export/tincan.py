"""TinCan presets and contours (TOML, format 1 each; TinCan's DESIGN.md,
Presets and Contours).

TinCan's bells are RBJ peaking filters, the same as Flatiron's. Presets carry
no preamp (TinCan sets one for everything loaded), so the plan's preamp isn't
written. A filter that's identical in both channels is written once, as LR.

A contour is the relative loudness contour of both ears with its SD, which
TinCan draws under the active presets' combined response.
"""

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from flatiron.export.plan import ExportPlan

FORMAT = 1
MAX_FILTERS = 256
TYPE = {"PK": "bell", "LS": "low_shelf", "HS": "high_shelf"}
# TinCan clamps anything outside these on load.
F_RANGE, GAIN_RANGE, Q_RANGE = (20.0, 20_000.0), (-24.0, 24.0), (0.1, 40.0)


def _home(var: str, linux: str) -> Path:
    """TinCan's rule for its folders: the XDG variable if it's set, else
    ~/Library/Application Support on macOS or the XDG default elsewhere."""
    if v := os.environ.get(var):
        return Path(v)
    return Path.home() / ("Library/Application Support" if sys.platform == "darwin" else linux)


def _data_dir() -> Path:
    return _home("XDG_DATA_HOME", ".local/share") / "tincan"


def state_file() -> Path:
    return _home("XDG_STATE_HOME", ".local/state") / "tincan" / "state.toml"


def presets_dir() -> Path:
    return _data_dir() / "presets"


def contours_dir() -> Path:
    return _data_dir() / "contours"


def save(path: Path, text: str) -> None:
    """Write atomically: TinCan watches its folders and would otherwise see a half-written file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def slug(name: str) -> str:
    """TinCan's file stem for a preset name (tincan-core preset::slug)."""
    out = ""
    for c in name.strip().lower():
        if c.isalnum():
            out += c
        elif not out.endswith("-"):
            out += "-"
    out = out.strip("-")
    return "preset" if not out and name.strip() else out


def _entries(plan: ExportPlan) -> list[tuple[str, object]]:
    left, right = list(plan.channels["L"]), list(plan.channels["R"])
    both = [f for f in left if f in right]
    for f in both:
        left.remove(f)
        right.remove(f)
    return [("LR", f) for f in both] + [("L", f) for f in left] + [("R", f) for f in right]


def write(plan: ExportPlan, name: str) -> str:
    entries = _entries(plan)
    if len(entries) > MAX_FILTERS:
        raise ValueError(f"{len(entries)} filters; TinCan holds {MAX_FILTERS}")
    lines = [f"format = {FORMAT}", f"name = {json.dumps(name, ensure_ascii=False)}"]
    for ch, f in entries:
        for value, (lo, hi), what in ((f.fc, F_RANGE, "frequency"), (f.gain_db, GAIN_RANGE, "gain"),
                                      (f.q, Q_RANGE, "Q")):
            if not lo <= value <= hi:
                raise ValueError(f"A filter's {what} ({value:g}) is outside TinCan's range ({lo:g} to {hi:g}).")
        lines += ["", "[[filter]]", f'type = "{TYPE[f.kind]}"', f'channel = "{ch}"',
                  f"frequency = {round(float(f.fc), 2)!r}", f"gain = {round(float(f.gain_db), 3)!r}",
                  f"q = {round(float(f.q), 4)!r}", "enabled = true"]
    return "\n".join(lines) + "\n"


def _array(values, digits: int) -> str:
    return "[" + ", ".join(repr(round(float(v), digits)) for v in values) + "]"


def write_contour(contour, name: str, profile: str, reference: str, exported: datetime) -> str:
    """contour: export.contour.Contour. profile, reference and the time go in a
    [flatiron] table that TinCan keeps but doesn't read."""
    arrays = [contour.freq, *contour.D.values(), *contour.sd.values()]
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("The contour has values that aren't finite; not writing it.")
    freq = np.round(contour.freq, 2)
    if np.any(np.diff(freq) <= 0):
        raise ValueError("The contour's frequencies aren't strictly increasing at 0.01 Hz.")
    lines = [f"format = {FORMAT}", f"name = {json.dumps(name, ensure_ascii=False)}",
             f"frequency = {_array(freq, 2)}"]
    for key, e in (("left", "L"), ("right", "R")):
        lines.append(f"{key} = {_array(contour.D[e], 3)}")
    for key, e in (("left_sd", "L"), ("right_sd", "R")):
        lines.append(f"{key} = {_array(contour.sd[e], 3)}")
    lines += ["", "[flatiron]", f"profile = {json.dumps(profile, ensure_ascii=False)}",
              f"reference = {json.dumps(reference, ensure_ascii=False)}",
              f"exported = {exported:%Y-%m-%dT%H:%M:%S}"]
    return "\n".join(lines) + "\n"
