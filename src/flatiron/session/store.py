"""Listeners, profiles and session files on disk (DESIGN.md, "Data on disk").

listeners/<listener>/listener.json
listeners/<listener>/profiles/<slug>/profile.json
listeners/<listener>/profiles/<slug>/sessions/<timestamp>.json   every trial, written after each one
listeners/<listener>/profiles/<slug>/cache/                      perceptual fits, the last HTML report
listeners/<listener>/cache/                                      the listener's noise, consensus results
"""

import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from flatiron import EARS
from flatiron.audio.limiter import DEFAULT_LEVEL_DB
from flatiron.audio.stimulus import POINT, StimulusSpec, stimulus_key
from flatiron.model.grid import MEASURE_HI, MEASURE_LO
from flatiron.model.probit import Trials
from flatiron import paths

FORMAT_VERSION = 1
fsync = os.fsync  # the tests swap in a no-op: their files are throwaway
RESERVED = ("none",)  # profile names the CLI uses as keywords
KINDS = ("headphone", "iem", "speaker")


LISTENER_ENV = "FLATIRON_LISTENER"  # the listener an unprefixed profile name belongs to
DEFAULT_LISTENER = "default"


def slugify(label: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    if not s:
        raise ValueError(f"can't make a profile name from {label!r}")
    return s


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    """Atomic write: a crash mid-save never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        fsync(f.fileno())
    os.replace(tmp, path)


def is_cross(t) -> bool:
    """A cross-ear trial (DESIGN.md, "Cross-ear trials"): its ear is "LR" or
    "RL", the ear of A then the ear of B. Anything that selects trials by ear
    leaves these out."""
    return len(t.ear) == 2


@dataclass
class TrialRecord:
    ear: str  # "L" or "R"; a cross-ear trial: "LR" or "RL" (A's ear, then B's)
    f_a: float
    f_b: float
    delta_a: float
    delta_b: float
    a_first: bool
    rove_db: float
    catch: bool
    response: str  # "first" or "second": which interval the listener chose
    a_louder: bool
    rt_ms: float  # from the end of B in the first presentation; negative = answered during it
    replays: int = 0
    fast: bool = False
    eq_gain_a: float = 0.0  # known EQ gain in effect at f_a / f_b (active + preview)
    eq_gain_b: float = 0.0
    t: float = 0.0  # seconds since session start
    rt_last_ms: float | None = None  # from the end of B in the latest replay
    level_dbfs: float | None = None  # presentation level for this trial (None: the session's)
    undone: bool = False  # withdrawn by the listener; kept on file, left out of fits
    retake: bool = False  # answer given after undoing the previous one for this trial
    peeked: bool = False  # answered with the debug readout (frequencies and levels) showing

    @property
    def offset(self) -> float:
        return self.delta_a - self.delta_b + self.eq_gain_a - self.eq_gain_b


@dataclass
class Session:
    profile: str
    id: str
    started: str
    device: dict = field(default_factory=dict)
    sample_rate: int = 48_000
    eq_context: dict = field(default_factory=lambda: {"note": "none", "apo": None})
    stimulus: dict = field(default_factory=dict)
    level_dbfs: float = DEFAULT_LEVEL_DB
    gap_s: float = 0.3
    seed: int = 0
    scheduler: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)  # ear -> list of Hz, at the end of the session
    channel_checks: list = field(default_factory=list)
    level_changes: list = field(default_factory=list)  # {after_trial, from, to, at}
    preview: dict | None = None  # verify sessions: the correction applied to every burst (PreviewEQ JSON)
    sweep_marks: dict = field(default_factory=dict)  # ear -> list of {freq, kind}
    sweep_eq: str | None = None  # fit hash of the correction applied during the sweep (it can be toggled)
    tone_marks: list = field(default_factory=list)  # tone-generator marks this session's grid was refined around
    measured: list | None = None  # [lo, hi] Hz trials were drawn from (None: before the setting existed)
    # Speaker blocks: {open_ear, channel, position: {label, azimuth, elevation}, plugged, block}
    speaker: dict | None = None
    trials: list[TrialRecord] = field(default_factory=list)
    ended: str | None = None
    merged_from: str | None = None  # label of the profile it was merged in from (`profiles merge`)
    version: int = FORMAT_VERSION

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Session":
        d = dict(d)
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported session format {d.get('version')}")
        d["trials"] = [TrialRecord(**t) for t in d.get("trials", [])]
        return cls(**d)

    def cross_trials(self) -> list[TrialRecord]:
        """The session's cross-ear trials (not undone). No fit uses them yet."""
        return [t for t in self.trials if is_cross(t) and not t.undone]

    def trials_for(self, ear: str) -> Trials:
        ts = [t for t in self.trials if t.ear == ear and not t.undone]
        key = stimulus_key(StimulusSpec(**self.stimulus)) if self.stimulus else POINT
        return Trials([t.f_a for t in ts], [t.f_b for t in ts], [t.offset for t in ts],
                      [t.a_louder for t in ts], [1.0 if t.a_first else -1.0 for t in ts], [key] * len(ts))


# -- threshold sessions (DESIGN.md, "Threshold sessions") ----------------------

THRESHOLD_TASK = "2ifc-neither"  # the only one: two intervals, or "neither" (DESIGN.md, "Threshold sessions")
THRESHOLD_KINDS = ("signal", "probe", "startup")


@dataclass
class ThresholdRecord:
    ear: str
    freq: float
    level_dbfs: float  # the burst's RMS level
    kind: str  # signal, probe (well above threshold), startup (the start-up run)
    response: str  # "first", "second" or "neither"
    positive: bool  # chose the burst's interval
    interval: int = 1  # the interval the burst was in (1 or 2)
    rt_ms: float = 0.0  # from the end of the (last) interval in the first presentation
    rt_last_ms: float | None = None
    replays: int = 0
    fast: bool = False
    t: float = 0.0
    undone: bool = False
    retake: bool = False
    peeked: bool = False  # answered with the debug readout showing
    # Known EQ gain at the burst (dB, over its band, any preamp included), on
    # top of level_dbfs: what reached the headphones was level_dbfs + eq_gain.
    eq_gain: float = 0.0


@dataclass
class ThresholdSession:
    profile: str
    id: str
    started: str
    task: str = THRESHOLD_TASK
    device: dict = field(default_factory=dict)
    sample_rate: int = 48_000
    stimulus: dict = field(default_factory=dict)
    comfort_dbfs: float = DEFAULT_LEVEL_DB  # the listening level (channel check; the start-up run starts below it)
    gap_s: float = 0.3
    seed: int = 0
    system_volume: str | None = None  # as `wpctl` reported it (or macOS, in its form), when it could
    grid: list = field(default_factory=list)
    measured: list | None = None  # the profile's measured range, [lo, hi] Hz: where trials were drawn
    eq_context: dict = field(default_factory=dict)  # an EQ known to have been on, as for trial sessions
    channel_checks: list = field(default_factory=list)
    trials: list[ThresholdRecord] = field(default_factory=list)
    ended: str | None = None
    merged_from: str | None = None
    version: int = FORMAT_VERSION

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "ThresholdSession":
        d = dict(d)
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported threshold session format {d.get('version')}")
        if d.get("task", THRESHOLD_TASK) != THRESHOLD_TASK:
            raise ValueError(f"a {d['task']!r} threshold session: only {THRESHOLD_TASK} is supported now")
        d["trials"] = [ThresholdRecord(**t) for t in d.get("trials", [])]
        return cls(**d)

    def stimulus_key(self) -> str:
        return stimulus_key(StimulusSpec(**self.stimulus)) if self.stimulus else POINT

    def live(self) -> list[ThresholdRecord]:
        return [t for t in self.trials if not t.undone]


# -- listeners (DESIGN.md, "Listeners") ----------------------------------------

# -- centring sessions (DESIGN.md, "Centring sessions") ------------------------


@dataclass
class CentringRecord:
    freq: float
    ild_db: float  # left minus right (dB): left at +ild/2, right at −ild/2 around the burst's level
    level_dbfs: float  # the burst's level before the split (listening level, rove and matching)
    rove_db: float
    response: str  # "left" or "right": where the image sounded, against the centre
    rt_ms: float = 0.0  # from the end of the burst in the first presentation
    rt_last_ms: float | None = None
    replays: int = 0
    fast: bool = False
    t: float = 0.0
    undone: bool = False
    retake: bool = False
    peeked: bool = False
    eq_gain_l: float = 0.0  # known EQ gain at the burst in each ear (dB, over its band)
    eq_gain_r: float = 0.0

    @property
    def left(self) -> bool:
        return self.response == "left"

    @property
    def ild(self) -> float:
        """The level difference that reached the ears, known EQ included."""
        return self.ild_db + self.eq_gain_l - self.eq_gain_r


@dataclass
class CentringSession:
    profile: str
    id: str
    started: str
    device: dict = field(default_factory=dict)
    sample_rate: int = 48_000
    stimulus: dict = field(default_factory=dict)
    level_dbfs: float = DEFAULT_LEVEL_DB
    seed: int = 0
    measured: list | None = None
    match: bool = True
    channel_checks: list = field(default_factory=list)
    trials: list[CentringRecord] = field(default_factory=list)
    ended: str | None = None
    eq_context: dict = field(default_factory=dict)
    merged_from: str | None = None
    version: int = FORMAT_VERSION

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "CentringSession":
        d = dict(d)
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported centring session format {d.get('version')}")
        d["trials"] = [CentringRecord(**t) for t in d.get("trials", [])]
        return cls(**d)

    def stimulus_key(self) -> str:
        return stimulus_key(StimulusSpec(**self.stimulus)) if self.stimulus else POINT

    def live(self) -> list[CentringRecord]:
        return [t for t in self.trials if not t.undone]


class AmbiguousListener(ValueError):
    pass


class Listener:
    """One person: their profiles, caches and noise, in a folder of their own.
    `root` is what a profile's fits treat as their data folder."""

    def __init__(self, slug: str, data: Path | None = None):
        self.slug = slug
        self.data = data or paths.data_dir()
        self.root = self.data / "listeners" / slug

    @property
    def path(self) -> Path:
        return self.root / "listener.json"

    @property
    def label(self) -> str:
        return json.loads(self.path.read_text()).get("label", self.slug) if self.path.exists() else self.slug

    def ensure(self) -> "Listener":
        if not self.path.exists():
            write_json(self.path, {"label": self.slug if self.slug != DEFAULT_LISTENER else "Default",
                                   "slug": self.slug, "created": now_iso(), "version": FORMAT_VERSION})
        return self

    @classmethod
    def all(cls, data: Path | None = None) -> list["Listener"]:
        migrate(data)
        base = (data or paths.data_dir()) / "listeners"
        if not base.is_dir():
            return []
        return [cls(d.name, data) for d in sorted(base.iterdir()) if d.is_dir() and not d.name.startswith(".")]

    @classmethod
    def find(cls, name: str, data: Path | None = None) -> "Listener | None":
        for x in cls.all(data):
            if name in (x.slug, x.label) or slugify(name) == x.slug:
                return x
        return None

    @classmethod
    def create(cls, label: str, data: Path | None = None) -> "Listener":
        x = cls(slugify(label), data)
        if x.root.exists():
            raise ValueError(f"There's already a listener {x.slug!r}.")
        x.root.mkdir(parents=True)
        write_json(x.path, {"label": label, "slug": x.slug, "created": now_iso(), "version": FORMAT_VERSION})
        return x

    def rename(self, label: str) -> "Listener":
        new = Listener(slugify(label), self.data)
        if new.slug != self.slug:
            if new.root.exists():
                raise ValueError(f"There's already a listener {new.slug!r}.")
            self.ensure()
            self.root.rename(new.root)
        d = json.loads(new.path.read_text())
        d.update(label=label, slug=new.slug)
        write_json(new.path, d)
        return new

    def profiles(self) -> list["Profile"]:
        return Profile.all(self.root)

    @property
    def measured_default(self) -> tuple[float, float]:
        """The measured range this listener's profiles use unless they set
        their own (`config LISTENER --default-min-measured/--default-max-measured`)."""
        return measured_default(self.path)

    def set_measured_default(self, lo: float, hi: float) -> None:
        self.ensure()
        d = json.loads(self.path.read_text())
        keep = {k: v for k, v, dflt in (("lo", lo, MEASURE_LO), ("hi", hi, MEASURE_HI)) if v != dflt}
        if keep:
            d["measured"] = keep
        else:
            d.pop("measured", None)
        write_json(self.path, d)


def measured_default(listener_json: Path) -> tuple[float, float]:
    """A listener's default measured range, from their listener.json."""
    m = (json.loads(listener_json.read_text()).get("measured") if listener_json.exists() else None) or {}
    return float(m.get("lo", MEASURE_LO)), float(m.get("hi", MEASURE_HI))


def migrate(data: Path | None = None) -> "Listener | None":
    """Once: the single-listener layout (profiles/ at the top) becomes the
    default listener's. The caches that belong to a listener move with it."""
    data = data or paths.data_dir()
    old = data / "profiles"
    if not old.is_dir():
        return None
    target = Listener(DEFAULT_LISTENER, data)
    if (target.root / "profiles").exists():
        raise RuntimeError(f"Can't move {old} into {target.root}: it already has profiles. Move one of them by hand.")
    target.root.mkdir(parents=True, exist_ok=True)
    target.ensure()
    old.rename(target.root / "profiles")
    for sub in ("noise", "consensus"):
        src = data / "cache" / sub
        if src.is_dir():
            dst = target.root / "cache" / sub
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(src)  # a cache: it's recomputed
            else:
                src.rename(dst)
    return target


def current_listener(data: Path | None = None) -> Listener:
    """The listener an unprefixed profile name belongs to: the one named by
    FLATIRON_LISTENER, or the only one (the default, before there are any)."""
    env = os.environ.get(LISTENER_ENV)
    everyone = Listener.all(data)
    if env:
        x = Listener.find(env, data)
        if x is None:
            raise ValueError(f"{LISTENER_ENV}={env!r} isn't a listener. See: flatiron listeners")
        return x
    if len(everyone) > 1:
        raise AmbiguousListener("There are several listeners (" + ", ".join(x.slug for x in everyone)
                                + "): name the profile as LISTENER/PROFILE, or set " + LISTENER_ENV + ".")
    return everyone[0] if everyone else Listener(DEFAULT_LISTENER, data)


def split_name(name: str, data: Path | None = None) -> tuple[Listener, str]:
    """`listener/profile` or `profile` (the current listener's). The profile
    part may be empty: the listener's only profile."""
    if "/" in name:
        who, prof = name.split("/", 1)
        x = Listener.find(who, data)
        if x is None:
            raise ValueError(f"No listener {who!r}. See: flatiron listeners")
        return x, prof
    return current_listener(data), name


def listener_of(profile: "Profile") -> Listener:
    root = profile.dir.parent.parent
    return Listener(root.name, root.parent.parent)


def several_listeners(data: Path | None = None) -> bool:
    return len(Listener.all(data)) > 1


def qualified(profile: "Profile") -> str:
    """The profile's label, with its listener's name when there are several."""
    label = profile.read()["label"]
    x = listener_of(profile)
    return f"{x.slug}/{label}" if several_listeners(x.data) else label


class Profile:
    def __init__(self, slug: str, root: Path | None = None):
        """root: the listener's folder (default: the current listener's)."""
        self.slug = slug
        self.dir = (root or current_listener().root) / "profiles" / slug

    @classmethod
    def open(cls, label: str, root: Path | None = None) -> "Profile":
        """Open a profile by label or slug, creating it if needed."""
        p = cls(slugify(label), root)
        if p.slug in RESERVED and not p.path.exists():
            raise ValueError(f"{label!r} can't be a profile name: it's reserved")
        if not p.path.exists():
            listener_of(p).ensure()
            write_json(p.path, {"label": label, "slug": p.slug, "created": now_iso(),
                                "version": FORMAT_VERSION})
        return p

    @classmethod
    def all(cls, root: Path | None = None) -> list["Profile"]:
        base = (root or current_listener().root) / "profiles"
        if not base.exists():
            return []
        return [cls(d.name, root) for d in sorted(base.iterdir()) if (d / "profile.json").exists()]

    @classmethod
    def existing(cls, label: str, root: Path | None = None) -> "Profile | None":
        p = cls(slugify(label), root)
        return p if p.path.exists() else None

    @property
    def path(self) -> Path:
        return self.dir / "profile.json"

    @property
    def sessions_dir(self) -> Path:
        return self.dir / "sessions"

    def read(self) -> dict:
        return json.loads(self.path.read_text())

    @property
    def kind(self) -> str:
        return self.read().get("kind", "headphone")

    @property
    def measured_override(self) -> dict:
        """This profile's own ends of the measured range ({"lo": Hz, "hi": Hz},
        either or both; `config --min-measured/--max-measured`)."""
        return dict(self.read().get("measured") or {})

    @property
    def measured(self) -> tuple[float, float]:
        """The range trials are drawn from: each end the profile's own if it
        has one, else its listener's default, else 850 Hz to 15 kHz."""
        own = self.measured_override
        lo, hi = measured_default(self.dir.parent.parent / "listener.json")
        return float(own.get("lo", lo)), float(own.get("hi", hi))

    def update(self, **kw) -> None:
        d = self.read()
        d.update(kw)
        d.pop("fit", None)  # saved by the old `fit` command; fits are computed on demand now
        write_json(self.path, d)

    def set_level(self, level_dbfs: float) -> None:
        """Remember the listening level, for every kind of session (and the tone generator)."""
        if self.read().get("level_dbfs") != float(level_dbfs):
            self.update(level_dbfs=float(level_dbfs))

    def marks(self) -> list[dict]:
        """Frequencies marked in the tone generator: {ear, freq, kind,
        stimulus, at, session}. `session` is the trial session whose grid
        was refined around the mark (None until one starts)."""
        return self.read().get("marks", [])

    def add_mark(self, ear: str, freq: float, kind: str, stimulus: str) -> None:
        self.update(marks=self.marks() + [{"ear": ear, "freq": float(freq), "kind": kind,
                                           "stimulus": stimulus, "at": now_iso(), "session": None}])

    def remove_last_mark(self) -> dict | None:
        m = self.marks()
        if not m:
            return None
        last = m.pop()
        self.update(marks=m)
        return last

    def new_session(self, **kw) -> Session:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        sid, k = stamp, 1
        while (self.sessions_dir / f"{sid}.json").exists():
            k += 1
            sid = f"{stamp}-{k}"
        return Session(profile=self.slug, id=sid, started=now_iso(), **kw)

    def save(self, s: Session) -> None:
        write_json(self.sessions_dir / f"{s.id}.json", s.to_json())

    def delete(self, s: Session) -> None:
        (self.sessions_dir / f"{s.id}.json").unlink(missing_ok=True)

    def sessions(self) -> list[Session]:
        if not self.sessions_dir.exists():
            return []
        return [Session.from_json(json.loads(p.read_text()))
                for p in sorted(self.sessions_dir.glob("*.json"))]

    # Threshold sessions live in a folder of their own, so nothing that reads
    # sessions() (every fit) sees them.
    @property
    def thresholds_dir(self) -> Path:
        return self.dir / "thresholds"

    def new_threshold_session(self, **kw) -> ThresholdSession:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        sid, k = stamp, 1
        while (self.thresholds_dir / f"{sid}.json").exists():
            k += 1
            sid = f"{stamp}-{k}"
        return ThresholdSession(profile=self.slug, id=sid, started=now_iso(), **kw)

    def save_threshold(self, s: ThresholdSession) -> None:
        write_json(self.thresholds_dir / f"{s.id}.json", s.to_json())

    def delete_threshold(self, s: ThresholdSession) -> None:
        (self.thresholds_dir / f"{s.id}.json").unlink(missing_ok=True)

    def threshold_sessions(self) -> list[ThresholdSession]:
        if not self.thresholds_dir.exists():
            return []
        out = []
        for p in sorted(self.thresholds_dir.glob("*.json")):
            try:
                out.append(ThresholdSession.from_json(json.loads(p.read_text())))
            except ValueError as e:
                raise ValueError(f"{p}: {e}") from None
        return out

    # Centring sessions too (DESIGN.md, "Centring sessions").
    @property
    def centring_dir(self) -> Path:
        return self.dir / "centring"

    def new_centring_session(self, **kw) -> CentringSession:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        sid, k = stamp, 1
        while (self.centring_dir / f"{sid}.json").exists():
            k += 1
            sid = f"{stamp}-{k}"
        return CentringSession(profile=self.slug, id=sid, started=now_iso(), **kw)

    def save_centring(self, s: CentringSession) -> None:
        write_json(self.centring_dir / f"{s.id}.json", s.to_json())

    def delete_centring(self, s: CentringSession) -> None:
        (self.centring_dir / f"{s.id}.json").unlink(missing_ok=True)

    def centring_sessions(self) -> list[CentringSession]:
        if not self.centring_dir.exists():
            return []
        return [CentringSession.from_json(json.loads(p.read_text()))
                for p in sorted(self.centring_dir.glob("*.json"))]

    def last_level(self, sessions: list[Session] | None = None) -> float | None:
        """The profile's listening level: the last one set on the level screen
        (or mid-session) in any kind of session; before any was, the level of
        the most recent trial on record (or the latest session's)."""
        level = self.read().get("level_dbfs")
        if level is not None:
            return float(level)
        sessions = self.sessions() if sessions is None else sessions
        for s in reversed(sessions):
            for t in reversed(s.trials):
                if not t.undone:
                    return s.level_dbfs if t.level_dbfs is None else t.level_dbfs
        return sessions[-1].level_dbfs if sessions else None

    @staticmethod
    def groups(sessions: list[Session], ear: str) -> list[list[Session]]:
        """The fit's groups in one ear, in order of first appearance: a session
        each, except a speaker's blocks at the same position, which share one
        (a re-done or relabelled position is the same direction)."""
        out: dict = {}
        for s in sessions:
            if not len(s.trials_for(ear)):
                continue
            info = getattr(s, "speaker", None)
            pos = (info or {}).get("position")
            key = ("speaker", info["open_ear"], pos.get("azimuth"), pos.get("elevation")) if pos else s.id
            out.setdefault(key, []).append(s)
        return list(out.values())

    def history(self, sessions: list[Session] | None = None) -> tuple[dict[str, Trials], dict[str, np.ndarray]]:
        """All trials per ear, one group per session with trials in that ear
        (in the order given; a speaker's: per position), and the most recent
        grid per ear."""
        sessions = self.sessions() if sessions is None else sessions
        trials = {}
        for e in EARS:
            parts = [Trials.concat([s.trials_for(e) for s in g]) for g in self.groups(sessions, e)]
            trials[e] = Trials.grouped(parts) if parts else Trials([], [], [], [])
        grids = {}
        for s in sessions:
            for e, g in s.grid.items():
                grids[e] = np.asarray(g, float)
        return trials, grids
