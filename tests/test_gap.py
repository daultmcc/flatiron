"""The listener's loudness-threshold gap (DESIGN.md, "Threshold-anchored reference")."""

import numpy as np
import pytest

from flatiron.fit.gap import KNOTS_HZ, _Member, fit_gap, gap_grid, gap_knots, hats, listener_gap, low_hats
from flatiron.model.grid import log_grid
from flatiron.session.runner import RunSettings, TrialRunner
from flatiron.session.scheduler import SchedulerConfig
from flatiron.session.store import Profile, current_listener
from flatiron.session.threshold import ThresholdRunner, ThresholdSettings
from flatiron.sim.listener import SimulatedListener, ThresholdListener, design_example

G_TRUE = np.array([0.0, -3.0, -5.0, 5.0, 10.0])  # at the default knots: a 15 dB rise from 4 to 15 kHz
centre = lambda v: v - v.mean()


def test_fit_recovers_the_gap_each_profiles_low_end_and_the_ripple():
    rng = np.random.default_rng(0)
    grid = log_grid(*KNOTS_HZ[::len(KNOTS_HZ) - 1])
    x = np.log2(grid)
    K = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.1) ** 2)
    chol = np.linalg.cholesky(K + 1e-9 * np.eye(grid.size))
    deltas = {"a": [2.0, 1.0], "b": [-1.0, 0.0], "c": [0.0, -2.0]}
    members = []
    for slug, delta in deltas.items():
        d, V0 = {}, {}
        for e in "LR":
            noise = 0.5 * rng.normal(size=grid.size) + 1.0 * chol @ rng.normal(size=grid.size)
            d[e] = hats(grid, KNOTS_HZ) @ G_TRUE + low_hats(grid) @ np.array(delta) + rng.normal() * 20 + noise
            V0[e] = 0.25 * np.eye(grid.size)
        members.append(_Member(slug, grid, d, V0, 300))
    gap = fit_gap(members)
    assert np.asarray(gap.g) == pytest.approx(centre(G_TRUE), abs=1.0)
    assert gap.ripple_sd == pytest.approx(1.0, rel=0.4)
    for slug, delta in deltas.items():
        # δ is relative to g's own low end, which the members share: compare differences.
        got = np.array(gap.profiles[slug]["delta"]) - np.mean([gap.profiles[s]["delta"] for s in deltas], axis=0)
        want = np.array(delta) - np.mean(list(deltas.values()), axis=0)
        assert got == pytest.approx(want, abs=1.5)
    sd = np.sqrt(np.diag(np.asarray(gap.cov)))
    assert np.all(sd < 1.5) and gap.curve([500.0, 20000.0]) == pytest.approx(gap.curve([KNOTS_HZ[0], KNOTS_HZ[-1]]))


def test_from_sessions(tmp_path, monkeypatch):
    """A profile's loudness and threshold sessions, the listener's thresholds
    being their loudness curve less the gap."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    root = current_listener().root
    prof = Profile.open("hp", root=root)
    truth = {e: design_example(e) for e in "LR"}
    lis = SimulatedListener(truth, seed=1)
    r = TrialRunner(prof, RunSettings(), config=SchedulerConfig(block_size=20, min_trials_noise_fit=10_000), seed=1)
    for k in range(300):
        tr = r.prepare()
        p = tr.plan
        a = bool(lis.respond(p.ear, p.f_a, p.f_b, p.offset, p.a_first))
        r.answer(tr, first_louder=(a == p.a_first), rt_ms=400, t=k)
    r.finish()
    assert listener_gap(root) is None  # no thresholds yet
    gap_at = lambda f: hats(f, KNOTS_HZ) @ G_TRUE
    thr = {e: (lambda e: lambda f: -(truth[e].level(f) - gap_at(f)) - 70.0)(e) for e in "LR"}
    tl = ThresholdListener(thr, seed=2)
    t = ThresholdRunner(prof, ThresholdSettings(), seed=2, volume=False)
    for k in range(320):
        tr = t.prepare()
        t.answer(tr, tl.answer(tr.plan), 500, t=k)
    t.finish()
    gap = listener_gap(root)
    assert gap is not None and gap.profiles["hp"]["trials"] == 320
    g = np.asarray(gap.g)
    assert g[4] - g[2] == pytest.approx(15.0, abs=4.0)  # the treble rise, 4 to 15 kHz
    assert listener_gap(root).key == gap.key  # cached
    # The profile's own fit takes its thresholds too (as an observation of the channel balance).
    from flatiron.fit.run import current_fit

    info = current_fit(prof).fits["L"].interaural
    assert info is not None and info["threshold"] is not None
    # With the threshold fit: the trials are rows of the fit, and diffuse is anchored.
    from dataclasses import replace

    from flatiron.fit.consensus import builtin_broad
    from flatiron.fit.reference import Anchor, reference
    from flatiron.fit.run import profile_settings, set_profile_settings

    plain = current_fit(prof)
    set_profile_settings(prof, replace(profile_settings(prof), threshold_fit=True))
    pf = current_fit(prof)
    info = pf.fits["L"].interaural
    assert info["threshold_fit"]["trials"] == 320 and info["threshold"] is None  # not folded in as well
    from flatiron.report.html import interaural_note, reference_description, write_report

    assert "320 threshold" in interaural_note(pf)
    assert "plus your loudness-threshold gap" in reference_description(pf.correction.settings, pf)
    page = write_report(prof, pf, tmp_path / "r.html").read_text()
    assert "<h2>Thresholds</h2>" in page and "listener&#x27;s, from 1 profile)" in page and page.count("alt=\"The loudness-threshold gap\"") == 1 and "Psychometric spread" in page
    # The header: the date, then each kind of session on its own line; the balance opens the contour
    # section, and the preamp the correction section.
    import re

    from flatiron.report.html import count_lines

    top = re.search(r'<p class="meta">(.*?)</p>', page).group(1).split("<br>")
    assert "preamp" not in top[0]
    assert re.search(r'<h2>Correction</h2><p class="meta">Preamp: [+-]\d+\.\d dB</p>', page)
    contour = re.search(r'<h2>Loudness contour</h2>\s*<p class="meta">(.*?)</p>', page).group(1).split("<br>")
    assert re.fullmatch(r"Baseline channel balance \(left − right\): [+-]\d+\.\d ± \d+\.\d dB", contour[0])
    assert contour[1].startswith("Tilt relative to reference")
    lines = count_lines(prof, pf, False)
    assert top[1:] == lines and lines[0].startswith("Comparison: 1 session · Left ")
    n = {e: int(re.search(rf"{w} (\d+) trials", lines[1]).group(1)) for e, w in (("L", "Left"), ("R", "Right"))}
    assert lines[1].startswith("Threshold: 1 session · ") and sum(n.values()) == 320
    assert 'class="note">Channel balance' not in page
    # compare --threshold-fit pins any profile, whatever its setting.
    from flatiron.fit.run import perceptual_fits, pinned_fits

    set_profile_settings(prof, replace(profile_settings(prof), threshold_fit=False))
    raw = perceptual_fits(prof, None, thresholds=True)[0]
    assert pinned_fits(prof, raw) is raw
    forced = pinned_fits(prof, raw, force=True)
    np.testing.assert_allclose(forced["L"].L, raw["L"].L - Anchor.of(pf.gap, "hp").curve(raw["L"].grid))
    set_profile_settings(prof, replace(profile_settings(prof), threshold_fit=True))
    assert pf.gap is not None and pf.threshold_notes == []  # it has threshold sessions
    ec, a = pf.correction.ears["L"], Anchor.of(pf.gap, "hp")
    G = a.curve(ec.grid)
    # The gap is shown as part of the measured response, not the reference: L − E is the anchored one.
    assert ec.E + G == pytest.approx(reference("diffuse", ec.grid, 60, a))
    assert ec.L == pytest.approx(pf.fits["L"].L - G) and ec.anchor == a
    from flatiron.fit.run import pinned_fits

    assert pinned_fits(prof, pf.fits)["L"].L == pytest.approx(pf.fits["L"].L - a.curve(pf.fits["L"].grid))
    p0 = plain.correction.ears["L"]
    assert np.abs((ec.L - ec.E) - (p0.L - p0.E)).max() > 3
    # A consensus with the anchored diffuse field's broad shape.
    set_profile_settings(prof, replace(profile_settings(prof), reference="consensus:hp", reference_broad="diffuse"))
    pf = current_fit(prof)
    x = pf.correction.ears["L"].consensus
    assert x.broad == pytest.approx(builtin_broad(x.grid, "diffuse", 60.0, Anchor.of(pf.gap, "hp"))[0])
    from flatiron.report.plots import reference_figure

    assert x.broad_source == "diffuse" and reference_figure(pf.correction.ears["L"])[:4] == b"\x89PNG"
    # At threshold, each headphone enters a consensus less its own δ, and the
    # profile using it adds its own back.
    from flatiron.fit.consensus import SPLIT_OCT, local_linear_smoother
    from flatiron.fit.pipeline import consensus_references
    from flatiron.fit.run import split_consensuses

    st = replace(profile_settings(prof), reference_broad="measured")
    gaps = [replace(pf.gap, profiles={"hp": {"delta": d}}) for d in ([0.0, 0.0], [3.0, 0.0])]
    (s0, k0, _), (s3, k3, _) = (split_consensuses(root, [prof], st, gap=g) for g in gaps)
    assert k0 != k3
    b0, b3 = s0["L"].broad, s3["L"].broad
    S = local_linear_smoother(s0["L"].grid, SPLIT_OCT, np.gradient(np.log2(s0["L"].grid)))
    want = -S @ (low_hats(s0["L"].grid) @ np.array([3.0, 0.0]))
    assert centre(b3.m - b0.m) == pytest.approx(centre(want), abs=0.3)
    e0, e3 = (consensus_references(sp, st, "", anchor=Anchor.of(g, "hp"))["L"] for sp, g in zip((s0, s3), gaps))
    assert centre(e3.m - e0.m) == pytest.approx(np.zeros(e0.m.size), abs=0.3)
    # compare -r draws the same consensus as the report does, at threshold.
    from flatiron.fit.run import standalone_reference

    set_profile_settings(prof, st)
    ec = current_fit(prof).correction.ears["L"]
    refs, a = standalone_reference(root, st)
    assert centre(refs["L"].on(ec.grid) - a.curve(ec.grid)) == pytest.approx(centre(ec.E), abs=1e-6)


def test_anchored_references_follow_the_gap():
    from flatiron import iso389_7
    from flatiron.fit.reference import Anchor, reference

    a = Anchor(KNOTS_HZ, tuple(centre(G_TRUE)), tuple(tuple(r) for r in 0.01 * np.eye(5)))
    f = log_grid(1000, 16000)
    for name in ("diffuse", "free"):
        want = hats(f, KNOTS_HZ) @ G_TRUE - iso389_7.threshold(f, name)
        assert reference(name, f, 60, a) == pytest.approx(centre(want), abs=1e-9)
    assert reference("none", f, 60, a) == pytest.approx(np.zeros(f.size))  # not anchored
    assert reference("diffuse", f, 60) == pytest.approx(reference("diffuse", f, 60, None))


def test_config_rules_for_the_threshold_fit(tmp_path, monkeypatch, capsys):
    from flatiron.cli import main
    from flatiron.fit import gap as gap_mod
    from flatiron.fit.gap import ListenerGap
    from flatiron.fit.run import profile_settings

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    prof = Profile.open("hp", root=current_listener().root)
    assert main(["config", "hp", "-r", "consensus:hp"]) in (0, None)
    capsys.readouterr()
    # A built-in broad shape doesn't need the threshold fit, but is warned about without it.
    assert main(["config", "hp", "--reference-broad", "diffuse"]) in (0, None)
    assert "broad shape is the diffuse field at 60 phon" in capsys.readouterr().out
    # No gap: the profile has no threshold version, whatever the reference.
    assert main(["config", "hp", "--threshold-fit"]) == 1
    assert "needs your loudness-threshold gap" in capsys.readouterr().out
    assert not profile_settings(prof).threshold_fit
    fake = ListenerGap(list(KNOTS_HZ), [0.0] * 5, np.eye(5).tolist(), 1.0)
    monkeypatch.setattr(gap_mod, "listener_gap", lambda root, on_fit=None: fake)
    assert main(["config", "hp", "--threshold-fit"]) in (0, None)
    out = capsys.readouterr().out
    assert "hp has no threshold sessions" in out and "60 phon" not in out
    other = Profile.open("other", root=current_listener().root)
    assert main(["config", "hp", "-r", "consensus:hp,other"]) in (0, None)
    assert "other in the consensus has no threshold sessions" in capsys.readouterr().out
    assert main(["config", "hp", "--no-threshold-fit"]) in (0, None)
    assert "broad shape is the diffuse field at 60 phon" in capsys.readouterr().out
    assert profile_settings(prof).reference_broad == "diffuse"
    # A speaker reference has no threshold version yet.
    other.update(kind="speaker", channel="L")
    assert main(["config", "hp", "-r", "speaker:other"]) in (0, None)
    assert main(["config", "hp", "--threshold-fit"]) == 1
    assert "speaker reference has no threshold version" in capsys.readouterr().out
    main(["config", "hp", "-r", "diffuse", "--threshold-fit"])
    capsys.readouterr()
    main(["config", "hp"])
    out = capsys.readouterr().out
    assert "(unused with --threshold-fit)" in out  # phon
    assert "(unused without a consensus or speaker reference)" in out  # the broad shape


def test_the_old_consensus_broad_setting_still_loads(tmp_path, monkeypatch):
    from flatiron.fit.run import profile_settings

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    prof = Profile.open("hp", root=current_listener().root)
    for old, new in (("diffuse", "diffuse"), ("median", "measured")):
        prof.update(settings={"reference": "consensus:hp", "consensus_broad": old})
        assert profile_settings(prof).reference_broad == new


def test_knots_follow_the_listeners_range():
    assert KNOTS_HZ == (850.0, 2000.0, 4000.0, 8000.0, 15000.0)  # 1 and 13 kHz are too close to the ends
    assert gap_knots(850, 16500) == (850.0, 2000.0, 4000.0, 8000.0, 13000.0, 16500.0)
    assert gap_knots(500, 12000) == (500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0)
    assert gap_knots(3000, 9000) == (3000.0, 4000.0, 9000.0)  # 8 kHz is too close to 9


def test_a_profile_enters_only_where_its_curves_were_fitted(tmp_path):
    prof = Profile.open("hp", root=tmp_path)
    prof.update(measured={"lo": 850.0, "hi": 16500.0})
    G = gap_grid(prof, 850, 16500, log_grid(850, 16500), log_grid(900, 15000))
    assert G[0] == pytest.approx(900) and G[-1] == pytest.approx(15000)
    assert gap_grid(prof, 850, 16500, log_grid(14000, 15000)) is None  # under a quarter octave
    G = gap_grid(prof, 2000, 8000, log_grid(850, 16500))
    assert G[0] == pytest.approx(2000) and G[-1] == pytest.approx(8000)
