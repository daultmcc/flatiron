import threading

import numpy as np

from flatiron.audio.player import NullPlayer
from flatiron.session.runner import RunSettings, TrialRunner
from flatiron.session.scheduler import SchedulerConfig
from flatiron.session.store import Profile
from flatiron.session.sweep import SweepTiming
from flatiron.ui.app import (ChannelCheckScreen, FlatironApp, IntroScreen, PreparingScreen, SessionEndScreen,
                             SweepScreen, TrialScreen)

CFG = SchedulerConfig(block_size=20, min_trials_noise_fit=10_000)


def make_app(tmp_path, sweep=False, minutes=12.0, sweep_eq=None, device=None, prepare=None):
    prof = Profile.open("ui test", root=tmp_path)
    settings = RunSettings(session_minutes=minutes)
    runners = []

    def make():
        runners.append(TrialRunner(prof, settings, config=CFG, seed=len(runners), device=device))
        return runners[-1]

    app = FlatironApp(make, NullPlayer(), sweep=sweep, sweep_timing=SweepTiming(duration=2.0, gap=0.2),
                      sweep_eq=sweep_eq, prepare=prepare)
    return app, runners, prof


async def pass_intro(app, pilot):
    """Start from the introduction, if it's showing."""
    from flatiron.ui.app import IntroScreen

    if isinstance(app.screen, IntroScreen):
        await pilot.press("enter")
        await pilot.pause()


async def pass_channel_check(app, pilot):
    """Accept the introduction and the level screen, then answer the channel check."""
    from flatiron.ui.app import LevelScreen

    await pass_intro(app, pilot)
    if isinstance(app.screen, LevelScreen):
        await pilot.press("enter")
        await pilot.pause()
    for _ in range(2):
        scr = app.screen
        assert isinstance(scr, ChannelCheckScreen)
        await pilot.press("left" if scr.order[0] == "L" else "right")
        await pilot.pause()


async def wait_for(pilot, cond, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return
        await pilot.pause(0.05)
    raise AssertionError("timed out")


async def test_channel_check_rejects_wrong_side(tmp_path):
    app, runners, _ = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pilot.press("enter", "enter")  # introduction, level screen
        await pilot.pause()
        scr = app.screen
        wrong = "right" if scr.order[0] == "L" else "left"
        await pilot.press(wrong)
        await pilot.pause()
        assert scr.failed and isinstance(app.screen, ChannelCheckScreen)
        await pilot.press("enter")
        await pass_channel_check(app, pilot)
        assert isinstance(app.screen, TrialScreen)
    checks = runners[0].session.channel_checks
    assert [c["ok"] for c in checks] == [False, True, True]


async def test_trials_record_answers_and_quit_saves(tmp_path):
    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        assert isinstance(scr, TrialScreen)
        for k in range(3):
            await wait_for(pilot, lambda: scr.accepting)
            await pilot.press("up" if k % 2 == 0 else "2")
            await wait_for(pilot, lambda: len(runners[0].session.trials) == k + 1)
        # Replays are counted on the next answer.
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.press("space")
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.press("1")
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 4)
        await pilot.press("q")
        await pilot.pause()
        assert isinstance(app.screen, SessionEndScreen)
    s = prof.sessions()[0]
    assert [t.response for t in s.trials] == ["first", "second", "first", "first"]
    assert [t.replays for t in s.trials] == [0, 0, 0, 1]
    assert s.ended is not None
    assert all(-1200 < t.rt_ms < 5000 for t in s.trials)
    assert len(app.player.played) >= 2 + 5


async def test_answers_ignored_before_second_interval(tmp_path):
    app, runners, _ = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.trial is not None and not scr.busy)
        await pilot.press("up")  # still in the ITI / first burst
        await pilot.pause(0.1)
        assert runners[0].session.trials == []


async def test_clicking_a_or_b_answers(tmp_path):
    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.trial is not None and not scr.busy)
        await pilot.click("#B")  # before B has played: ignored, as keys are
        await pilot.pause(0.1)
        assert runners[0].session.trials == []
        for k, panel in enumerate(("#B", "#A")):
            await wait_for(pilot, lambda: scr.accepting)
            await pilot.click(panel)
            await wait_for(pilot, lambda: len(runners[0].session.trials) == k + 1)
    assert [t.response for t in prof.sessions()[0].trials] == ["second", "first"]


async def test_pause_stops_the_clock(tmp_path):
    app, _, _ = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await pilot.press("p")
        t = scr.active_seconds()
        await pilot.pause(0.3)
        assert scr.active_seconds() == t and scr.paused
        await pilot.press("p")
        await wait_for(pilot, lambda: scr.accepting)


async def test_time_limit_ends_session_and_next_session_reseats(tmp_path):
    app, runners, prof = make_app(tmp_path, minutes=0.02)  # 1.2 s
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.pause(1.3)
        await pilot.press("up")
        await wait_for(pilot, lambda: isinstance(app.screen, SessionEndScreen))
        await pilot.press("enter")  # next session: the level was set once, so straight to the channel check
        await pilot.pause()
        assert isinstance(app.screen, ChannelCheckScreen)
        assert len(runners) == 2 and runners[1].prior_trials["L"] + runners[1].prior_trials["R"] == 1
    # The second session was left before any trials, so it is not kept.
    assert len(prof.sessions()) == 1


async def test_sessions_wait_for_prepare_and_say_so(tmp_path):
    """The fits are made off the UI thread: before the first session and from
    the end of each; a session that has to wait shows the same screen."""
    go, calls = threading.Event(), []

    def prepare():
        calls.append(1)
        go.wait(5)

    app, runners, _ = make_app(tmp_path, minutes=0.02, prepare=prepare)
    async with app.run_test() as pilot:
        await wait_for(pilot, lambda: isinstance(app.screen, PreparingScreen))
        assert not runners
        go.set()
        await wait_for(pilot, lambda: isinstance(app.screen, IntroScreen))
        go.clear()
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.pause(1.3)
        await pilot.press("up")
        await wait_for(pilot, lambda: isinstance(app.screen, SessionEndScreen))
        assert len(calls) == 2  # started as the session ended
        await pilot.press("enter")
        await wait_for(pilot, lambda: isinstance(app.screen, PreparingScreen))
        go.set()
        await wait_for(pilot, lambda: isinstance(app.screen, ChannelCheckScreen))
        assert len(runners) == 2 and len(calls) == 2


async def test_sweep_taps_become_marks(tmp_path):
    app, runners, _ = make_app(tmp_path, sweep=True)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        assert isinstance(scr, SweepScreen)
        tm = scr.timing
        since = lambda: app.clock() - scr.t0
        for ear in ("L", "R"):
            await pilot.press("enter")
            # Tap 0.7 s into the up pass, then at the mirrored point of the down
            # pass plus the same lag, so the pair should meet near f(0.7 s).
            await wait_for(pilot, lambda: since() >= 0.7, 5)
            await pilot.press("down")
            await wait_for(pilot, lambda: since() >= tm.duration + tm.gap + tm.duration - 0.7 + 0.1, 5)
            await pilot.press("down")
            await wait_for(pilot, lambda: ear not in scr.ears, 5)
        await wait_for(pilot, lambda: isinstance(app.screen, TrialScreen), 5)
    marks = runners[0].session.sweep_marks
    assert set(marks) == {"L", "R"} and all(len(m) == 1 and m[0]["kind"] == "dip" for m in marks.values())


async def test_sweep_through_the_correction_toggles_it(tmp_path):
    from flatiron.apo import ApoFilter
    from flatiron.audio.preview import PreviewEQ

    eq = PreviewEQ({"L": [ApoFilter("PK", 1500, -10, 2)], "R": [ApoFilter("PK", 1500, -10, 2)]}, -1.0, "fh")
    app, runners, _ = make_app(tmp_path, sweep=True, sweep_eq=eq)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        assert isinstance(scr, SweepScreen) and scr.eq_on
        n = len(app.player.played)
        await pilot.press("enter")
        await pilot.pause()
        on = app.player.played[n]
        await pilot.press("q")
        await pilot.pause()
        off = app.player.played[n + 1]
        assert on.shape == off.shape and not scr.eq_on
        # Same scaling both ways: only the EQ differs. The cut at 1.5 kHz is
        # early in the up pass; late in it, the two match.
        k = slice(int(0.25 * scr.runner.fs), int(0.5 * scr.runner.fs))
        rms = lambda x: np.sqrt(np.mean(x[k, 0] ** 2))
        assert rms(on) < rms(off) * 0.5
        k = slice(int(1.6 * scr.runner.fs), int(1.9 * scr.runner.fs))
        assert abs(20 * np.log10(rms(on) / rms(off))) < 0.5
        await pilot.press("escape")
    assert runners[0].session.sweep_eq == "fh"


async def test_replay_does_not_reset_reaction_time(tmp_path):
    app, runners, _ = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.accepting)
        await wait_for(pilot, lambda: app.clock() > scr.first_end + 0.1)
        await pilot.press("space")
        # Still answerable during the replay, and the reference stays put.
        assert scr.accepting
        await wait_for(pilot, lambda: app.clock() > scr.last_end + 0.05)
        await pilot.press("up")
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 1)
    t = runners[0].session.trials[0]
    assert t.replays == 1
    assert t.rt_ms > 1000  # counted from the first presentation
    assert 0 < t.rt_last_ms < 150  # a quick answer after the replay...
    assert not t.fast  # ...is not flagged


async def test_discard_session(tmp_path):
    from flatiron.ui.app import ConfirmScreen

    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        for k in range(2):
            await wait_for(pilot, lambda: scr.accepting)
            await pilot.press("up")
            await wait_for(pilot, lambda: len(runners[0].session.trials) == k + 1)
        # Changing your mind keeps the session, paused.
        await pilot.press("x")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("n")
        await pilot.pause()
        assert app.screen is scr and scr.paused
        assert len(prof.sessions()) == 1
        await pilot.press("x")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        assert isinstance(app.screen, SessionEndScreen)
        assert "discarded" in str(app.screen.query_one("#title").render()).lower()
        await pilot.press("enter")
        await pilot.pause()
        assert runners[1].prior_trials == {"L": 0, "R": 0}
    assert prof.sessions() == []


async def test_session_starts_with_level_from_last_session(tmp_path):
    from flatiron.audio.limiter import DEFAULT_LEVEL_DB, MAX_LEVEL_DB
    from flatiron.ui.app import LevelScreen

    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_intro(app, pilot)
        scr = app.screen
        assert isinstance(scr, LevelScreen) and scr.level == DEFAULT_LEVEL_DB
        for _ in range(3):
            await pilot.press("up")
        await pilot.press("down")
        assert scr.level == DEFAULT_LEVEL_DB + 2
        for _ in range(10):
            await pilot.press("up")
        assert scr.level == MAX_LEVEL_DB and "most Flatiron will play" in scr.note
        for _ in range(3):
            await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ChannelCheckScreen)
        assert runners[0].level_dbfs == MAX_LEVEL_DB - 3
        await pass_channel_check(app, pilot)
        trial = app.screen
        await wait_for(pilot, lambda: trial.accepting)
        await pilot.press("up")
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 1)
        await pilot.press("q")
        await pilot.pause()
        await pilot.press("enter")  # next session: at the level just used, with no level screen
        await pilot.pause()
        assert isinstance(app.screen, ChannelCheckScreen) and runners[1].level_dbfs == MAX_LEVEL_DB - 3
        await pilot.press("escape")
        await pilot.pause()
    assert prof.last_level() == MAX_LEVEL_DB - 3  # kept with the profile, for any kind of session
    assert prof.sessions()[0].level_dbfs == MAX_LEVEL_DB - 3
    assert prof.sessions()[0].trials[0].level_dbfs == MAX_LEVEL_DB - 3
    # Each change restarts the loop at the new level; the loudest loop was at the cap.
    peaks = [np.abs(b).max() for b in app.player.played[:15]]
    assert max(peaks) > peaks[0]


async def test_escape_on_session_level_quits_without_a_session(tmp_path):
    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_intro(app, pilot)
        await pilot.press("escape")
        await pilot.pause()
        assert not app.is_running
    assert prof.sessions() == []


async def test_level_sequence_is_like_the_trials(tmp_path):
    from flatiron.audio.limiter import DEFAULT_LEVEL_DB
    from flatiron.ui.app import LevelScreen

    app, _, _ = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_intro(app, pilot)
        buf = app.player.played[-1]
        n = int(0.4 * 48000)
        step = n + int(LevelScreen.GAP_S * 48000)
        assert buf.shape[0] == step * len(LevelScreen.FREQS)
        for i in range(len(LevelScreen.FREQS)):
            burst = buf[i * step:i * step + n]
            on, off = (0, 1) if i % 2 == 0 else (1, 0)
            assert np.all(burst[:, off] == 0)  # one ear at a time
            rms = 20 * np.log10(np.sqrt(np.mean(burst[:, on].astype(float) ** 2)))
            assert abs(rms - DEFAULT_LEVEL_DB) < 0.1  # same level as a trial burst


async def test_mid_session_level_change_warns_and_is_logged(tmp_path):
    from flatiron.ui.app import LevelScreen

    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.press("up")
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 1 and not scr.busy)
        start = runners[0].level_dbfs
        await pilot.press("l")
        await pilot.pause()
        lvl = app.screen
        assert isinstance(lvl, LevelScreen) and scr.paused
        assert "shifts the results" in str(lvl.query_one("#message").render())
        # Esc: no change.
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is scr and not scr.paused and runners[0].level_dbfs == start
        await pilot.press("l")
        await pilot.pause()
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        assert app.screen is scr and not scr.paused
        assert scr.trial.level_dbfs == start - 2  # current pair re-rendered
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.press("up")
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 2)
    s = prof.sessions()[0]
    assert s.level_dbfs == start
    assert [t.level_dbfs for t in s.trials] == [start, start - 2]
    assert s.level_changes == [{"after_trial": 1, "from": start, "to": start - 2,
                                "at": s.level_changes[0]["at"]}]


async def test_undo_replays_the_pair_and_keeps_the_record(tmp_path):
    app, runners, prof = make_app(tmp_path)
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        await pilot.press("u")
        await pilot.pause()
        assert "Nothing to undo" in str(scr.query_one("#message").render())
        await wait_for(pilot, lambda: scr.accepting)
        first = scr.trial
        await pilot.press("up")  # the typo
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 1 and not scr.busy)
        assert scr.trial.plan is not first.plan
        await pilot.press("u")
        await wait_for(pilot, lambda: scr.trial is not None and scr.trial.plan is first.plan and not scr.busy)
        assert "undone" in str(scr.query_one("#message").render())
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.press("down")  # the intended answer
        await wait_for(pilot, lambda: len(runners[0].session.trials) == 2)
        await pilot.pause(0.2)
        assert runners[0].scheduler.n_trials(first.plan.ear) == 1
    s = prof.sessions()[0]
    assert [(t.response, t.undone, t.retake) for t in s.trials] == [("first", True, False),
                                                                    ("second", False, True)]
    assert s.trials[0].f_a == s.trials[1].f_a and s.trials[0].f_b == s.trials[1].f_b
    assert len(s.trials_for(first.plan.ear)) == 1


async def test_verify_session_ends_at_its_trial_count(tmp_path):
    from flatiron.apo import ApoFilter
    from flatiron.audio.preview import PreviewEQ

    prof = Profile.open("v", root=tmp_path)
    eq = PreviewEQ({"L": [ApoFilter("PK", 6000, -6, 4)], "R": []}, -0.5, "abc")
    runners = []

    def make():
        runners.append(TrialRunner(prof, RunSettings(preview=eq, max_trials=2), config=CFG, seed=0))
        return runners[-1]

    app = FlatironApp(make, NullPlayer())
    async with app.run_test() as pilot:
        await pass_channel_check(app, pilot)
        scr = app.screen
        for k in range(2):
            await wait_for(pilot, lambda: scr.accepting)
            await pilot.press("up")
            await wait_for(pilot, lambda: len(runners[0].session.trials) == k + 1)
        await wait_for(pilot, lambda: isinstance(app.screen, SessionEndScreen))
        assert "Verify session complete" in str(app.screen.query_one("#title").render())
    assert prof.sessions()[0].preview["fit_hash"] == "abc"


async def test_speaker_blocks_set_the_level_once_and_follow_the_plan(tmp_path):
    from flatiron.session.speaker import next_block, plan, plan_key
    from flatiron.ui.app import BlockScreen, EarplugScreen, LevelScreen

    prof = Profile.open("phone", root=tmp_path)
    prof.update(kind="speaker", channel="R")
    runners = []

    def make():
        pos = next_block(prof)
        speaker = {"open_ear": pos.ear, "channel": "R", "position": pos.to_json(), "block": 3}
        runners.append(TrialRunner(prof, RunSettings(speaker=speaker, max_trials=3), config=CFG, seed=len(runners)))
        return runners[-1]

    app = FlatironApp(make, NullPlayer())
    async with app.run_test() as pilot:
        for block in range(2):
            if block == 0:
                await pass_intro(app, pilot)
                assert isinstance(app.screen, LevelScreen)
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(app.screen, EarplugScreen)  # the run's first block: the earplug on its own
                assert "right ear" in str(app.screen.query_one("#message").render())
                await pilot.press("enter")
                await pilot.pause()
            assert isinstance(app.screen, BlockScreen)  # no level screen before the second block
            assert str(app.screen.query_one("#azimuth").value) == str(runners[-1].speaker["position"]["azimuth"])
            await pilot.press("enter")
            await wait_for(pilot, lambda: isinstance(app.screen, TrialScreen))
            scr, runner = app.screen, runners[-1]
            for k in range(3):
                await wait_for(pilot, lambda: scr.accepting)
                assert f"Trial {k + 1} of 3 this block" in str(scr.query_one("#status").render())
                await pilot.press("up")
                await wait_for(pilot, lambda: len(runner.session.trials) == k + 1)
            # No end screen between blocks: the next block's setup says how this one went.
            await wait_for(pilot, lambda: isinstance(app.screen, BlockScreen))
            assert "Block saved: 3 trials." in str(app.screen.query_one("#message").render())
    done = [s for s in prof.sessions() if s.trials]
    assert len(done) == 2 and {s.speaker["position"]["azimuth"] for s in done} == {x.azimuth for x in plan(plan_key(prof))[:2]}
    assert all(len(s.trials) == 3 and {t.ear for t in s.trials} == {"L"} for s in done)


async def test_switching_the_open_ear_gets_its_own_earplug_screen(tmp_path):
    from flatiron.session.speaker import next_block
    from flatiron.sim.listener import design_example
    from flatiron.sim.speaker import simulate_speaker_profile
    from flatiron.ui.app import BlockScreen, EarplugScreen, LevelScreen

    prof = Profile.open("phone", root=tmp_path)
    prof.update(kind="speaker", channel="R")
    simulate_speaker_profile(prof, {e: design_example(e) for e in "LR"}, blocks=4)  # the left ear's last one next

    def make():
        pos = next_block(prof)
        speaker = {"open_ear": pos.ear, "channel": "R", "position": pos.to_json(), "block": 2}
        return TrialRunner(prof, RunSettings(speaker=speaker, max_trials=2), config=CFG, seed=1)

    app = FlatironApp(make, NullPlayer())
    async with app.run_test() as pilot:
        await pass_intro(app, pilot)
        for screen in (LevelScreen, EarplugScreen, BlockScreen):
            assert isinstance(app.screen, screen)
            await pilot.press("enter")
            await pilot.pause()
        await wait_for(pilot, lambda: isinstance(app.screen, TrialScreen))
        scr = app.screen
        for _ in range(2):
            await wait_for(pilot, lambda: scr.accepting or not isinstance(app.screen, TrialScreen))
            if isinstance(app.screen, TrialScreen):
                await pilot.press("up")
        await wait_for(pilot, lambda: isinstance(app.screen, EarplugScreen))
        msg = str(app.screen.query_one("#message").render())
        assert "Block saved: 2 trials." in msg and "out of your right ear" in msg and "into your left ear" in msg
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, BlockScreen)
        app.runner.discard()


async def test_debug_readout_only_with_the_flag(tmp_path):
    from textual.widgets import Static

    for debug in (False, True):
        prof = Profile.open(f"debug {debug}", root=tmp_path)
        runners = []

        def make():
            runners.append(TrialRunner(prof, RunSettings(debug=debug), config=CFG, seed=1))
            return runners[-1]

        app = FlatironApp(make, NullPlayer())
        async with app.run_test() as pilot:
            await pass_channel_check(app, pilot)
            scr = app.screen
            await wait_for(pilot, lambda: scr.accepting)
            await pilot.press("d")
            await pilot.pause()
            text = str(scr.query_one("#debug", Static).render())
            assert ("Hz at" in text) == debug
            if debug:
                f1 = scr.trial.freqs[0]
                assert f"A {f1:,.0f} Hz" in text
            await pilot.press("up")
            await wait_for(pilot, lambda: len(runners[0].session.trials) == 1)
        assert runners[0].session.trials[0].peeked == debug


async def test_the_introduction_shows_the_outputs_warnings(tmp_path):
    from flatiron.ui.app import IntroScreen

    device = {"index": 3, "name": "WH-1000XM4", "warnings": ["looks like Bluetooth (lossy, variable latency)"]}
    app, _, _ = make_app(tmp_path, minutes=0.02, device=device)
    async with app.run_test():
        assert isinstance(app.screen, IntroScreen)
        assert "! WH-1000XM4: looks like Bluetooth" in str(app.screen.query_one("#message").render())


async def test_intro_and_the_screen_between_sessions_take_enter_and_esc_or_q(tmp_path):
    from flatiron.ui.app import IntroScreen, LevelScreen

    app, runners, prof = make_app(tmp_path, minutes=0.02)
    async with app.run_test() as pilot:
        assert isinstance(app.screen, IntroScreen)
        assert "Comparison session" in str(app.screen.query_one("#title").render())
        await pass_channel_check(app, pilot)
        scr = app.screen
        await wait_for(pilot, lambda: scr.accepting)
        await pilot.pause(1.3)
        await pilot.press("up")
        await wait_for(pilot, lambda: isinstance(app.screen, SessionEndScreen))
        end = app.screen
        await pilot.press("l")  # the level for the next session
        await pilot.pause()
        assert isinstance(app.screen, LevelScreen)
        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.screen is end and prof.last_level() == runners[0].level_dbfs - 1
        await pilot.press("q")
        await pilot.pause()
        assert not app.is_running
    app, _, _ = make_app(tmp_path / "b")
    async with app.run_test() as pilot:
        await pilot.press("q")  # on the introduction
        await pilot.pause()
        assert not app.is_running
