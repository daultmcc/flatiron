---
title: "Flatiron — by-ear headphone resonance EQ"
subtitle: Design
---

# Overview

Flatiron is a local tool that finds the peaks and dips in a headphone's upper mids and treble, separately for each ear, from nothing but the listener's "which is louder?" judgments. Per ear, it fits a loudness contour, picks out the features that are significant and narrower than about an octave, turns them into RBJ peaking filters, and exports them for an EQ host: Equalizer APO / AutoEQ text, LSP Parametric Equalizer x32 LeftRight, EasyEffects (and through it Equaliser on macOS), a PipeWire filter-chain drop-in, and TinCan.

This document describes how Flatiron works as built and the evidence behind its design decisions. The README covers day-to-day use. Terms used throughout (contours, tones, the kinds of session) are defined under "Terms and notation".

**Anything not implemented is marked NOT BUILT**, so `grep 'NOT BUILT' DESIGN.md` finds every instance. Everything else describes the code as it stands.

| Part | Status | Where |
| --- | --- | --- |
| Seating as a hierarchical model | Built | "Perceptual model"; pipeline step 5 |
| The listener's noise, shared by every profile | Built | "Shared noise" |
| Several listeners | Built | "Listeners" |
| Channel-balance prior | Built | "Channel balance" |
| One baseline for both ears | Built | "Shared baseline" |
| Profile comparison | Built | "Comparing profiles" |
| Consensus reference | Built | "Consensus reference" |
| Speaker reference | Built | "Speaker reference" |
| Joint baseline | Built, default | "The joint baseline" |
| Smooth and match methods | Built, experimental | "Experimental methods" |
| Speaker sessions and the position model | Built | "Speaker profiles" |
| Speakers deciding what the consensus keeps | Built | "Consensus reference" |
| Cross-ear trials | Built; in the two-ear fit, with the listener's cross-ear bias | "Cross-ear trials", "Using cross-ear trials" |
| Threshold sessions | Built; with `--threshold-fit` (off by default) in the two-ear fit and anchoring the references, otherwise only their channel balance is used | "Threshold sessions", "Threshold-anchored reference" |
| Centring sessions | Built; their channel balance enters the two-ear fit | "Centring sessions" |

## Scope

Flatiron does:

- Find features from about 1/12 octave wide up to a configurable maximum width $W$ (default 1 octave), between about 1 kHz and 13 kHz by default (976 Hz to 13.1 kHz: 0.2 octave inside the measured range, or inside what the sessions cover where that's narrower).
- Measure left and right independently, so a feature in one ear doesn't leak into the other. (A prior that the two ears are alike shrinks their difference where the data are weak; see "Channel balance".)
- Use a two-alternative forced-choice task ("A or B louder?"), never knob-matching.
- Report how confident it is in each feature, and correct only features it is sure of.
- Keep every raw trial, so the correction can be recomputed with different settings without retesting.
- Compare several headphones on one listener, to separate what belongs to the listener from what belongs to one headphone.

Flatiron doesn't:

- Correct broad tilt, bass or the overall target. By default it keeps the headphone's broad shape and removes only narrow features (key decision 2).
- Flatten to equal perceived loudness.
- Do hearing-loss compensation or anything audiometric.
- Process system audio. It writes configs; an EQ host does the processing.

## How it works, in brief

1. **Measure.** In short comparison sessions, the listener hears pairs of tones (narrowband noise bursts by default) in one ear and says which was louder. An adaptive scheduler picks pairs of nearby frequencies, plus occasional long jumps, where an answer would be most informative. The headphone is reseated between sessions.
2. **Model.** Every answer for an ear goes into one probabilistic model: a smooth loudness contour $L(f)$, a deviation from it for each seating, and a judgment-noise model. Its fit gives $\hat L$ with full error bars, and how much seatings differ.
3. **Isolate features.** A reference contour is subtracted, leaving the relative loudness contour, and a stiff, outlier-resistant baseline, one shape for both ears, removes everything broader than $W$. What's left, the residual, is split into lobes, and each lobe is tested for significance.
4. **Decide the target.** Significant features are corrected toward zero, scaled by how consistently they appear across seatings and capped. By default, broad compensation filters restore the headphone's original broad tonal balance. Optionally, other headphones' contours (or a speaker's) serve as the reference, so features the listener's own ears put there aren't corrected.
5. **Fit filters and export.** Peaking filters are fitted to the target and written for the chosen EQ host, checked against the real implementation where possible.

Nothing is fitted ahead of time: every command that needs the correction recomputes it from the stored trials and the profile's settings, and caches the expensive part.

## Key design decisions

These are numbered because code comments cite them.

1. **Reference, then detrend.** What gets measured is the headphone's response, plus the listener's equal-loudness contour (ear gain included), plus resonances that depend on the fit. Flattening all of that would cut the listener's natural ear gain. Flatiron subtracts a reference contour, then removes anything that varies more slowly than $W$. What's left is a candidate for correction.
2. **Keep the tonality by default.** Broad features (wider than 1/2 octave) in the ear-gain region depend heavily on the reference, and individual ears differ from ISO 226 by several dB there. Narrow features depend on it less, but they still depend on it: the baseline is too stiff to follow the contour, so a narrow peak on the contour's slope still changes height with the reference. By default Flatiron corrects narrow features only, including narrow features riding on a broad one, and adds broad compensation filters so the correction averages to zero over about $W$. The headphone's broad tonal balance stays as it was, and broad changes are left to the user's own EQ. `--broad-strength` above 0 switches to correcting broad features toward the fixed target as well, by that share.
3. **Compare neighbours, fit globally.** Comparing nearby frequencies is easier and less noisy than comparing far-apart ones. Every judgment goes into one maximum-likelihood fit per ear, which avoids the random-walk error of chaining neighbour comparisons. Judgment noise grows with frequency separation, so long-range comparisons count for less.
4. **Redundant comparison graph.** Each grid point is compared against points 1 to 3 steps away, plus about 25% longer jumps of up to an octave. The longer jumps pin down broad features that a chain of neighbour comparisons would smear out.
5. **Narrowband noise by default.** Pure sines inside headphones are very sensitive to seal and standing waves, and can fall between the peaks of a narrow notch. The default tone is 1/12-octave band noise; other bandwidths (1/24 octave, say), warble tones and pure tones are options. The model accounts for each trial's tone bandwidth, so sessions with different tones pool.
6. **Adaptive grid.** Start at 1/24 octave and refine to 1/48 where the fitted contour bends sharply (or around frequencies the listener marked), so narrow features don't fall between test points.
7. **Reseat and repeat.** Treble resonances move when the headphone moves. Sessions are short, with a reseat between them, and each session is a group in a hierarchical model: more trials in a session say more about that seating and little about seatings in general.
8. **One filter definition everywhere.** The fit, Flatiron's own preview EQ and every export use RBJ-cookbook peaking biquads. Each exporter writes the target's matching mode, and the formats that can be run locally are checked against the real implementation before they're written.
9. **Lazy fits from per-profile settings.** There is no separate fit step and no saved fit. Every command that needs the correction recomputes it from the profile's trials, settings and checkpoint. The expensive part, the perceptual fit, depends only on the trials and is cached, so a correction takes about 0.1 s once the cache is warm, and a few seconds after new trials.
10. **Separate the listener from the headphone.** The listener's own ear and hearing appear in every source, headphone or speaker. A headphone's aberrations appear only in that headphone. Over-ear coupling artifacts appear in every headphone but no speaker. The design separates those three while trusting any single setup as little as possible. The profile comparison and the consensus reference make the first split, between what all headphones share and what belongs to one. Speakers in the consensus make the second: a shared narrow feature no speaker shows is taken out of the reference, as a likely coupling artifact. A speaker reference skips the headphones altogether, at the cost of trusting the speaker and the room.
11. **No hard edges where avoidable.** A correction that jumps by decibels when a statistic crosses a threshold is hard to trust and hard to verify by ear. Where a decision would otherwise be all or nothing (significance, the baseline's reading of a broad region), Flatiron makes it gradual, and the filter fit tracks the target in plain dB so it doesn't add jumps of its own.

## Terms and notation

**Contours.** A *contour* is a level across frequency, in dB. The *loudness contour* $L$ (or *absolute* loudness contour, where the contrast matters) is how loud a headphone or speaker sounds to the listener across frequency, as the comparison trials measure it; its overall level is arbitrary, so only its shape means anything. The *threshold contour* $T$ is the level at which a tone is just heard, from threshold sessions. The *reference contour* $E$ is the loudness contour a correct headphone would produce, and the *relative loudness contour* $D = L - E$ is what's left once it's subtracted. A *tone* is what a trial plays (band-limited noise, a warble or a pure tone, each a *tone type*), and one presentation of it is a *burst*. *Comparison*, *threshold* and *centring* sessions are the three kinds of measurement.

Symbols are per ear unless they say otherwise. Frequencies are in Hz, widths and distances in octaves, levels in dB. The code column gives the name used in the source, where one exists.

**Measurement and perceptual model**

| Symbol | Meaning | Code |
| --- | --- | --- |
| $f$, $x = \log_2 f$ | Frequency, and log-frequency in octaves | `freqs`, `grid` |
| $W$ | Maximum feature width: anything broader is tonality | `max_width_oct` |
| $L(f)$, $\hat L$, $\Sigma_L$ | The loudness contour, averaged over seatings; its estimate (posterior mode), and the estimate's covariance | `L`, `cov` |
| $g$ | A group in the hierarchical model: a session (for a speaker, one block) | `group` |
| $u_g(f)$, $L_g = L + u_g$ | Session $g$'s deviation from $L$, and that session's own contour | `u` |
| $\tau_\text{seat}(f)$; $\tau_\text{lo}$, $\tau_\text{mid}$, $\tau_\text{hi}$ | How far a seating typically departs from $L$ at $f$; its values at 5, 8 and 12 kHz | `tau`; `tau_lo`, `tau_mid`, `tau_hi` |
| $\ell_\text{seat}$ | Correlation width of $u_g$ across frequency (1/12 octave) | `ell_oct` |
| $t$; $f_a$, $f_b$ | A trial; the centre frequencies of its intervals A and B | `f_a`, `f_b` |
| $\Delta_a$, $\Delta_b$ | Level offsets the scheduler applies to A and B | |
| $\mu(f)$ | The level loudness matching moves a burst at $f$ by | |
| $o_t$ | Every known level difference between A and B in trial $t$ | `offset` |
| $\bar L_{g}(f_a)$ | Session $g$'s contour averaged over the spectrum of the tone centred on $f_a$ | |
| $\Delta x_t$, $d_t = \lvert\Delta x_t\rvert$ | The pair's separation, $x_a - x_b$, and its size, in octaves | |
| $\sigma_0$ | Judgment noise for a pair at the same frequency, below 6 kHz | `sigma0` |
| $d_0$ | The separation at which judgment noise has grown by $\sqrt 2$ | `d0` |
| $r$, $q(f)$ | Treble noise ratio (noise above 10 kHz as a multiple of $\sigma_0$), and the noise profile it defines | `treble_noise` |
| $\lambda$ | Lapse rate: the share of answers given at random | `lapse` |
| $\beta_\text{o}$; $s_t$ | Time-order bias (how many dB louder the first interval sounds); $+1$ when A played first, $-1$ otherwise | `bias_db`; `order` |
| $\beta_\text{p}(f)$ | The listener's pitch bias: how much louder the higher of two treble tones sounds | `Noise.pitch` |
| $\delta(f) = L_\mathrm{L} - L_\mathrm{R}$ | The difference between the two ears' contours, under the channel-balance prior | |
| $\sigma_{\delta}$; $\ell_\delta$ | The prior SD of $\delta$ (1.5 dB below 5 kHz, 3 dB above 8 kHz); its correlation width (1/8 octave) | `BalancePrior` |

**Thresholds, and the two ears together**

| Symbol | Meaning | Code |
| --- | --- | --- |
| $T_e(f)$, $\hat T_e$ | Ear $e$'s threshold contour (dBFS RMS), and its estimate | |
| $c_s$ | Threshold session $s$'s offset (the system volume) | |
| $\gamma_s$, $\sigma_\text{d}$ | A threshold session's guess rate, and the psychometric spread | |
| $\beta_\text{x}$; $\sigma_x$, $\sigma_c$ | The listener's cross-ear bias; the judgment noise of cross-ear and centring answers | |
| $c_p$ | Profile $p$'s overall channel balance | |
| $G(f)$ | The listener's loudness-threshold gap: how much more their loudness contour rises than their threshold contour falls | `gap` |
| $\phi_p(f)$ | Profile $p$'s own departure from $G$ below 3 kHz | `delta` |
| $\nu_{pe}$, $\epsilon_{pe}(f)$ | A profile and ear's constant in the gap, and the threshold's fine ripple | |
| $T_0$ | A profile's threshold level in the two-ear fit | |
| $L^\ast = L - G - \phi_p$ | The threshold-referred loudness contour: what the threshold fit shows and exports | |

**Correction pipeline**

| Symbol | Meaning | Code |
| --- | --- | --- |
| $E(f)$ | The reference contour, mean removed | |
| $D = \hat L - E$, $\Sigma_D$ | The relative loudness contour, and its covariance | `D` |
| $b(f)$ | The baseline: the part of $D$ broader than $W$ (tonality) | `baseline` |
| $B$, $\theta$ | The baseline spline's basis matrix and coefficients | |
| $R = D - b$, $\Sigma_R$ | The residual, and its covariance | `residual` |
| $k$, $k_\text{broad}$ | Significance thresholds in SDs for narrow and broad features | `k`, `k_broad` |
| $w_\text{soft}$ | Soft-rejection width, in SDs | `soft_width` |
| $C(f)$ | The correction target, in dB (negative cuts) | `target` |
| $f_\text{lo}$, $f_\text{hi}$ | The correction range (976 Hz to 13.1 kHz by default) | `f_lo`, `f_hi` |

**Several profiles**

| Symbol | Meaning | Code |
| --- | --- | --- |
| $p$; $\hat L_p$, $\Sigma_p$ | A profile; its loudness contour and covariance on its own grid | |
| $A_p$ | The interpolation matrix from the common 1/48-octave grid to profile $p$'s grid | `interp_matrix` |
| $m(f)$ | A soft median of the profiles' contours (or their parts), on the common grid | |
| $S_p$; $B_p$, $N_p$ | The 0.75-octave split on profile $p$'s grid; its broad and narrow parts | `split_parts` |
| $m_B$, $m_N$ | The soft medians of the broad and of the narrow parts | |
| $\eta(f)$, $\eta_\text{hp}(f)$ | The share of $m_N$ kept in a consensus reference; the same from the headphones alone | `EarShare` (`k`, `k_hp`) |
| $a(f)$ | Prior SD of the listener's own narrow structure | `listener_prior_db` |
| $v(f)$ | The narrow median's error variance: its fits' covariance plus the members' disagreement | |
| $\rho(f)$ | The speakers' gain: their narrow part regressed on $m_N$ | `speaker_gain` |
| $s_\eta$ | SD of $\eta_\text{hp}$ as an estimate of the true share | `consensus_gain_sd` |
| $\alpha_p$ | Profile $p$'s constant alignment offset in the consensus | |
| $w_{p,i}$ | The octave width point $i$ of profile $p$ covers, relative to 1/24 octave | |
| $\tau_\text{hp}$ | Between-headphone spread in the soft median: one value per ear and profile set | |
| $\kappa$ | Weight of the consensus's curvature penalty | |

**Speakers**

| Symbol | Meaning |
| --- | --- |
| $H$ | The listener's own structure (the direction-averaged response of their ear), which a correct headphone should reproduce |
| $\mathrm{cup}$ | Over-ear coupling structure shared by all headphones |
| $\mathrm{hp}_h$ | Headphone $h$'s own aberrations |
| $\mathrm{spk}_j$ | Speaker $j$'s colouration, plus the room |
| $\sigma_\mathrm{cup}$, $\sigma_\mathrm{spk}$ | How large the coupling structure and a speaker's colouration typically are, as narrow structure (`--coupling`, `--speaker-colouration`) |
| $\tau_\text{pos}(f)$ | How far a speaker position typically departs from the average at $f$ (`SPEAKER_PRIORS`) |

# Measurement

**In brief.** Each comparison trial plays two short tones in one ear and asks which was louder. The answers feed a hierarchical probit model, which estimates each ear's average loudness contour, how each seating departs from it, and how noisy the listener's judgments are. A scheduler uses the current fit to choose the next pair, and refines the frequency grid where the contour bends.

## Frequency grid

- Measured range 850 Hz to 15 kHz by default, a little past the correction range so the baseline and taper aren't distorted at the edges. A listener who can't comfortably hear the top of the range can narrow it: it's a listener setting (`config LISTENER --default-min-measured`, `--default-max-measured`), since it's mostly about their hearing, and each end can be overridden per profile (`config PROFILE --min-measured`, `--max-measured`). Each end is the profile's own if it has one, else the listener's, else the default; the result must be at least an octave wide, within 50 Hz to 18 kHz. New trials use only the grid points inside it.
- The default correction range follows what the profile's data cover: the measured range, narrowed to the ends of the grid the fit uses (the newest fitted session's, the narrower over the ears) where the sessions don't reach that far. It sits 0.2 octave inside that at each end, rounded to 3 figures: 976 Hz to 13.1 kHz for the default range, and up to 10.4 kHz for a measured range up to 12 kHz. So widening the measured range moves the default only once trials there are in: before that, a profile measured to 15 kHz under a listener range of 16.5 kHz would get 14.4 kHz, 0.06 octave inside its data, with no room for the taper. A correction range set explicitly stays where it's set; `config` warns, when it changes or shows the settings, while one is less than 0.15 octave inside what the data cover (or outside it), since the baseline and taper need room at the edges. A range wider than the profile's grid extends the grid at 1/24 octave; a narrower one leaves the grid as it is, so earlier trials outside the range still count in the fit. The correction never reaches past the fit's grid: the correction range is clipped to it.
- Initial grid: 1/24-octave log spacing, about 100 points per ear.
- Refinement: log midpoints, down to 1/48 octave (see "Adaptive selection"). Each session saves its final grid per ear; the next session starts from it.

## Tones

| Parameter | Default | Options |
| --- | --- | --- |
| Type | Band-limited noise, 1/12 octave around the centre (`noise:12`) | Noise of any 1/N-octave band (`noise:N`); warble tone, FM at 8 Hz over 1/N octave (`warble:N`, default ±1/24 octave); pure tone (`pure`) |
| Noise token | Frozen per (frequency, seed); a new random seed per session | — |
| Burst length | 400 ms | — |
| Ramps | 20 ms raised cosine | — |
| Gap between A and B | 300 ms | — |
| Presentation | Monaural: one ear only, the other channel digital silence | — |
| Sample rate | 48 kHz, float32 | — |
| Level | Set per session on the level screen (default −30 dBFS RMS, at most −24): the average level once loudness matching moves each pair | `--no-match`, `--max-match-boost` |

Noise bands are generated in the frequency domain (a shaped FFT, then its inverse) for steep band edges, and every tone is normalised to unit RMS before any level is applied. A trial's whole A-gap-B buffer is scaled under a −12 dBFS ceiling (then hard-clipped there as a last guard), so the limiter never changes the A/B difference.

The system volume stays at the listener's usual setting. Each session opens on a level screen that loops bands across the measured range (eight, from 1 to 14 kHz at most), at the levels loudness matching would give them, and adjusts Flatiron's own level, starting from the last session's. The level can be changed mid-session, with a warning; changes are logged and every trial records its level.

Audio goes through one persistent PortAudio output stream with a fixed 40 ms buffer. PortAudio's "low" latency (about 9 ms) underflowed on PipeWire. The trial UI offsets its panel lights and reaction times by the stream's reported latency.

## Trial

1. The scheduler picks an ear (alternating), a pair of grid points and a level offset. With loudness matching (the default), the offset is split evenly around the pair's matched level; without it, it's applied to one randomly chosen interval.
2. Which tone plays first is random, and a whole-trial level rove (±2 dB) keeps the listener from anchoring on absolute level.
3. A, gap, B play; the listener answers A or B. Replays are allowed and logged. The answer can be undone: the trial is kept on file, marked undone, and left out of fits.
4. About 5% of trials are catch trials: the same frequency with a ±6 dB offset. They track attention.
5. Reaction time is logged from the end of B. Answers under 150 ms are flagged.
6. With `measure --debug`, D toggles a line under the panels giving each interval's frequency and the level it played at (dBFS RMS, after the limiter), and their difference. An answer given while it shows is marked `peeked` in the session file. Peeked answers are still fitted.

## Loudness matching

**In brief.** Each pair plays at a common level that cancels the contour fitted so far, so every trial sounds about as loud as the average and the set level means the average. Without it, how loud a trial sounds varies with the headphone's response, the listener's equal-loudness contour and their hearing: with a high-frequency hearing loss, making the quiet treble audible makes the ear-gain region uncomfortably loud.

- **The level.** A burst at $f$ is moved by $\mu(f) = \overline{L_g} - L_g(f)$, where $L_g$ is the current fit of this seating's contour and $\overline{L_g}$ its mean over the measured range (uniform in log-frequency). A pair plays around the mean of $m$ at its two frequencies, with the scheduler's offset split evenly: $\Delta_{a,b} = \tfrac12(\mu(f_a) + \mu(f_b)) \pm \tfrac12 o$. Catch trials are matched the same way.
- **Caps.** No burst is raised more than `--max-match-boost` (12 dB by default, 0 to 24) or lowered more than 30 dB, a guard against a wild early fit. The cap moves both bursts of the pair together.
- **The fit doesn't change.** The model sees only the A−B difference, which is the scheduler's offset either way: matching moves only the pair's common level. The split's random draw is made either way too, so a seed gives the same trials with matching on or off. Simulated, the fits come out identical to rounding.
- **What it relies on.** A new profile starts with a flat contour, so its first trials aren't matched; it catches up as the contour is learnt (the contour is refitted after every answer). A boost raises the peak level, so the limiter scales more trials down as a whole, which leaves their A/B difference alone.
- **Simulated** (a listener with a 12 dB/octave loss above 5 kHz, 250 trials in one ear, the last 100 scored): the SD of the heard level across bursts fell from 9.0 to 3.4 dB, with the same trials. What's left is mostly the broad shape not yet learnt and the cap holding back the deepest treble (over 12 kHz the loss there wanted more than 12 dB).
- **Level dependence.** The model assumes $L$ doesn't depend on level. Matching keeps every burst near one loudness, which is the condition that assumption most needs, especially with a hearing loss, where loudness grows faster with level near threshold.

## Cross-ear trials

**In brief.** Every trial above compares two frequencies in one ear, so the overall level difference between the ears is a gauge the data can't see, and the shape of $L_\mathrm{L} - L_\mathrm{R}$ comes only from two separate fits and the channel-balance prior. A cross-ear trial plays A in one ear and B in the other and asks the same question. They shape $L_\mathrm{L} - L_\mathrm{R}$ in the two-ear fit, past a cross-ear bias that's the listener's (see "Using cross-ear trials"). No correction of the overall balance comes from them.

- **Share.** `measure --cross-ear PCT`, 10% of trials by default (0 to 100; 0 for none, 100 for nothing else, aimed with the within-ear contours from earlier sessions). Never in speaker blocks or verify sessions.
- **Pairs.** A frequency log-uniform over 1 to 13 kHz, cut to the measured range. Half are the same frequency in both ears; the other half have B 1 to 3 steps of 1/24 octave away, either side. Which ear gets A and which interval plays first are random. There are no catch trials among them, and the level rove is as usual.
- **Aim.** The offset aims at the 50% point: the difference of the two ears' current seating contours, each centred to mean 0 over that same range (each ear's level is its own gauge), plus a running estimate of the overall L−R difference $c$. That estimate is the MAP of a probit on every cross answer so far, this profile's earlier sessions included, with noise 1.5 dB and a $\mathcal N(0, 3^2)$ prior on $c$. Jitter is $\mathcal N(0, 2^2)$ dB, clipped at ±4, and the offset is capped at 12 dB as usual. All of this is only for aiming.
- **Loudness matching.** As for any trial (see "Loudness matching"), each burst matched in its own ear: the offset is split evenly around the mean of the two bursts' matched levels, with the same caps. Each ear's match is to its own mean, the same centring the aim uses; the L−R offset $c$ isn't matched out.
- **Rendering.** The trial's whole buffer is scaled under the ceiling together, as for any trial, so the level difference between the ears is kept. An active EQ's gain is recorded per burst as usual.
- **Storage.** A cross-ear trial is an ordinary trial record whose `ear` is `LR` or `RL`: A's ear, then B's. Everything that selects trials by ear (fits, the noise, history, counts) leaves them out without knowing about them (`session/store.py`, `is_cross`).

**What the first data showed.** In pilot data the left ear was heard about 3.5 to 4 dB louder in every cross-ear session, on two headphones, two amplifiers and DACs and across a 36 dB range of levels, while centring and threshold sessions put the channels within half a dB of balance. So it's a bias in comparing loudness across ears, not a level difference, and no overall balance correction is made from these trials. What can survive is the shape of $L_\mathrm{L} - L_\mathrm{R}$ across frequency, if the bias is the same at every frequency: then a free constant absorbs it.

How they're used is in "Using cross-ear trials".

## Threshold sessions

**In brief.** A session of a different kind (`measure --threshold`): single bursts near the threshold of hearing, one ear at a time, and the listener says which of two intervals had the burst, or that they heard nothing. Thresholds don't come from chaining comparisons, so they're an independent check on the broad shape of $L$, and perhaps a way to fix it later without accumulated error. Since both ears share a session's system volume, they also give $T_\mathrm{L} - T_\mathrm{R}$ directly. With `--threshold-fit` they're rows of the two-ear fit and anchor the built-in references (see "Threshold-anchored reference"); otherwise only their $T_\mathrm{R} - T_\mathrm{L}$ is used, as an observation of the profile's channel balance (see "Using cross-ear trials").

**Task** (stored as `2ifc-neither`): the burst is in one of two marked intervals (the session gap apart); the listener picks it (↑ the first, ↓ the second), or answers "neither" (N) when they heard nothing. The right interval counts as heard; "neither" and the wrong interval as not. A wrong interval exposes a false claim, so the session's false-claim rate comes from those answers. 4% of trials are probes, 15 dB above the current estimate, which measure lapses. Yes/no (with blank trials) and forced two-interval tasks were built first and dropped (see "Neither answers"); a session file with another task is refused, naming the file.

**Model** (`model/threshold.py`). Per profile, both ears and every threshold session together:

$$
P(\text{positive}) = \gamma + (1 - \gamma - \lambda)\,\Phi\!\left(\frac{x_t - \bar T_e(f) - c_s}{\sigma_\text{d}}\right)
$$

- $x_t$ is the burst's level in dBFS RMS, and $\bar T_e$ ear $e$'s threshold contour averaged over the tone's spectrum, on a 1/24-octave grid spanning the measured range (widened to reach any earlier threshold session's frequencies, since one fit covers them all).
- $c_s$ is session $s$'s offset (the first session's is 0), shared by both ears: it absorbs the system volume, which can differ between sessions. Sharing it is what makes $T_\mathrm{L} - T_\mathrm{R}$ measurable. The listener should keep the volume fixed within a session. The system volume is recorded where it can be read: the default sink's from `wpctl` (Linux), or the output volume slider's from `osascript` (macOS), written in `wpctl`'s form (`Volume: 0.31`, with ` [MUTED]` if muted).
- $\gamma$ is the session's chance that an unheard burst is claimed with its interval guessed right, half the claim rate. A wrong interval has chance $(1-\lambda)(1-p_t)\gamma$, where $p_t$ is the $\Phi$ term, so $\gamma$ is $(n_\text{wrong} + 1)/(\sum_t (1-\lambda)(1-p_t) + 20)$ over the session's trials (a Beta(1, 19) prior). It depends on the contour, so it's re-estimated after each solve and the solve repeated, until it moves by under 0.002 (usually once or twice, warm-started from the last fit). $\lambda$ is the lapse rate (Beta(1, 49) from the probes' misses, pooled).
- $\sigma_\text{d}$ is the psychometric spread. It stays at its log-normal prior's median, 3 dB (log SD 0.5), until there are 150 trials, then maximises the Laplace evidence; this is the same lesson as "not a joint MAP" in the perceptual model.
- Prior on $T_e$: the perceptual model's curvature penalty, centred on the shape of ISO 389-7's free-field threshold (to 18 kHz), so a contour with little data looks like a threshold rather than a line; and an SD of 20 dB about its own mean, with no pull on its level.
- $(T, c)$ are the posterior mode by Fisher scoring, with Laplace error bars. Far from the data the likelihood is flat (a burst far below threshold is answered at the guess rate, one far above at the lapse rate), so Fisher scoring alone can sit on a plateau with an ear 20 dB or more off. Each solve starts by moving each ear's level, and each later session's offset, to its best value on a 2 dB grid of ±80 dB.

In simulation (300 to 400 trials of the dropped yes/no and forced tasks), the contours came out within 1 to 2.5 dB RMS from 1 to 13 kHz, and their ±1 SD covered the error 75% of the time; session offsets within about 1 dB.

**Scheduling** (`session/threshold.py`):

- The ear is drawn at random each trial, so knowing which ear to listen to isn't a cue (an alternating pattern would be, for a listener who kept track of it).
- **Start-up.** A descending run in each ear at 2 kHz (or the nearer end of the measured range, if it excludes 2 kHz), from 30 dB below the listening level (set on the level screen, starting from the profile's last), or, with earlier threshold sessions, 15 dB above their threshold there if that's lower. Each positive answer steps 10 dB down, and the first negative one after that ends the run, as does stepping down to a level already missed. A negative answer before anything has been heard means the start was below threshold, so the run climbs 10 dB at a time instead, no higher than the listening level: a session's analog volume can change between sessions by tens of dB, and a run that could only descend from an inaudible start would end on its first answer and leave the adaptive trials aimed far too low. These trials are kept. An ear whose run is over goes on to adaptive trials while the other's is still going, since the ear stays random.
- **Adaptive trials.** The frequency is drawn from the 8 grid points inside the measured range where $T_e + c_s$ is least certain, outside the previous trial's quarter octave. The level is the estimate plus $\sigma_\text{d}$ times a standard normal, so the answers also inform the psychometric slope. Levels stay between −140 dBFS and the usual −24 dBFS cap.
- **Climbing a wall.** Near a steep rise in threshold (the top of hearing) the estimate is extrapolated from below by the curvature prior, and each miss moves it only a dB or two, so trials there could stay below threshold all session, leaving only a lower bound. So once an ear has missed 2 bursts within half a grid step of a frequency in the session, with nothing heard at or above the loudest of them, the next burst there is at least 6 dB above that miss, and no louder than the listening level. In simulation (walls of 150 dB/oct above 13.5 and 14.5 kHz, measured to 16.5 kHz, 150 trials), the bias at 16 to 16.5 kHz went from −5.6 to −2.4 dB; what's left is the curvature prior rounding the corner.
- A refit after every answer (about 10 ms), and $\sigma_\text{d}$ is re-estimated every 50.
- Session flow: an introduction (quiet room, keep the volume fixed), the level screen as for comparison sessions (the same bursts, loudness-matched with each ear's fitted contour; so the run starts from a level set the same way every time, with the system volume where it normally is), the channel check at the listening level, the trials (8 minutes by default), and an end screen with the probes picked and the "neither" and wrong-interval counts.
- **Debug.** With `measure --threshold --debug`, D toggles a line giving the burst's ear, frequency, level as played (dBFS RMS, after the limiter), kind (start-up, signal or probe), its interval, and the session's current threshold estimate there with its SD. An answer given while it shows is marked `peeked`; peeked answers are still fitted.

**Neither answers** (why it's the only task). Forced choice was meant to be insensitive to the listener's criterion (how sure they need to be to say "heard"), but answering at random when nothing was heard felt odd, and simulation says it costs a lot. Scratch simulations (16 listeners per row, 400 trials, contour shape RMS error 1 to 13 kHz with each ear's mean removed, and the L−R error), with two kinds of simulated listener. "High threshold": a burst is heard or not, and an unheard one is guessed (forced) or claimed 10% of the time. "Signal detection": a Gaussian observation per interval with $d' = 10^{(x-T)/10}$, the larger one picked, "neither" when both are under a criterion $k$ (yes/no: the one is under $k$).

| Listener | forced | neither, modelled | neither, dropped | yes/no |
| --- | --- | --- | --- | --- |
| High threshold | 2.29 / 1.46 dB | 1.23 / 0.43 | 2.69 / 4.78 | 1.49 / 0.63 |
| Signal detection, $k$ = 1 | 2.55 / 1.74 | 1.45 / 0.49 | 2.64 / 2.91 | 1.55 / 0.74 |
| Signal detection, $k$ = 1.65 | — | 1.15 / 0.57 | 3.04 / 4.90 | 1.15 / 0.73 |

Modelled "neither" roughly halves forced 2IFC's error; it about matches yes/no on shape and beats it on L−R (no blank trials, and each claim is checked against the interval). Dropping "neither" answers is worse than forcing a choice: what's left is mostly the easy trials. Under a drifting criterion (signal-detection listener; a slow ±0.5 wander in $k$, about ±1.7 dB, a step from 1 to 1.65 halfway, or trial-to-trial jitter, SD 0.4), modelled "neither" barely moved (shape 1.37 → 1.32 to 1.39, L−R 0.52 → 0.50 to 0.69), yes/no moved more (1.39 → 1.54 to 1.64, L−R 0.80 → 0.79 to 1.07), and forced 2IFC, immune by construction, stayed at 2.29 / 1.31. A criterion that shifts for a whole session is absorbed by $c_s$; one that drifts within it adds noise rather than bias, since frequencies and ears are shuffled in time. Masking noise and inattention change sensitivity, not the criterion, so no task is immune to them. The built `2ifc-neither` reproduces the prototype (high-threshold listener: 1.32 / 0.50, γ estimated at 0.050 for a 10% claim rate). On real sessions, wrong-interval answers were rare, the psychometric curve matched the binned answers, and the sessions felt better to run than forced choice.

**Caveats.**

- Ambient noise masks mostly low frequencies, so it isn't a pure offset: a noisier session's thresholds tilt as well as shift.
- A DAC or amplifier's own noise floor can mask near-threshold bursts on sensitive headphones or IEMs.
- An output running at 16 bits limits how quiet a burst can be (about −100 dBFS before it's mostly quantisation noise). Flatiron's own output is float32.

**Storage.** `profiles/<slug>/thresholds/<id>.json`, a folder of its own, apart from the comparison sessions. A threshold trial records the ear, frequency, level, kind (`signal`, `probe` or `startup`), the response (`first`, `second` or `neither`) and whether it was positive, the burst's interval, reaction times, replays, the undone, retake and peeked flags, and any known EQ gain at the burst (`eq_gain`, dB over its band, preamp included), which the model adds to the level. A session can record the EQ that was on (`eq_context`), as comparison sessions do. TinCan's EQ is read and recorded at every burst (see "Measurement context"); sessions run before that, with an EQ Flatiron didn't know about, were filled in afterwards.

How they're used: "Threshold-anchored reference".

## Centring sessions

**In brief.** A session of another kind (`measure --centre`): each burst plays in both ears at once, the same waveform in each, with the left $d/2$ dB up and the right $d/2$ down, and the listener says whether the image sounds left or right of centre. The $d$ that sounds centred is the channels' perceived balance, measured without comparing sounds across time. It enters the two-ear fit as a direct observation of the profile's balance, from sessions of noise at least half an octave wide (see "Using cross-ear trials").

**Why.** A cross-ear trial can't tell a real level difference from a tendency to hear the left-ear burst as louder; centring can't either, against a tendency to answer "left", but the two biases have no reason to be the same. If centring comes out near 0 while cross-ear trials don't, the cross-ear figure is a judgment bias and shouldn't be corrected.

- **Trials.** A frequency log-uniform over 1 to 13 kHz within the measured range (as for cross-ear trials); the tone a one-octave noise band by default (`--tone` as for comparison sessions), its frozen token the same in both ears; the level the listening level (the profile's, from the level screen), roved ±2 dB and loudness-matched with the ears' mean fitted contour (`--no-match` turns that off). Five minutes by default. The buffer is limited as a whole, so $d$ is kept.
- **Aim.** $d = -(\hat c + s(f)) + \text{jitter}$: $s(f)$ is the difference of the ears' fitted contours at $f$ (each with its mean over the range removed), $\hat c$ the MAP of $c$ in $P(\text{left}) = \Phi((d + s(f) + c)/\sigma)$ over every centring answer for the profile, with $\sigma$ = 1.5 dB and a $\mathcal N(0, 3^2)$ prior on $c$, and the jitter $\mathcal N(0, 4^2)$ clipped at ±8. $|d| \le 12$ dB. All of this is only for aiming. The jitter is wide because, with the ears' fitted shape in the aim, the aim is accurate enough that a narrow spread keeps nearly every burst within about one $\sigma$ of the centre, where every burst sounds centred.
- **Keys.** ←/L left of centre, →/R right; here the sides are the point. Replay, pause, undo, quit and discard as for trials; D the burst's levels and the running estimate with `measure --centre --debug` (answers marked `peeked`).
- **Storage.** `profiles/<slug>/centring/<id>.json`, apart from comparison sessions. A trial records the frequency, $d$ (`ild_db`), the level before the split, the rove, the answer, reaction times, replays, the fast, undone, retake and peeked flags, and any known EQ gain per ear.

**Tone.** Narrow bands that change frequency every trial give a diffuse image that's hard to place: in pilot sessions with 1/12-octave bands, answers were near chance inside ±7 dB. One-octave bands worked at once, so they're the default.

## Perceptual model

**In brief.** For each ear, the model's unknowns are a smooth average contour $L$, one deviation $u_g$ per session, and a handful of noise parameters. An answer is a noisy comparison of that session's contour at the two frequencies, so a trial informs both $L$ and its own session's deviation. Treating sessions as groups (a hierarchical, or random-effects, model) is what makes reseating useful: judgment noise is new on every trial, while all of a session's trials share one seating, so more trials in a session say more about that seating and little about seatings in general. Modelling that directly also works with a single session, where a consistency check run afterwards can't. The noise parameters are the listener's, so they're estimated once per ear from every profile together ("Shared noise"); the seating spread is each profile's own. Both are set by maximising the marginal likelihood (empirical Bayes); the contours are then the posterior mode, with error bars from the Laplace approximation.

### The likelihood

A trial $t$ in session $g$ depends on that seating's contour, $L_g = L + u_g$:

$$
P(\text{A louder}) = \frac{\lambda}{2} + (1-\lambda)\,\Phi\!\left(\frac{\bar L_g(f_a) - \bar L_g(f_b) + o_t + \beta_\text{o}\, s_t + p_t}{\sigma_t}\right),
\qquad
\sigma_t = \sigma_0 \sqrt{\frac{q(f_a)^2 + q(f_b)^2}{2}}\,\sqrt{1 + \left(\frac{d_t}{d_0}\right)^2}
$$

- $o_t$ is every known level difference between A and B: $\Delta_a - \Delta_b$, plus the gain of any EQ in effect (an active system EQ recorded for the session, or the preview EQ of a verify session).
- $\bar L_g$ is the contour averaged in dB over the spectrum of the trial's tone (11 points across a noise band; one point for tones), interpolated linearly in log-frequency from the grid.
- $s_t = +1$ when A played first and $-1$ when B did, and $\beta_\text{o}$ is how many dB louder the first interval sounds. Pilot data showed a strong first-interval preference, about +1 dB. $\beta_\text{o}$ has a $\mathcal N(0, 3^2)$ dB prior and is a fixed effect, so its uncertainty is part of $L$'s error bars.
- $p_t$ is the listener's pitch bias, held fixed ("Pitch bias").
- $d_t$ is the pair's separation in octaves, so judgment noise grows with separation (key decision 3).
- $q(f)$ lets listener noise rise in the treble: it's 1 below 6 kHz and $r$ above 10 kHz, log-interpolated between. Each tone brings its own variance, so a pair straddling the ramp gets a value in between. $r$ has a log-normal prior centred on 1 (log SD 0.5). In pilot data it was clearly above 1 in some ears and indistinguishable from 1 in others; in simulation it reads about 13% high when the truth is 1. The ramp's position is fixed, not fitted: anything from 6 to 12 kHz fits about equally well, and a hard cutoff fits no differently. The ramp only removes dependence on exactly where an edge falls.

### Priors

- **Smoothness of $L$**: a grid-independent curvature penalty, equivalent to a 1 dB SD on second differences at 1/24 octave.
- **Level**: a very weak $\mathcal N(0, 100^2)$ dB prior on each point of $L$, so the fit is well-posed with few trials. The gauge is fixed by $\operatorname{mean}(L) = 0$.
- **Noise**: log-normal priors around $\sigma_0 = 1$ dB and $d_0 = 0.5$ octave; $r$ around 1; $\lambda$ around 2%.
- **Seating deviation $u_g$**: Gaussian, with amplitude $\tau_\text{seat}(f)$ and a squared-exponential correlation in log-frequency of width $\ell_\text{seat} = 1/12$ octave, centred across frequency because a constant offset cancels within a session. $u_g$ also picks up anything else that changes between sessions: the noise token, the listener's state, or the tone type when profiles are pooled. A session with few trials is pulled strongly toward the average, and a well-measured one can stand further from it. $\ell_\text{seat}$ is fixed: on pilot data the evidence showed no clear preference for a value. $\sigma_0$, $d_0$, $\lambda$ and $\beta_\text{o}$ are shared across an ear's sessions, so $\sigma_0$ doesn't have to absorb seating differences.
- **Seating spread**: $\tau_\text{seat}$ takes three values, $\tau_\text{lo}$, $\tau_\text{mid}$ and $\tau_\text{hi}$ at 5, 8 and 12 kHz, log-interpolated in log-frequency between them and constant beyond, per ear and profile, with independent log-normal priors (medians 0.5, 1.5 and 1.5 dB, log SD 0.7). The prior's shape is the same as the two-value one it replaced, which was constant above 8 kHz; the third value lets a spread that keeps rising into the top octave, as a speaker's does, be represented (see "Three-knot seating spread" under "Design evidence"). With fewer than two sessions of at least 60 trials in the ear, $\tau_\text{seat}$ stays at those medians, so a single session's error bars allow for seatings not yet measured, rather than tightening without limit as trials are added. The medians are judgment calls. On pilot data, treble spread was clear in some ears and absent in others. About three sessions of 110 trials per ear can detect a spread of 2 dB or more, but can't resolve one under about 1 dB. The prior decides that range, and matters little there: $\tau_\text{seat} = 1$ dB raised the median SD by 2 to 12% at these trial counts.

### Estimating the noise and the seating spread

$\sigma_0$, $d_0$, $r$ and $\lambda$, and then $\tau_\text{lo}$, $\tau_\text{mid}$ and $\tau_\text{hi}$, are set by maximising the Laplace-approximated marginal likelihood, with $L$ and the $u_g$ integrated out (empirical Bayes; Nelder–Mead). The noise is maximised over every profile's evidence together (next section), $\tau_\text{seat}$ over the profile's own. The inner fits start from a fixed point, so the evidence is deterministic. The order and limits matter:

- **Not a joint MAP.** A joint MAP over the contour and the noise overfits: with a few trials per point, the contour separates the answers and $\sigma_0$ collapses.
- **Not with few trials.** A profile with fewer than 200 trials in an ear doesn't inform the noise, because the evidence underestimates $\sigma_0$ with fewer trials. Until some profile has that many, the noise, $r$ included, stays at the prior.
- **One pass, noise first.** The noise is fitted with $\tau_\text{seat}$ at its prior, then $\tau_\text{seat}$ once with the noise fixed. Searching both together, or repeating the pass, runs away at sessions of about 110 trials: $\tau_\text{seat}$ grows to several times the truth while $\sigma_0$ collapses. One pass leaves some of a large spread in $\sigma_0$, so a true 3 dB reads low.

The contours are then the MAP given these.

### Shared noise

**In brief.** How noisy the listener's judgments are, how fast that grows with separation, how much more in the treble, and how often they answer at random is the listener's, not the headphone's. So it's estimated once per ear from every profile together and used by all of them. A new profile starts with it, and its first sessions don't have to supply it.

- **What's shared.** $\sigma_0$, $d_0$, $r$ and $\lambda$, per ear (the ears can differ). Not the seating spread, which belongs to the headphone, and not the time-order bias $\beta_\text{o}$, which differed between headphones in pilot data. $\beta_\text{o}$ stays a fixed effect of each profile's fit.
- **The fit.** The summed Laplace evidence of every member, each profile with its own contour and sessions and with $\tau_\text{seat}$ at its prior, is maximised over the four parameters with one prior on them. It always starts from the prior means, so it depends only on the trials. Each profile's fit then uses the result as fixed and estimates its own $\tau_\text{seat}$.
- **Members.** Every profile of kind `headphone` or `iem` of the listener ("Listeners"), with its own sessions as its fit selects them (`config --sessions`). Pooled sessions count once, toward the profile they belong to. Only a profile with at least 200 trials in the ear counts: in a smaller one the contour absorbs the answers and pulls $\sigma_0$ down, and adding several small profiles together doesn't undo that. Speaker profiles don't count, for the same reason at the level of each short block.
- **Caching.** The result is cached in `cache/noise/`, keyed by every member's trials, and each profile's fit is keyed by the noise as well as its own trials. A session in any profile changes the noise, so every profile refits the next time it's used, which takes a few seconds each with the noise given.
- **During a session.** The scheduler holds the listener's noise for the whole session. It no longer re-estimates it at block ends.

If refitting every profile after each session becomes slow (with many more profiles than now), there are two ways to avoid most of it, neither built:

- **Round the noise in the cache keys,** to about 5% in log space. One session moves the noise by 1 to 5% in $\sigma_0$ and up to about 9% in the others, and a 5 to 10% change moves a contour by 0.02 to 0.05 dB RMS, so most sessions would change nothing for the other profiles. Results still depend only on the trials. An estimate near a step's edge can flip now and then. (Keeping the noise until a new estimate drifts past a tolerance flips less, but makes results depend on the order sessions were run in, which this design avoids.)
- **Cache each profile's evidence as a quadratic in the noise,** keyed by its trials, around the current shared value. The shared estimate then sums cached quadratics, and only a changed profile is refitted. Untested.

### Pitch bias

**In brief.** In pilot data, a listener heard the higher of two treble bands as louder than it was, by more for bands further apart, up to about a quarter octave. Chained over the many short steps a session's pairs take, it inflated the loudness contours' treble rise by several dB, and with it the loudness-threshold gap. It's the listener's, so like the noise it's fitted once across their profiles and held fixed in every fit.

$$
p_t = \beta_\text{p}(\bar f_t)\,\min\!\left(\frac{|\Delta x_t|}{1/4},\ 1\right)\operatorname{sign}\Delta x_t
$$

- $\Delta x_t = \log_2(f_a / f_b)$, positive when A is the higher band, and $\bar f_t = \sqrt{f_a f_b}$, both from the bands' centres. $p_t$ is how much louder A is heard than it is.
- $\beta_\text{p}$ is piecewise linear in $\log f$ with values $\beta_{\text{p},k}$ at 2, 5 and 12 kHz, flat beyond them, each with a $\mathcal N(0, 3^2)$ dB prior. A free shape rather than one fixed one, so another listener's bias can sit elsewhere or point the other way. Three knots rather than five fit pilot data nearly as well, and scored higher with the knots integrated out under the prior; where the knots go barely mattered. The saturating shape beat $\sqrt{|\Delta|}$; one growing in proportion to $|\Delta|$ can't be estimated at all, since it's the same as a tilt of $L$.
- **The fit.** After the shared noise, and with it: the summed Laplace evidence of the same members (both ears, each with its own noise, contour and sessions, $\tau_\text{seat}$ at its prior), plus $\beta_\text{p}$'s prior, maximised over the three values (Nelder–Mead, from no bias). Each evaluation starts its inner fits from the fit without a bias, so the result depends only on the trials and the noise. It takes about 4 s on six thousand trials. The noise is fitted without the bias; refitting it with a pitch bias in place barely moved it in testing.
- **Where it's used.** It travels with the noise (`Noise.pitch`, the same in both ears), so every fit given the listener's noise allows for it: each profile's fit, the two-ear fit, the scheduler during a session, and speaker profiles, though they don't inform it. Each fit records the bias it used (`ProbitFit.pitch`). Fits keyed by the noise are keyed by it too. A listener with no profile of 200 trials in an ear has no bias.
- **Caching.** In `cache/pitch/`, keyed by every member's trials and the noise.
- **Shown** in each ear's fitted values in the report and by `flatiron listeners`.
- In simulation (four profiles of 1500 trials, a bias of −0.5, +1 and +2.5 dB), the values came back within about 0.3 to 0.7 dB each, and a listener without one read under 0.3 dB.

### Solving, and error bars

The solve is Fisher scoring. Each $u_g$ is held in a whitened basis of the correlation's significant eigenvectors (about 85 unknowns), and sessions connect only through $(L, \beta_\text{o})$, so the matrix is block-arrow: eliminating each session in turn leaves a Schur complement on $(L, \beta_\text{o})$, and the work grows linearly with the number of sessions.

Error bars come from the Laplace approximation (the inverse Fisher information), projected onto the gauge. $L$'s SD includes $\tau_\text{seat}^2$ divided by the number of sessions, so it stops shrinking in proportion to trials once each seating is well known. Every displayed contour carries a ±1 SD band.

The two ears' contours are then fitted together under a prior that they're alike (next section).

A session selected or pooled in with `--sessions`, or run by `verify`, is simply one more group, and checkpoints work as usual. Perceptual fits carry a model version. Bumping it recomputes every fit from the stored trials on next use, so results can change with no new trials, features near the threshold most of all.

## Channel balance

**In brief.** At typical trial counts, most of each ear-to-ear difference is within its error bars, and a consensus reference passes one headphone's apparent imbalance on to the others. So the two ears are fitted together under a prior that their contours are alike. Small differences are shrunk toward zero; large, well-measured ones survive, though shrunk.

Each ear is first fitted on its own, as above, with the listener's noise; that fit gives the ear's $\tau_\text{seat}$. The two contours are then fitted together, with those held fixed, under a prior on their difference $\delta = L_\mathrm{L} - L_\mathrm{R}$:

- $\delta$ is Gaussian on the common 1/48-octave grid, with SD $\sigma_\delta$ of 1.5 dB below 5 kHz and 3 dB above 8 kHz (log-interpolated between them), and a squared-exponential correlation of width $\ell_\delta = 1/8$ octave.
- Its constant is free, since each ear's level is a gauge.
- `config --balance` scales both SDs: larger is looser, and 0 fits each ear on its own. A profile in a consensus uses its own setting.
- The joint solve is the same Fisher scoring, with both ears' Schur complements in one matrix: sessions belong to one ear, so the coupling is only between the two contours.
- Error bars and session contours come from the joint fit, and so does the covariance between the two curves, which the residuals' error bars use (see "Shared baseline"). The scheduler still fits each ear on its own while it picks trials (`model/hierarchical.py`, `fit_joint` and `fit_balanced`; `fit/run.py`, `BALANCE`).
- Cross-ear trials, centring and thresholds, where a profile has them, enter the same solve (see "Using cross-ear trials"). The fit is then joint even with `--balance 0`.

The prior's size comes from a rough empirical-Bayes fit of $\delta$ pooled over pilot profiles, which also preferred a width of 1/8 octave to 1/12 or 1/4. Real differences are kept, but shrunk. A Gaussian prior pulls hardest on the largest differences: in simulation, an 8 dB, Q 3 peak in one ear at 600 trials per ear keeps about 55% of its L−R difference. It washes out as trials grow, but slowly.

Thicker tails may be worth trying later: a Student-t or a mixture (a narrow and a wide Gaussian) for $\delta$, in place of the Gaussian. It would pull small differences together as much as now, but leave large, well-measured ones nearly alone. The soft local pooling tried in simulation (see "Channel balance" under "Design evidence") is close to the mixture, and kept slightly more of an ear-specific peak. It hasn't been tried in the joint fit: a non-Gaussian $\delta$ needs an inner iteration (reweighting, for example) and makes the result depend on the starting point.

## Using cross-ear trials

**In brief.** Cross-ear trials say how $L_\mathrm{L} - L_\mathrm{R}$ varies across frequency, which within-ear trials can only infer from two separate contours (and the balance prior). But they also carry a bias of the listener's: in pilot data the left ear was heard several dB louder in every cross-ear comparison, while centring and thresholds found the channels balanced ("Centring sessions"). So a cross-ear trial sees the contours plus $\beta_\text{x} + c_p$: $\beta_\text{x}$ the listener's bias, shared by all their profiles, and $c_p$ the profile's own overall balance. Centring and threshold sessions see $c_p$ alone, which is what tells the two apart.

**Model** (`fit/interaural.py`; `model/hierarchical.py`, `fit_joint`). The two-ear fit ("Channel balance") gains probit rows linear in its parameters:

- Cross-ear: $P(\text{A louder}) = \frac{\lambda}{2} + (1-\lambda)\,\Phi\big((\tilde L_{e_a}(f_a) - \tilde L_{e_b}(f_b) + o_t \pm (\beta_\text{x} + c_p))/\sigma_x\big)$, + when A is in the left ear. $\tilde L_e$ is the ear's average contour, averaged over the tone's spectrum, with its mean over the reference range removed; $\lambda$ = 0.02. There's no time-order bias (see below). The session's seating deviations are left out (their spread goes into $\sigma_x$), which keeps the ear-by-ear Schur elimination.
- Centring: $P(\text{left}) = \frac{\lambda}{2} + (1-\lambda)\,\Phi\big((\tilde L_\mathrm{L}(f) - \tilde L_\mathrm{R}(f) + d + c_p)/\sigma_c\big)$, from sessions of noise at least half an octave wide.
- Thresholds: the profile's threshold fit gives $T_\mathrm{R} - T_\mathrm{L}$ averaged over the reference range, with its SD widened by 1.3 (its error bars covered about 75% in simulation), folded into $c_p$'s prior as a Gaussian observation. It needs 100 signal trials, and assumes the balance at threshold holds at listening level.
- $c_p \sim \mathcal N(0, 1.5^2)$ dB, about a driver mismatch. The reference range is 1 to 13 kHz within the measured range (where cross-ear trials are drawn). Without it $c_p$ would be relative to the fit's gauge (equal means over the whole grid), which moved it by up to about 1 dB in pilot data.
- `config --cross-ear-fit` (on by default; `--no-cross-ear-fit` turns it off). A profile with none of this data is fitted as before.

**The listener's bias.** Like the noise ("Shared noise"), $\beta_\text{x}$ is the listener's: fitted once to every headphone or IEM profile with cross-ear trials (and the setting on) together, each with its own contours, balance prior and $c_p$, with $\beta_\text{x} \sim \mathcal N(0, 10^2)$. Each profile's own fit then holds $\beta_\text{x}$ there and estimates $c_p$. The two judgment noises $\sigma_x$ and $\sigma_c$ are the listener's too, set in the same fit by maximising the Laplace evidence, one then the other, under a weak log-normal prior (median 2.5 dB, log SD 0.7). Fitting them to the contours they shape (the MAP) shrinks them, and in simulation a few dozen cross-ear trials aimed near the 50% point could be all but separable, so without the prior nothing stopped them collapsing. The result is cached in `cache/bias/`, keyed by every member's fits and rows. A profile's $c_p$ SD leaves out $\beta_\text{x}$'s uncertainty, as each fit leaves out the noise's.

**Why this model** (tests on pilot data, and simulation):

- A frequency-dependent bias, piecewise linear in $\log f$, couldn't be told from a constant, and agreed between profiles.
- Shared rather than per profile, so a headphone's own L−R can't be taken for bias. But sharing only protects the shape: a profile's constant imbalance needs its own term, $c_p$, or it bends the shape or inflates $\sigma_x$. Without centring or thresholds, $\beta_\text{x}$ and $c_p$ are separated only by $c_p$'s prior.
- No time-order bias. Giving cross-ear trials the mean of the ears' own (first interval louder) fitted far worse than none, by about 65 nats of evidence on pilot data, so the ears' bias doesn't carry across, as it wouldn't if it comes from the second burst reaching an ear that has just heard the first. A free cross-ear time-order bias came out small and the other way (second interval louder, about 0.6 dB), only about 5 nats better than none, and moved $L_\mathrm{L} - L_\mathrm{R}$ by under 0.3 dB, so it isn't fitted. The aim leaves it out too.
- With the ears fitted independently, cross-ear trials did much of the balance prior's work, and narrowed the L−R difference's error bars by about a quarter to a third with the prior on.
- In simulation (a +3 dB cross-ear bias, identical channels, 85 cross-ear and 150 centring trials): $\beta_\text{x}$ 3.3 ± 0.5, $c_p$ −0.3 ± 0.2, $\sigma_x$ 0.8 (true about 1.0), $\sigma_c$ 2.05 (true 2).

**The tonality's balance.** $c_p$ is the balance of the whole contours, features included: an ear with a deep dip that the other lacks averages lower, even with matched drivers. What the listener would call the channel balance is that of the tonality. With the features method and both ears, the report gives that instead:

$$
c_\text{tonal} = c_p - \left(m_\mathrm{L} \cdot R_\mathrm{L} - m_\mathrm{R} \cdot R_\mathrm{R}\right)
$$

$m_e \cdot R_e$ is the ear's residual averaged over the reference range as $c_p$ averages its contour, with $R_e = L_e - E_e - b_e$ taken from the uncorrected curve. With the shared baseline, the per-ear level is fitted with the shape from the points read as tonality, so a feature doesn't move it. Its variance is through the residuals' response to both ears' data, with $\Sigma$ as for the residuals (see "Shared baseline", "Between the ears") and $c_p$'s covariance with the curves from the same fit. The report's notes give $c_\text{tonal}$ and $c_p$ in one line, with what $c_p$ came from and $\beta_\text{x}$. Without a baseline (the smooth and match methods), it gives $c_p$ alone. Nothing corrects the overall balance.

## Threshold-anchored reference

**In brief.** A standard reference (diffuse field or ISO 226 at 60 phon) assumes the listener's loudness at listening level follows the standard contours. In pilot data it didn't: comparison-only loudness contours rose into the treble where every standard contour (20 to 90 phon, free or diffuse field) falls, so against `diffuse` the treble read 10 dB or more too loud, and the stiff baseline left lumps the correction cut. Threshold contours measured on the same headphones fell there about as ISO 389-7's diffuse-field threshold does. ISO 389-7's thresholds are themselves threshold measurements, so a threshold contour is the more direct thing to compare with it. With `config --threshold-fit` (off by default), threshold sessions enter the fit, and the built-in references are anchored at threshold through the listener's loudness-threshold gap $G$.

**The gap** (`fit/gap.py`). A headphone's response reaches the loudness contour and the threshold contour alike; the listener's hearing adds to each in its own way. Per profile $p$ and ear $e$, over the listener's default measured range (`config LISTENER --default-min-measured/--default-max-measured`), within the profile's own measured range and where both its loudness and threshold contours were fitted (beyond a fitted grid, interpolation would hold the end value: a profile whose comparison sessions stop at 15 kHz enters only up to 15 kHz, even if its threshold sessions go further),

$$
\hat L_{pe}(f) + \hat T_{pe}(f) = G(f) + \phi_p(f) + \nu_{pe} + \epsilon_{pe}(f)
$$

- $G$ is the listener's: piecewise linear in $\log f$, flat beyond the end knots, its level arbitrary (only its shape is used). The knots are the ends of the listener's default measured range, and 1, 2, 4, 8 and 13 kHz where they're at least a quarter octave inside it: 850 Hz, 2, 4, 8 and 15 kHz for the default range (1 and 13 kHz are too close to its ends), 850 Hz, 2, 4, 8, 13 and 16.5 kHz for a range up to 16.5 kHz.
- $\phi_p$ is the profile's own departure below 3 kHz: hats at 1 and 2 kHz that are zero from 3 kHz up, prior SD 2.5 dB. In pilot data the profiles' gaps agreed closely above 3 kHz and not quite below.
- $\nu_{pe}$ is a constant ($\hat L$'s level is arbitrary, $\hat T$'s in dBFS).
- $\epsilon_{pe}$ is the threshold's fine ripple (and anything else narrow): Gaussian, SD fitted by restricted maximum likelihood, correlated over 0.1 octave.
- $\hat L$ is each ear's own perceptual fit, $\hat T$ the profile's threshold fit, each with its covariance. Like the cross-ear bias, $G$ is fitted once to every headphone or IEM profile with 150 threshold trials, whatever its settings, cached in `cache/gap/` keyed by everything it depends on, and held fixed wherever it's used. A profile without threshold sessions still gets $G$ (with $\phi = 0$).

**In the two-ear fit** (`fit/interaural.py`, `ThresholdRows`). With `--threshold-fit`, the profile's threshold trials are rows of its two-ear fit, next to the cross-ear and centring rows:

$$
T_e(f) = T_0 + c_s - \big(\tilde L_e(f) - G(f) - \phi(f)\big) + \epsilon_e(f) \mp \tfrac{c_p}{2}
$$

with $-$ in the left ear (a louder left channel is heard sooner). $\tilde L_e$ is the ear's contour with its mean over the reference range removed, as for cross-ear trials; $T_0$ the threshold level; $c_s$ each later session's offset (prior SD 40 dB); $\epsilon_e$ the ripple, in a whitened basis (the eigenvectors of its correlation, scaled by the fitted SD, prior N(0, 1) per coefficient, so the fit's diagonal prior serves). A row's chance of the right interval is $\gamma_s + (1 - \gamma_s - \lambda)\Phi((x - \bar T_e(f))/\sigma)$ with $\gamma$, $\lambda$ and $\sigma$ from the profile's threshold fit, held fixed: the extra rows take a guess floor and a lapse ceiling per row. The thresholds' channel balance then comes from these rows, not from the observation folded into $c_p$'s prior ("Using cross-ear trials"). Starting values come from the threshold fit ($T_0$ from its level over the reference range less the gap's, $c_s$ its offsets), which keeps Fisher scoring off the plateaus the threshold model also guards against.

**Two versions of every reference.** Every reference has a comparison version and a threshold version, and the `--threshold-fit` setting of the profile using it picks one. The threshold version of the profile's own contour is $L^\ast = L - G - \phi$, so it needs the gap: without one (no profile has 150 threshold trials), `--threshold-fit` is refused, by `config` when it's set and by every command that fits the profile while it stays so. A reference with no threshold version is refused the same way.

| Reference | Threshold version |
|---|---|
| `diffuse`, `free` | Anchored at threshold (below) |
| `none` | Flat, as in the comparison version |
| CSV | Used as given in both: what it's relevant to is the user's call |
| `consensus:` | Its headphones fitted with their threshold sessions in, each less its own $\phi$ (see "Consensus and speaker references" below) |
| `speaker:` | None yet (speakers have no threshold sessions), so refused |

A headphone with no threshold sessions still has a threshold version, its loudness contour less $G$ (with $\phi = 0$), but nothing of its own at threshold went into it. That's allowed, with a warning from `config` when the setting or reference is set and in the report's Reference section for as long as it lasts, for the profile itself or for headphones in its consensus.

**References.** With `--threshold-fit`, `diffuse` is $G + \phi$ plus ISO 389-7's diffuse-field threshold as a sensitivity ($-T'_f$), `free` $G + \phi$ plus its free-field threshold ($-T_f$); each with its mean removed, and with $G$'s covariance added to $\hat L$'s in the pipeline. `--phon` is unused then. So $L - E = (L^\ast + G + \phi) - (G + \phi) - (-T_\text{diffuse}) = L^\ast + T_\text{diffuse}$: the correction aims the contour's threshold-side part at the diffuse-field threshold. Conceptually the gap is a change to the measured loudness contour, not to the reference, and that's how it's shown: the pipeline takes $G + \phi$ out of both $\hat L$ and $E$ (so $L - E$ and everything downstream is unchanged), the contour it keeps and exports (`EarCorrection.L`, with $G$'s variance added) is the threshold-referred contour $L^\ast$, and the reference drawn is the bare threshold one. The same goes for a consensus reference with the threshold fit on (its parts are drawn less $G + \phi$), and for `compare --threshold-fit`, whose members all enter as $L^\ast$ (`pinned_fits`).

**Consensus and speaker references.** A consensus's headphones are fitted with the threshold fit as the profile using it has it, whatever their own settings, so the median is never of contours of two kinds. At threshold, each headphone $m$ enters the medians as $\hat L_m - \phi_m$, and the profile's own $\phi$ is added to $E$ (with `--reference-broad measured`). Then $L - E = L^\ast - \operatorname{median}(L^\ast_m)$: $G$ is common to every member, and the soft median moves exactly with a curve added to all of them, so it cancels and its error needn't be carried. Without this each member's $\phi_m$ would reach the reference through the broad median, which is kept in full. Speakers have $\phi = 0$, and only gate the narrow part. With `--reference-broad diffuse` or `free`, the broad part (split with the members' 0.75-octave smoother) comes from that built-in reference, anchored at threshold, with $G$'s covariance in place of the median's, and the narrow part is kept as before: so features every headphone shares, the listener's own, stay in the reference, while the broad shape is measured against a standard rather than taken as the average headphone's. Without the threshold fit, the built-in broad part is the contour at `--phon`, and `config` and `report` warn.

**Report.** A *Thresholds* section, when the profile has threshold sessions: per ear the comparison-only contour (as measured, so with the gap in it), the threshold contour as a sensitivity, and with `--threshold-fit` the joint contour less the gap, the threshold-referred contour (each with its mean over the range removed, ±1 SD); then, once for both ears and centred, since they're the listener's or the profile's and not an ear's: $G$ (±1 SD) and the profile's $G + \phi$, and under it, one to a line, the psychometric spread (one per profile, both ears pooled), $G$'s rise from 4 kHz to its top knot, the ripple, and the profile's $\phi$ (the page's header counts the threshold sessions and trials; the terminal report gives them with these lines). The reference line says when it's anchored, and the terminal's channel-balance line counts the threshold trials.

**Why this model** (tests on pilot data, and simulation):

- *No fixed contour matches comparison-only contours.* Against ISO 226 at 0 to 100 phon, free or diffuse field, and ISO 389-7's thresholds, the fit improved steadily with level and never reached flat. The ISO contours only flatten about 6 dB in tilt from 20 to 80 phon, while the gap between the loudness and threshold contours' tilts was over twice that, so no listening level, however loud, accounts for it.
- *Threshold contours match the standard's thresholds.* They fell into the treble about as ISO 389-7's diffuse-field threshold does, and their peaks and dips sat at the same frequencies as the loudness contours' (the headphone and ear canal, in both), with threshold dips running deeper, as threshold microstructure would make them.
- *The gap is the listener's.* It was nearly the same on every headphone above 3 kHz, and differed below in a way room noise doesn't explain, hence $\phi_p$ rather than a per-session noise term.
- *In simulation*, a known $G$ came back within 1 dB from synthetic contours, and its 4–13 kHz rise within 4 dB from 300 comparison and 320 threshold trials.
- Even anchored, a fixed reference still cuts features every headphone shares, such as a listener's own concha resonance, which only a reference built from the listener's profiles (a consensus) leaves alone.

**Caveats.** $G$ may depend on the listening level; it isn't modelled. It's held flat beyond the listener's range, and above about 15 kHz it rests on whichever profiles have comparison sessions there. A profile's $c_p$ SD and the fit's error bars leave out $G$'s uncertainty, as they do $\beta_\text{x}$'s; the anchored reference's covariance includes it.

## Adaptive selection

**In brief.** The scheduler asks the question whose answer would most reduce the uncertainty in the contour, aims the level offset where the listener is closest to 50/50, and periodically refines the grid.

- **Candidate pairs**: up to 3 grid steps apart, or (with probability 0.25) a longer jump of up to one octave.
- **Scoring**: each candidate is scored by how much one answer would shrink the posterior variance of $L_i - L_j$. An answer is about this session's contour, so the score is the squared covariance of the $L$ and $L_g$ differences over the $L_g$ difference's variance plus the answer's noise; it falls off once the current seating is well known at a pair. The score is weighted up where $L$ bends (by 0.5 per SD of curvature, capped at 4 SD). Pairs in the same quarter-octave region as the previous trial are skipped. The pair is drawn at random from the top 8.
- **Level offset**: aims at the 50% point as the listener hears it, on this session's contour, time-order bias included, plus jitter of ±1 posterior SD of the difference (at most 4 dB). The offset is capped at 12 dB in magnitude.
- **Refits**: the contours are refitted after every answer with the noise and $\tau_\text{seat}$ fixed (about 10 ms at 8 sessions of 150 trials on a 199-point grid). The noise is the listener's ("Shared noise"), fixed for the session. Every 50 trials per ear, the contours are refitted fully and a midpoint is inserted on both sides of every point of $L$ whose second difference exceeds 2 SD, down to 1/48 octave. Every ear's block ends together, since ending only one would put the other's slow refit on the very next trial, a second pause in a row.
- **Seating spread**: $\tau_\text{seat}$ is re-estimated in the cached fit of all the trials, the first time one is wanted after a session (by `report`, `export` or the next `measure`), never within a session.

## Sweep and tone-generator marks

Two optional ways to tell the scheduler where to look:

- **Sweep** (`measure --sweep`): a slow narrowband sweep (a cluster of nine tones spread over ±1/24 octave) from 1 to 14 kHz (within the measured range) and back, 30 s each way by default (`--sweep-seconds`, 10 to 90). It runs before the first session of that `measure` run, whether or not the profile has earlier sessions; later sessions started from the end screen skip it. The listener taps at each peak or dip. Up and down taps are paired and averaged, which cancels reaction-time lag, and the grid is refined around them. If the profile already has a fit, the sweep plays through it (Q toggles it), so what's left is what the correction hasn't fixed.
- **Tone generator** (`tone`): a continuous tone or noise band, glided by hand. Marks made there are saved in the profile and refine the grid of the next comparison session that starts. Each mark is stamped with that session, so it's used once; a mark whose session was deleted counts as unused.

# From measurements to filters

**In brief.** The pipeline turns an ear's fitted contour into peaking filters in four stages:

- **Separate shape from features** (steps 1 to 3). Subtract a reference contour $E$, then fit a stiff baseline $b$ that follows everything broader than $W$ and ignores narrower bumps. The residual $R$ is what's left, with its full covariance.
- **Decide what's real** (steps 4 and 5). Split $R$ into lobes and keep those that are significant, ramping in features near the threshold rather than switching them on. Scale each kept feature by how consistently the seatings show it.
- **Set the target** (steps 6 and 7). Cut each kept feature back to zero, within caps on cuts and boosts, and fade the target out at the edges of the range.
- **Fit filters** (steps 8 to 10). Place and jointly refit peaking filters until they match the target within a tolerance in dB, add broad filters that cancel the narrow ones' effect on the broad shape, and set a preamp.

A "feature" throughout is a lobe of the residual: a region between sign changes (or valleys), described by its centre, height and half-height width.

## Pipeline

The steps run per ear. Code comments cite them by number.

1. **Reference.** $D = \hat L - E$, the relative loudness contour, where $E$ is the loudness contour a reference-correct headphone would produce, with its mean removed. Options:
    - `diffuse` (the default): `free` plus ISO 389-7:2019's diffuse-minus-free-field threshold difference $\Delta L = T_f - T'_f$ (Table 1, 125 Hz to 16 kHz, held constant beyond; the 16 kHz point is from one laboratory). It's a perceptual measure, the quantity the reference models. ISO 11904-1's acoustic diffuse- and free-field responses of the ear give nearly the same difference at the ear-canal entrance (open and blocked, 1.0 dB RMS from 389-7 over 850 Hz to 15 kHz, 2.1 dB at most: 11904-1 is 1.5 to 2.4 dB lower at 1.6 to 2 kHz and about 2 dB lower at 11 to 12.5 kHz). Its eardrum column is 5 to 6.5 dB higher from 8 to 12.5 kHz, which 389-7 contradicts.
    - `free`: the negated ISO 226 frontal free-field contour at 60 phon (configurable).
    - Anchored at threshold (`--threshold-fit`, "Threshold-anchored reference"), `diffuse` and `free` are ISO 389-7:2019's diffuse- and free-field thresholds $T'_f$ and $T_f$ instead (Table 1, 125 Hz to 16 kHz, $T_f$ to 18 kHz; $T'_f$ at 18 kHz is $T_f$ less $\Delta L$ at 16 kHz; ISO 226's threshold below 125 Hz; held constant above 18 kHz). Where they overlap, $T_f$ is ISO 226:2003's threshold, but ISO 226 stops at 12.5 kHz, and extrapolating it would fall from 12.5 to 16 kHz, where $T_f$ rises 28 dB.
    - Above 12.5 kHz the 60-phon references still extrapolate ISO 226's contour linearly in $\log f$ from its last two points, which is a rough guess.
    - `none`.
    - A CSV of a loudness contour (`freq_hz,db` rows).
    - A consensus of other profiles' raw contours (see "Consensus reference").
    - One or more speaker profiles' contours (see "Speaker reference").

    A consensus or speaker reference can take its broad shape from `diffuse` or `free` instead of its own (`--reference-broad`). The correction never reaches past what the reference covers: the correction range is clipped to it, as to the fit's own grid.
2. **Baseline.** A penalised cubic B-spline in $\log_2 f$ with knots every $2W$. The curvature penalty sets its stiffness; it scales as $W^4$ (0.1 relative to the data weight at $W = 1$ octave), since a smoothing spline's length scale goes as the penalty's fourth root. By default (`--baseline joint`) it's the posterior mean of the tonality under a model in which each point is tonality plus either noise or a feature, which moves smoothly with the data instead of tipping between two readings (see "The joint baseline"). `--baseline robust` fits it instead by iteratively reweighted least squares: Huber weights to convergence, then Tukey bisquare, so features don't drag it. That smoother is linear in the data, so the residual's covariance follows exactly, but near the edge between two readings of a broad region it can tip (see "Known limitations"). By default the two ears share one baseline, each with its own level (see "Shared baseline").
3. **Residual.** $R = D - b$, with its full covariance $\Sigma_R$.
4. **Features.** $R$ is split into lobes between sign changes, and a lobe is split again at any valley no deeper than half the smaller peak on either side. Then:
    - A lobe narrower than 1/2 octave at half height is *narrow*. It's kept if at least two adjacent points exceed $k$ SD ($k = 2$). A lobe that runs off an end of the grid while still above half height has only a lower bound on its width (the rest of it, perhaps its peak, wasn't measured), so it's narrow only if the whole lobe spans less than 1/2 octave. Otherwise a broad excess rising into the top of the range reads as a narrow peak at the edge.
    - A wider lobe is *broad*. It's kept if its mean exceeds $k_\text{broad}$ times the SD of that mean ($k_\text{broad} = 2.5$).
    - Features whose half-height core lies wholly outside $[f_\text{lo}, f_\text{hi}]$ are dropped. One that straddles an end keeps its part inside, and the taper fades the rest. (Testing the extreme instead dropped all of a lobe whose peak was beyond the range, however much of it was inside.)

    **Soft rejection** (`--soft-margin`, $w_\text{soft} = 0.5$ by default; 0 for the plain test). A feature whose statistic is within $w_\text{soft}$ SDs of $k$ (or $k_\text{broad}$) is partly corrected, by a smooth step from 0 at the threshold minus $w_\text{soft}$ to 1 at the threshold plus $w_\text{soft}$, so it doesn't appear or vanish as its statistic crosses the threshold. The statistic for a narrow feature is the smaller $\lvert R\rvert/\text{SD}$ of its best two adjacent points, which is the quantity the plain test compares with $k$. A partial feature gets a filter once its target passes the filter fit's tolerance.

    **Inside broad regions.** A broad lobe that isn't corrected as a whole (because it's kept as tonality, the default, or because it isn't significant) can still carry narrow features, so it's searched again:
    - It's searched together with the same-sign pieces it was split from at a valley that stays clear of zero (beyond $k$ SD), so the flank beside a narrow dip isn't taken for a feature of its own.
    - The region's residual is taken against a Gaussian-weighted local linear smooth over the region alone (FWHM 1/2 octave; local linear, so it doesn't lag at the region's ends), and every lobe of that is given the narrow test.
    - Features found this way are corrected against the local smooth, with its (smaller) error bars, and checked for consistency the same way. The report's residual band is still the residual's own SD.
5. **Seating.** With two or more sessions, each kept feature's level over its half-height core is taken in every session's contour $L_g$. The feature is corrected to the median session's level (sessions weighted by precision), as a share of its level in $L$, and dropped if that share is under 20% (most seatings show little of it). A resonance only some seatings have sits lower in $L$ than in those seatings, so the share can be above 100%. The model has already shrunk the sessions together as far as the data allow, so there's no significance gate and no abrupt switch at a p-value; the share stays near 100% when they agree. `--no-seating` turns the scaling and dropping off. A Gaussian deviation can shrink an on-or-off resonance toward the average, which criterion 11 tests.

    The report gives two numbers per feature, even with one session:
    - The SD of its average level, which decides whether it's real.
    - The spread between seatings, which says how far off the correction will be on a typical seating. It's the RMS of each session's difference from the average level, with that difference's posterior variance included, since the posterior means alone are shrunk together.
6. **Target.** $C = -R$ over kept features, with cuts limited to 12 dB. Boosts are capped at +6 dB, for narrow features (often fit-dependent cancellations) and broad ones alike; the two caps can be set apart. With `--broad-strength` above 0, the broad part is scaled by that share (up to 100%). At 0, the default, broad features aren't in the target at all. Where a cap takes more than `--fit-tolerance` off the target within the correction range, `report` notes the stretch, with the correction wanted and applied at its most-clipped point, and warns at the top of the page that some corrections are limited.
7. **Taper.** $C$ fades to 0 with a raised cosine over up to 1/3 octave beyond $[f_\text{lo}, f_\text{hi}]$, limited by the measured margin.
8. **Filters.** On a 1/96-octave grid, in plain dB: greedily place a peaking filter on the largest error (Q from its half-height width), then refit all filters jointly with bounded least squares over $(\log F_c, \text{gain}, \log Q)$.
    - Bounds: $F_c$ within $[f_\text{lo}, f_\text{hi}]$, Q 0.7 to 16, gain at most 12 dB in magnitude.
    - Stop when no point within $[f_\text{lo}, f_\text{hi}]$ is off by more than `--fit-tolerance` (default 0.5 dB), or the band budget (default 24 per channel, at most 128) is used up. The stop leaves out the fade beyond the range, where no filter can be centred.
    - Filters under 0.5 dB are dropped and the rest refitted.
    - The least squares also covers a guard band of zeros beyond each end of the grid (1 octave, within 20 Hz to 20 kHz), so a filter's skirt beyond what was measured isn't free. The stop doesn't look there. Without it, a fit to a steep edge at the top can leave several dB of boost above the measured range, which also sets the preamp.
    - The target's uncertainty has already been dealt with in deciding the target, so the filters just reproduce it.
    - The budget is spent on the largest errors first. With tonality kept, up to 4 bands (at most half) are held back for step 9, so narrow corrections give way first, smallest first. If the budget binds, the frequency ranges still off by more than the tolerance are reported.
9. **Tonality compensation** (the default). Broad peaking filters (Q at most 1.5, at most 4 of them, from the bands held back in step 8) are fitted to the negative of the narrow filters' own response, smoothed over $W$. The corrected response then keeps the original broad shape to within about 0.5 dB. Filters at nearly the same frequency and Q are merged.
10. **Preamp.** $-\max(0, \text{peak}) - 0.5$ dB, where the peak is the highest point of the combined response from 20 Hz to 20 kHz. It's one value for both channels, which keeps the L/R balance.

## Shared baseline

**In brief.** The baseline is meant to capture the headphone's broad tonality, and that shouldn't differ between the ears. Fitted per ear, it can read the same region differently in each: one ear's broad treble excess goes into its baseline while the other's narrower resonance in the same region stands out of its own, and the two corrections then look quite different. So by default (`config --shared-baseline`) both ears are fitted with one baseline shape, and each ear has a level of its own. The reading of a region can still be wrong, but both ears now get the same one.

**Model.** The two ears' $D$ are stacked, and one spline (step 2's basis, over the union of the two grids) is fitted to all their points at once, with a free level for the right ear, since each ear's level is a gauge. The robust fit is unchanged otherwise: the same weights per point, the same Huber and Tukey passes, with the stiffness relative to all the data, so two identical ears give each ear's own baseline. The joint baseline is likewise the posterior mean over the shared coefficients and the level, with a flat prior on the level. The baseline itself doesn't change shape between the ears; there's no per-ear tilt either (see "Shared baseline" under "Design evidence").

**Residual covariance.** Each ear's residual now moves with the other ear's data too: $R_e = D_e - b_e(D_e, D_o)$, so to first order $\mathrm{d}R_e = (I - J_{ee})\,\mathrm{d}D_e - J_{eo}\,\mathrm{d}D_o$, with $J$ the stacked smoother (robust) or the stacked Jacobian (joint, averaged by default; see "The joint baseline"). The residual's covariance is the ear's block of $(I - J)\,\Sigma\,(I - J)^{\mathsf T}$ over both ears' points stacked, where $\Sigma$ holds each ear's $\Sigma_D$ and the covariance between the ears' $D$ (see "Between the ears" below). Each session's contour adds the other ear's deviation in the same session, $-J_{eo}\,u_{o,g}$, and its covariance, with the same cross-ear terms (the sessions' own deviations taken as independent between the ears). For a session the other ear doesn't have, the other ear's average stands in, with its covariance.

**Between the ears.** The two ears' errors aren't independent, and $\Sigma$'s cross-ear block carries what's known of that:

- **The curves.** The two-ear fit ("Channel balance", "Using cross-ear trials") couples the ears through the balance prior and any cross-ear, centring and threshold data, and keeps the covariance between the two curves (each in its own gauge), and each curve's covariance with $c_p$. On real profiles the same-frequency correlation was +0.3 to +0.5.
- **A consensus member's own curve.** It is in its own reference too ($E = A G^{\mathsf T} L + \dots$, the weights held fixed), so $D$ moves with $L$ as $I - A G^{\mathsf T}$, in both ears.
- **A shared anchor.** Anchored at threshold, both ears' references carry the same gap, so its error is common to them: directly for an anchored built-in reference, and through its smoothed broad part for a consensus or speaker reference with a built-in broad shape.

Left out: the covariance between the ears of the other members' curves (in a consensus) or of a measured broad median. The averaged Jacobian's perturbations are drawn from the whole $\Sigma$. On real profiles, against a bootstrap drawn from the same $\Sigma$, the residual's SD came out at 0.93 to 1.00 of it (median per profile). Taking the cross-ear block into account changed the treble error bars by up to −40% (mostly narrower: the ears' errors move together, so the shared baseline's error cancels more), and moved a few corrections by 1 to 2 dB.

**Where it applies.** Everywhere a profile's baseline is fitted with the features method: its own ears and the profile comparison. The smooth and match methods have no such baseline and are unchanged. A single ear on its own (as in the one-ear simulations) has its own baseline. `--no-shared-baseline` gives each ear its own, which also takes up broad differences between the ears. That may be useful with a fixed reference, where an ear's broad offset could come from the listener's own HRTF and shouldn't be corrected.

**What it decides.** The shared shape follows the ear with the smaller error bars where they differ. So where one ear's broad excess is better measured, both ears take it as tonality. Whether that region is tonality or a feature is a separate question from whether the ears agree.

## The joint baseline

**In brief.** The robust baseline makes a hard choice for a broad region far off the reference: follow it as tonality, or reject it as a feature. Near the edge between the two, small changes in the data or the error bars can tip it from one to the other (see "Known limitations"). The joint baseline (the default; `config --baseline robust` for the other) replaces the choice with an average: the posterior mean of the tonality under a model in which each point is tonality plus either noise or a feature. The baseline then moves continuously with the data and the error bars. Everything downstream is unchanged, except that the baseline is nonlinear in $D$.

**Model.** On the fit's grid (both ears' points stacked, with the baseline shared; see "Shared baseline"), $D_i = b(x_i) + e_i$, with $b = B\theta$ the robust baseline's spline (knots every $2W$). Each point is tonality plus the fit's error, or that plus a feature:

$$
e_i \sim (1 - \pi)\,\mathcal N\!\left(0,\; \mathrm{SD}_i^2 + \sigma_\text{floor}^2\right) + \pi\,\mathcal N\!\left(0,\; \mathrm{SD}_i^2 + \sigma_\text{floor}^2 + \sigma_\text{spread}^2\right)
$$

with $\pi = 0.4$, $\sigma_\text{spread} = 8$ dB and $\sigma_\text{floor} = 0.5$ dB.

- The curvature prior on $\theta$ is the robust baseline's stiffness (0.1 relative to the data weight, scaling as $W^4$), but taken at a fixed SD of 1.1 dB (typical of real fits) rather than at the fit's own, so it's fixed in dB. Level and slope are free.
- As in the robust fit, each point is weighted by the width it stands for, in initial grid steps, and only the SDs (not the correlations) of $\Sigma_D$ are used.
- The floor is the tonality's own ripple. Without it, whether a block is shape or feature turns on its misfit in SDs, which moves fast with the error bars' scale.

**Inference.** The tonality has only a handful of coefficients (5 at $W = 1$, 9 at $W = 1/3$), so the posterior mean is integrated directly, by importance sampling over fixed draws (4,000 per proposal, seed fixed):

- Five rounds of proposals (multivariate t, 4 degrees of freedom). The first is centred on the Huber fit and as wide as the posterior with the likelihood raised to the power 0.01; each later one is matched to the moments of the posterior at a higher power (0.03 up to 1), 1.5 times wider.
- Where a block sits far off the reference, the posterior has several narrow modes far apart (one per reading) that no single proposal covers. So the modes are also found by Newton's method from 16 starts (the Huber fit, the robust fit, and the best draws, chosen farthest-first), and each mode within 20 nats of the best (by Laplace evidence) gets a proposal of its own, its Laplace covariance 1.3 times wider.
- Every draw is weighted against the mixture of all the proposals (multiple importance sampling).
- Nothing is resampled, so the estimate is a smooth function of the data, except where a mode is found or not: that changes only the proposal, and moves the estimate only by its Monte Carlo error.
- It takes about 0.3 s per ear, so it isn't cached on disk (the averaged Jacobian below adds about a second per profile).

**Residual covariance.** The residual is $R = D - \hat b$, with covariance $(I - J)\,\Sigma_D\,(I - J)^{\mathsf T}$ to first order, and each session's contour is $R + (I - J)\,u_g$. Unlike the robust fit's, which holds its final weights fixed, $J$ includes how the reading itself moves with the data, so where the baseline is sensitive the residual's SD changes, and features there need to be larger (or smaller) to count.

- **The local Jacobian** is exact for a posterior mean: $J(D) = \operatorname{Cov}\!\big(b,\ \partial \log p(D \mid c)/\partial D \;\big|\; D\big)$, from the same weighted draws. But it's the response to an infinitesimal change. Where points sit near the edge between tonality and feature, it can be much steeper or flatter than the response to a change the size of the data's own error, which is what the covariance is about. On real data it was up to twice the residual's actual SD, and in places 0.6 of it.
- **The averaged Jacobian** (the default, `config --baseline-error averaged`) is $\bar J = \mathbb E_\varepsilon\big[J(D + \varepsilon)\big]$ with $\varepsilon \sim \mathcal N(0, \Sigma)$ over both ears (see "Shared baseline"): the baseline refitted to 32 fixed, independent perturbations of the data, each with 500 importance draws per proposal (their Monte Carlo error averages out across the refits) and the data's own error bars. It adds about a second per profile. `--baseline-error local` uses $J(D)$.

The baseline model takes the points' errors as independent, but $\Sigma_D$'s are smooth and correlated across frequency, so its posterior is overconfident about the baseline's level and tilt: a slow error in $D$ looks to it like many points agreeing. $J$ carries the whole $\Sigma_D$, so the residual's covariance doesn't share that. It's also why the residual's SD is larger where the data sit off the baseline: where they're tonality, the baseline moves with their error and much of it cancels in $D - \hat b$, and where they're feature, the baseline is set by other points (with a shared baseline, often the other ear), and nothing cancels.

**Report.** The baseline is drawn with its SD from the data's error, $\sqrt{\operatorname{diag}(J\,\Sigma_D\,J^{\mathsf T})}$ (plus the other ear's part, for a shared baseline), with whichever $J$ is in use; the robust and smooth baselines are drawn the same way with their smoother. That's the error the residual carries from it, typically two to three times the posterior SD. A corrected feature where the posterior SD exceeds 1 dB is flagged in both reports: part of it may be tonality, or the other way round.

The validation results, and the designs tried first, are under "Joint baseline" in "Design evidence".

## Settings

Every setting but the channel balance, the cross-ear and threshold fits and the measured range is downstream of the cached perceptual fit, so changing it needs no new trials. The measured range decides where new trials go, and changes nothing until then: the default correction range follows what the sessions cover. The balance changes the joint fit of the two ears, which is quick and cached separately. Settings are stored per profile (`flatiron config`) as only the values that differ from the defaults, so improved defaults reach existing profiles.

The listener has settings of their own, with names no profile setting shares: `--default-min-measured` and `--default-max-measured`, the measured range their profiles use unless they set their own. `config`'s one positional argument is a profile or a listener, and the settings given decide which: listener settings take a listener (`config dad --default-max-measured 12k`), or none for the current one, and profile settings a profile, or none for the only one. A profile named with a listener setting is refused with a hint, and the two kinds can't be changed in one call. A change to the listener's range lists what moved in each of their profiles (the measured and correction ranges). With no options, `config` shows the profile's settings, with each end of the measured range marked as its own or the listener's; given a listener, or with no name and no single profile, it shows the listener's. `--reset` takes listener settings by name, and `--reset all` resets the listener's when the name is a listener's and not a profile's.

`config -h` lists the options in groups, most-used first, and `config` lists the settings in the same order:

| Setting | Default | `config` option |
| --- | --- | --- |
| **Reference** | | |
| Reference; listening level | `diffuse`; 60 phon | `-r`/`--reference` (`diffuse`, `free`, `none`, a CSV, `consensus:A,B,…`, `speaker:A[,B]`); `--phon` |
| Threshold sessions in the fit; references anchored at threshold | off | `--threshold-fit`, `--no-threshold-fit` (see "Threshold-anchored reference") |
| A consensus or speaker reference's broad shape | `measured` | `--reference-broad measured`, `diffuse` or `free` |
| **Features and correction** | | |
| Max feature width $W$ | 1 octave (1/3 to 2) | `-w`/`--width` |
| Significance $k$, $k_\text{broad}$ | 2, 2.5 SD | `-k`/`--k-narrow`, `--k-broad` |
| Broad correction strength | 0% (off: tonality kept) | `--broad-strength` |
| Method | `features` | `--method features`, `smooth` or `match`; `--smooth-width` |
| Soft rejection margin $w_\text{soft}$ | 0.5 SD (0: all or nothing) | `--soft-margin` |
| Seating step | on | `--seating` / `--no-seating` |
| Baseline | `joint` | `--baseline joint` or `robust` (only the features method has one) |
| The joint baseline's error | `averaged` | `--baseline-error averaged` or `local` (see "The joint baseline") |
| One baseline for both ears | on | `--shared-baseline` / `--no-shared-baseline` |
| **Frequency ranges** | | |
| Listener: default measured range | 850 Hz to 15 kHz | `config LISTENER --default-max-measured`, `--default-min-measured` |
| Measured range (this profile's ends) | the listener's | `--max-measured`, `--min-measured` (see "Frequency grid") |
| Correction range $[f_\text{lo}, f_\text{hi}]$ | 0.2 octave inside the measured range (or what the sessions cover, if narrower): 976 Hz to 13.1 kHz | `--max-corrected`, `--min-corrected` (Hz, or kHz with a `k`: `12.5k`) |
| **Managing settings** | | |
| Reset; checkpoint; sessions and pooled profiles | all of this profile's sessions | `--reset NAME,…`; `--checkpoint` (see "Checkpoints"); `--sessions ID,PROFILE,…` (see "Pooling") |
| **Perceptual model** | | |
| Channel balance | 1 (scale on 1.5 and 3 dB; 0: off) | `--balance` |
| Cross-ear trials, centring and thresholds in the two-ear fit | on | `--cross-ear-fit`, `--no-cross-ear-fit` |
| **Filters** | | |
| Band budget | 24 per channel (at most 128) | `-b`/`--bands` |
| Filter fit tolerance | 0.5 dB | `--fit-tolerance` |
| Boost caps; cut cap | +6 narrow, +6 broad; −12 dB | `--max-boost-narrow`, `--max-boost-broad`; `--max-cut` |
| **Consensus and speaker reference tuning** | | |
| A consensus's prior on the listener's narrow structure; coupling | ×1; 1 dB | `--consensus-prior`; `--coupling` |
| A speaker's colouration (a consensus's speakers, or a speaker reference) | `auto` | `--speaker-colouration` |
| With speakers in a consensus: gain window; SD of the headphones-only share | 0.3 octave; `auto` | `--speaker-window`; `--gain-sd` |

`config` with no options lists every setting, starred where changed. `--reset NAME,NAME` returns the named settings to their defaults; it also takes `sessions`, `checkpoint`, and `all` (every setting, the measured range included, and the session selection, but not the checkpoint, which has to be named). `--reset` can't be combined with any other change, which catches a reset and a change meant for different profiles or settings.

Some combinations are refused:

- `--method smooth` needs `--broad-strength` 0.
- `--smooth-width`, `--consensus-prior` and `--coupling` need the setting they modify; `--speaker-window` and `--gain-sd` need a speaker in the consensus, and `--speaker-colouration` a speaker in the consensus or a speaker reference.
- A speaker reference lists only speaker profiles, and never the profile it's the reference for.

`config` refuses `--threshold-fit` where the profile or its reference has no threshold version, and warns where a headphone has no threshold sessions (see "Threshold-anchored reference"); without it, it warns when a consensus or speaker reference takes a built-in broad shape (`--reference-broad diffuse` or `free`), since comparison-only contours often don't follow the standard ones. `--phon` shows as unused where nothing uses it (an anchored reference, a consensus or speaker reference with its own broad shape).

`--shared-baseline` is on by default, so it isn't refused with the smooth or match method; it just has no effect there.

Limits: $W$ 1/3 to 2 octaves, `--balance` 0 to 10, `--soft-margin` 0 to 2 SD, `--consensus-prior` 0 to 10, `--coupling` 0 to 6 dB, `--speaker-window` 0.1 to 1 octave, `--speaker-colouration` 0 to 6 dB, `--gain-sd` 0.05 to 2, `--smooth-width` 1/8 to 1 octave, `--fit-tolerance` 0.1 to 6 dB, `--broad-strength` 0 to 100%, 1 to 128 bands, and $f_\text{lo}$ below $f_\text{hi}$.

The correction range can only move within the measured grid, and the tone type is fixed when the trials are collected. Features wider than about an octave are only as well constrained as the longest jumps (1 octave).

## Checkpoints

`config --checkpoint` fixes the current filters per ear. Later fits run the pipeline on the corrected contour ($\hat L$ plus the fixed filters' response) and only add filters for what's still significant, within the bands left over. This holds whatever the settings become. `--reset-checkpoint` drops it. The usual use is to checkpoint before a verify session, so its results add to the filters that were verified instead of reshuffling them.

## Pooling

`config --sessions THIS,OTHER` includes another profile's trials in this profile's fits: the same headphones measured with a different tone type, for example. `--sessions` takes a comma list of session ids and profile names; a profile name stands for all of that profile's sessions, new ones included, so the list can also mix a few of this profile's sessions with all of another's. The model already accounts for each trial's tone, so the sessions pool directly. They stay in their own profile, and new sessions there are included as they're run. Each pooled session is one more group in the fit, and the newest session's grid is the one the fit uses. Comparison sessions still adapt to the profile's own trials only. `--reset sessions` goes back to this profile's own sessions, all of them.

## Measurement context

Flatiron treats EQ as three layers: any system EQ active while measuring, the correction Flatiron fits, and an optional preference layer the user owns.

- **Active EQ is known, not measured.** A session can record the system EQ in effect (`measure --active-eq`, as APO text, with an optional `--eq-note`). Its power gain over each burst's spectrum (sampled as the fit models the tone: flat in Hz across a noise band, uniform in FM phase for a warble, the centre for a tone) enters the model as a known offset, so $\hat L$ always describes the raw headphone. A narrow filter's effect on a band isn't its value at the centre: a Q 15 bell of +6 dB raises a 1/12-octave noise band at its centre by 4.9 dB, and a 1/24-octave warble by 4.6.
- **TinCan is read, not declared** (`tincan_live.py`). Declaring the EQ by hand is easily forgotten, so every comparison, threshold and centring session checks TinCan at every burst. TinCan makes its sink ("tincan") the default while it runs, and writes its state (pass-through, the A and B lists of loaded presets and which are active, which list is heard, the preamp mode) to `$XDG_STATE_HOME/tincan/state.toml` on every change. When Flatiron's output follows the default sink (the default device, not a named hardware one) and that sink is TinCan, the EQ is the heard list's active presets from `$XDG_DATA_HOME/tincan/presets/`, in each channel, at the sink's sample rate (from `pactl`), then TinCan's preamp, computed as TinCan does (match bypass: minus the power average over both channels at 480 log-spaced points from 20 Hz to 20 kHz; safe: minus the peak; or the manual value). The preamp counts here, unlike `--active-eq`'s: a threshold depends on the absolute level. Each burst's gain is recorded as above (comparison sessions in `eq_gain_a`/`eq_gain_b`, threshold sessions in `eq_gain`, centring sessions in `eq_gain_l`/`eq_gain_r`), and the session's `eq_context` keeps every state seen, with the preset files, in order. The files are re-read only when the state file, a loaded preset's file or the sample rate changes (a `stat` and a `pactl` call per burst, about 10 ms). Threshold bursts are aimed at the estimate with the EQ's gain taken off, and centring bursts' level differences with the EQ's, so the adaptive placement isn't thrown off. When TinCan is on at the start, a screen says so before the session (rechecked every second, so putting TinCan in pass-through there shows straight away), and a change mid-session is announced. `--active-eq` is refused while TinCan is on, since it would most likely describe the same EQ. Not visible from outside: a preset's unsaved edits in an open edit window, which TinCan plays instead of the file. On macOS TinCan's files are in `~/Library/Application Support/tincan/` unless the XDG variables are set (TinCan's own rule), but there's no `pactl` to give the sink's rate or name, so TinCan isn't read there yet.
- **The sample rate matters above 8 kHz.** TinCan designs its biquads at its sink's rate, which follows PipeWire's graph rate: 48 kHz by default, but 96 kHz while something else plays at 96 kHz. The same presets differ by up to 1.75 dB between the two above 8 kHz (bilinear warping).
- **Export modes.** *Correction only* (the default): filters to stack after the existing EQ or in their own instance. *Merged* (`export --merge FILE`, or `--merge L=FILE --merge R=FILE` for a preset per channel): the preference layer's APO text first, then the correction sorted by frequency, with the preamp computed over both.

# Several headphones on one listener

**In brief.** A feature every headphone shows on this listener is probably the listener's own (pinna, concha, canal, hearing) and shouldn't be corrected. A feature only one headphone shows probably belongs to that headphone. Flatiron uses that in two tools. The consensus reference is built on a robust average of several profiles' contours, the *soft median*; the profile comparison forms no average at all:

- **Profile comparison** (`flatiron compare`) shows the profiles' contours and their broad and narrow parts overlaid, and shades where they differ most. It fits no filters and subtracts no reference, though it can draw them alongside.
- **Consensus reference** (`config -r consensus:…`) uses a consensus of profiles' contours in place of the fixed reference $E$: their broad shape in full, and as much of their shared narrow structure as is believed to be the listener's, so that isn't corrected. Speakers listed with them decide how much that is.
Profiles of kind `iem` can't be part of a consensus. They lack the pinna and concha, so a peak they lack says nothing about whether it's the listener's.

## Grids

Each fit stays on its own grid of about 100 to 110 points, and detection and the soft median's misfit are computed there. Interpolating a fit onto a finer grid adds no measurements: the new points are mixes of their neighbours, so a 399-point contour still holds only about 106 independent values. Treating those points as separate data would make the two-point rule meaningless and the error bars too small (see "Grid" under "Design evidence").

Shared contours such as the consensus live on a common 1/48-octave grid, the finest any fit uses, over the intersection of the measured ranges, and meet a profile on that profile's own grid through $A_p$. The profile comparison is drawn on the common grid. The between-headphone spread $\tau_\text{hp}$ and Cochran's Q are also computed there, point by point from the interpolated contours and variances, so correlated neighbours in the strip below aren't separate evidence. The 1/96-octave grid is used only for the filter fit (with the target and response contours it produces).

## The soft median

**In brief.** The consensus is a robust, smooth average of the profiles' contours: close to a precision-weighted mean where they agree within their error bars, and close to a median where one is far off. Each profile also gets a constant offset, fitted robustly so that one headphone's treble difference doesn't shift its whole contour.

The consensus $m(f)$ minimises a robust misfit across profiles plus a smoothness penalty across frequency:

$$
m = \operatorname*{arg\,min}_m \; \sum_p \sum_i w_{p,i}\, h\!\left(\frac{\hat L_{p,i} - \alpha_p - (A_p m)_i}{\sigma_{p,i}}\right) + \kappa \left\lVert \nabla^2 m \right\rVert^2
$$

- $\alpha_p$ is profile $p$'s constant offset, fitted with $m$ by the same loss, the offsets summing to zero.
- $i$ runs over profile $p$'s own grid points. $w_{p,i}$ is the octave width each point covers relative to 1/24 octave, so a point at the usual spacing counts as one measurement and a refined region doesn't count for more just because it has more points. The curvature penalty is scaled to that same unit; against raw octave widths it would smooth about 24 times too hard.
- $h$ is the pseudo-Huber loss with unit scale, $h(z) = \sqrt{1 + z^2} - 1$: quadratic for small misfits, linear for large ones. That is the "soft" part.
- $\sigma_{p,i}^2 = \mathrm{SD}_{p,i}^2 + \tau_\text{hp}^2$, where $\mathrm{SD}_{p,i}$ is $\hat L_p$'s SD at point $i$. Measurement noise alone would overweight the most-measured profile.
- $\tau_\text{hp}$ is one value per ear and profile set: the median across frequency of the per-frequency DerSimonian–Laird estimates, floored at 0.5 dB. A separate estimate at each frequency would let a headphone's own peak inflate the tolerance at that peak, and the soft median would then act like a mean exactly where it most needs to be robust.
- $\nabla^2$ is the second difference across the common grid, and $\kappa$ uses the same curvature penalty as the perceptual fit's smoothness prior, so $m$ is no smoother than the data it comes from.
- It's solved by iteratively reweighted least squares.
- $m$'s covariance carries each profile's full covariance through the final weights. With $\Omega_p = \operatorname{diag}(w_{p,i}/\sigma_{p,i}^2)$ and $H$ the final system matrix,

    $$
    \operatorname{Cov}(m) = H^{-1}\left(\sum_p A_p^{\mathsf T}\, \Omega_p\, \Sigma_p\, \Omega_p\, A_p\right) H^{-1}.
    $$

    Per-frequency weights alone ignore the correlation between neighbouring points and make the SD too small (see "Grid" under "Design evidence"). This treats the final weights as fixed, which criterion 10 tests.

With only two profiles, the consensus is their precision-weighted mean, and the report says so.

## Comparing profiles

`compare A B C …` overlays two to eight profiles' raw contours and their broad and narrow parts per ear, and shades where they differ most. It fits no filters and measures nothing against a reference, though it can draw references beside the contours, consensuses among them.

**Settings.** `compare` ignores every profile's own settings, so every profile is on the same footing: each takes the defaults, or what's given on the command line for this run only. It takes `config`'s flags, with the same meanings, for those that change what it draws: `--threshold-fit`, `--reference-broad` and `--phon` (for the references), `--balance` and `--cross-ear-fit` (for the fits), and the consensus and speaker reference tuning (`--consensus-prior`, `--coupling`, `--speaker-colouration`, `--speaker-window`, `--gain-sd`). The tuning flags are refused, as in `config`, without a consensus (or speaker) reference for them to apply to. Its own settings are the ear (`--ear L`, `R` or `both`), `--broad-spread`, `--include-kind` and `-r`. What a profile's fit is made of, its sessions and pooling, is its own.

**Inputs.** Each profile's perceptual fit, $\hat L_p$ with its covariance, from its own sessions and pooling: the comparison-only fit by default. With `--threshold-fit`, each profile's fit with its threshold sessions in instead, less the listener's gap $G + \phi_p$ (the threshold-referred contour $L^\ast$, `pinned_fits`; see "Threshold-anchored reference"). A speaker has no threshold sessions and takes $G$ alone, so it stays comparable with the headphones; a headphone without threshold sessions is allowed, with a warning, as in a profile's own fit. It's refused while there's no gap. Profiles that share trials through pooling get a warning, since they'll agree more than separate measurements would.

**What's reported, per ear** (side by side in the HTML page):

1. **Aligned contours.** Each raw $\hat L_p$, with no reference subtracted, with ±1 SD bands, shifted by a constant offset that makes its precision-weighted median difference from the counted profiles' pointwise median zero (iterated, the counted profiles' offsets summing to zero). The median is used for alignment only, and isn't drawn. A mean-based alignment would be pulled by a treble difference in one headphone. Broad tonal differences stay visible here and in the broad parts.
2. **Broad and narrow parts.** Each profile's broad part $B_p = S_p\hat L_p$ and narrow part $N_p = (I - S_p)\hat L_p$, with the 0.75-octave split a consensus reference uses (see "Consensus reference"), with ±1 SD bands, overlaid in two panels, broad above narrow. The broad parts are aligned with the same offsets as the contours, and drawn at their level. Whatever the headphones and speakers share in the narrow parts is what a consensus reference can keep.
3. **Where they differ most.** Two strips on the common grid, each under its panel, also printed as frequency ranges. The broad one shades where the counted profiles' aligned broad parts span more than `--broad-spread` (default 4 dB) from highest to lowest. The broad parts are tonality, which always differs between headphones, and their error bars are small (smoothing averages the noise), so a significance test shaded most of the range; what matters is where the differences are largest. The narrow one shades where the narrow parts differ beyond their error bars (Cochran's Q, $p < 0.01$).
4. **Spread.** The between-profile spread $\tau_\text{hp}$ of the aligned contours, as the consensus estimates it.

**References** (`-r REF`, repeated for more: `diffuse`, `free`, a CSV of `freq_hz,db` rows, `consensus:A,B,C` or `speaker:A[,B]`). Drawn in the first panel beside the contours, which are still raw (against flat), each in the version `--threshold-fit` picks (see "Threshold-anchored reference"). Each is aligned the way an uncounted profile is, by the weighted median of its difference from the counted profiles' aligned median.

- `diffuse` and `free` are at `--phon`, or with `--threshold-fit` at threshold, as a sensitivity (the anchored references with the gap taken out, which is how `report` draws them). A CSV is drawn as given.
- A consensus or speaker reference is built as for a profile's own fit, with the run's settings, and the same cache entries. Its members are of one listener (bare names are the listener's that another name gives, or the current one's), whichever listeners the compared profiles are from; they needn't be among the profiles compared. At threshold, no profile adds its own $\phi$ back, so the consensus is drawn less $G$: the soft median of the members' $L^\ast_m$, which is what `report` draws for a profile using it. The terminal and the page give, per reference, what `report` gives about it: the share kept at 2, 4, 7 and 11 kHz, the speakers' values, the warnings for one or two headphones, and the headphones without threshold sessions.
- `none` is refused: contours are always shown against flat.

Profiles of kind `iem` and `speaker` are drawn dashed and don't count toward the alignment, the spread or the strips unless `--include-kind iem` (or `speaker`). They're aligned against the counted profiles' median without moving it. With fewer than two profiles of a counted kind, all of them count, and the report says so.

Raw contours are compared, not residuals: each profile's baseline makes its own decision about what to reject, so residuals disagree more than the raw contours do.

## Consensus reference

**In brief.** `config -r consensus:A,B,C` uses a consensus of the listed headphones' raw contours as $E$, in place of a fixed reference (pipeline step 1). Each contour is split into a broad part and a narrow part, and each part gets its own soft median. The reference keeps the broad median in full, and only as much of the narrow median, $\eta(f)$, as is believed to be the listener's own: much of it where the headphones agree and the listener's ear has narrow structure (the treble), little of it low down or where they disagree. Speakers listed in the consensus don't enter either median. They only decide how much of the headphones' shared narrow structure is kept, so a feature every headphone shows but no speaker does is taken out of the reference and corrected. Every later step is the same, including the baseline.

$$
E = m_B + \eta \cdot m_N
$$

1. **Raw contours.** The sources are the listed profiles' $\hat L_p$, from their own sessions and pooling, with no reference and no baseline. They're fitted with the settings of the profile using the consensus, `--threshold-fit` (see "Threshold-anchored reference"), `--balance` and `--cross-ear-fit`, whatever their own, so the medians are never of contours fitted differently. So a consensus depends only on its members' fits, and every profile using the same list shares one cache entry.
2. **Members.** Exactly the profiles listed, of the same listener. Headphones make the medians; speakers gate (step 7); IEMs can't be listed. At least one headphone is needed. The profile being corrected is included only if it's listed. Leaving it out makes the reference independent of it, but with two others the soft median falls back to their weighted mean, so one's peak reaches the reference at about half height. Listing it as well gives a real median of three. A single headphone is allowed (its narrow part is then kept by the prior alone), with a note. Profiles that share trials through pooling can't be used together: pooling means the same headphones measured again, and a consensus needs different ones.
3. **Split.** Each headphone's $\hat L_p$, on its own grid, is split by a local linear fit of FWHM 0.75 octave into a broad part $B_p = S_p \hat L_p$ and a narrow part $N_p = (I - S_p)\hat L_p$, each with its covariance. Splitting before the median means broad tonal differences between headphones can't decide which contour the narrow median follows, or read as narrow disagreement. Splitting the median instead (an earlier prototype) let them do both.
4. **Broad.** $m_B$ is the soft median of the $B_p$, with each member's offset $\alpha_p$ fitted by the same robust loss, so a treble difference in one headphone doesn't shift its whole contour. Next to a precision-weighted mean, the soft median keeps one code path and resists one headphone's odd tilt.
5. **Narrow.** $m_N$ is the soft median of the $N_p$, with its own $\tau_\text{hp}$, and no offsets (the narrow parts have none).
6. **How much of the narrow part is kept, from the headphones.**
    $$
    \eta_\text{hp} = \frac{a^2}{a^2 + \sigma_\text{cup}^2 + v}
    $$
    - $a(f)$ is the prior SD of the listener's own narrow structure: 0.5 dB below 3 kHz, 3 dB above 6 kHz, log-linear between. Narrow pinna structure lives above about 4 kHz; below, the ear's response is broad. `--consensus-prior` scales it (0: keep none of the narrow part).
    - $\sigma_\text{cup}$ (`--coupling`, default 1 dB) is the SD of narrow structure every headphone's cup adds, which headphones alone can't tell from the listener's. It's what makes $\eta_\text{hp}$ small low down even where the headphones agree perfectly: there $a$ is small next to it. In the treble, $\eta_\text{hp}$ is about 0.8 to 0.86.
    - $v(f)$ is the narrow median's error: its covariance from the members' fits, plus their disagreement beyond their own noise. The disagreement is a sandwich estimate with the soft median's final weights, $\frac{n}{n-1}\sum_p s_p^2 \max(r_p^2 - \sigma_p^2, 0)$, where $r_p$ is member $p$'s residual from $m_N$, $s_p$ its share of the final weights and $\sigma_p^2$ its own variance, smoothed over 1/4 octave. A member far from the other two has a small share, as in the median, so two headphones that agree keep $v$ small: with three, the disagreement only matters where no two agree.
    - That's the share of $m_N$ a Gaussian listener structure of SD $a$ would explain, if coupling and the median's error were Gaussian too and independent of it.
7. **Speakers.** Each listed speaker's $\hat L$ (its direction average; see "Speaker profiles") is split the same way. Its broad part is never used: a speaker's broad shape in a room isn't trusted.
    - The speakers' narrow parts are averaged point by point, each weighted by its own variance plus its colouration $\sigma_\text{spk}^2$ (correlated over 1/12 octave), so two unrelated speakers halve the colouration's variance.
    - The speaker gain $\rho(f)$ is the slope of a regression of that average on $m_N$, in a Gaussian window (`--speaker-window`, FWHM, default 0.3 octave) at each frequency. If a speaker were the listener plus independent noise, $\rho$ would estimate the share of $m_N$ that is the listener's, coupling included, which is what $\eta_\text{hp}$ guesses from the prior. Too wide a window blends a dip into a neighbouring peak; 0.2 to 0.3 octave separated them at little cost in pilot data.
    - Its SD comes from the speakers' covariance with the colouration added, and from $m_N$'s own error, to first order.
    - $\eta$ is the precision-weighted mean of $\eta_\text{hp}$, with SD $s_\eta$, and $\rho$ clipped to $[0, 1]$. So speakers can take a shared feature out of the reference, never put in one the headphones lack, and never scale one past its headphone height.
    - **Colouration** $\sigma_\text{spk}$ (`--speaker-colouration`, default `auto`): with two or more speakers, estimated from how much their narrow parts differ beyond their noise, pooled over pairs and both ears and held within 0.25 to 6 dB; otherwise 1 dB. It's the speaker's own narrow response and the room's, which averaging over positions doesn't remove, since the speaker always faces the listener. One speaker can't estimate it: colouration that happens to match a headphone feature goes straight into $\rho$, and the report says so.
    - **The headphones-only share's SD** $s_\eta$ (`--gain-sd`, default `auto`): estimated from how far $\rho$ strays from $\eta_\text{hp}$ beyond $\rho$'s own SD, at points one window apart over the correction range, both ears pooled (a weighted moment estimate, iterated), held within 0.1 to 1. It only matters when there are speakers, and that's when it can be estimated.
8. **Covariance.** $E$'s covariance follows from the members' through the final weights, with $\eta$ and the weights held fixed: $\operatorname{Cov}(E) = \operatorname{Cov}(m_B) + K\operatorname{Cov}(m_N)K + K C + C^{\mathsf T}K$, with $K = \operatorname{diag}(\eta)$ and $C = \operatorname{Cov}(m_N, m_B)$. $\operatorname{Cov}(\hat L - E)$ adds $E$'s error and, for a member, subtracts the correlation its own membership creates: its weights are $S_p^{\mathsf T}G_{B,p} + (I - S_p)^{\mathsf T}G_{N,p}K$. The offsets and the speakers' effect through $\eta$ are treated as fixed. Monte Carlo agrees within about 10% (criterion 10).

The split consensus (both soft medians, their weights and covariances, the disagreement, and each speaker's narrow part) is cached in the listener's folder (`cache/consensus/`), keyed by the ear, the headphones and speakers and each one's perceptual-fit hash (and at threshold each headphone's $\phi$), and pruned least-recently-used at 200 MB. A new session in any of them changes its fit, and so the key. $\eta$ depends on the settings and is worked out afterwards, which takes milliseconds.

`report` says what the consensus kept: $\eta$ at 2, 4, 7 and 11 kHz per ear, the speakers, and the colouration and $s_\eta$ with where each came from. `report`'s HTML page draws, per ear, the broad median, the broad median plus all of the narrow median, and the reference itself (±1 SD), and below them $\eta$, $\eta_\text{hp}$ and the speakers' gain (±1 SD), all on $[0, 1]$, the gain clipped as $\eta$ uses it.

# Experimental methods

These are settings, off by default, that change how the pipeline treats the residual. They stay experimental until they've earned a switch.

## The smooth and match methods

`config --method smooth` skips feature detection. The baseline is the contour smoothed with a Gaussian-weighted local linear fit over `--smooth-width` (FWHM, default 1/2 octave), and the whole residual within $[f_\text{lo}, f_\text{hi}]$ is the target, with the usual caps, tonality compensation and filter fit.

- It corrects more, but with no significance test it also corrects noise: on noise drawn from real fits' error bars it fits about 3 filters per ear (1.5 to 3 dB), against about 0.8 for the features method.
- A smoothing window also takes part of any feature near its own width into the baseline (about 45% of a 1/4-octave resonance at 1/2 octave), which under-corrects it.
- The features are still reported, as what's significant, and `verify` uses them.
- It doesn't combine with broad correction; a reference, consensus included, still applies.

`config --method match` has no baseline at all. The whole of $D = \hat L - E$ within the correction range, with only its level free (a precision-weighted median), is the target, tonality included, with the cut cap and the broad boost cap and no tonality compensation. There's no feature test. It's meant for trying a consensus reference; with ISO 226 it would correct the difference between the headphone and the contour, broad shape and all.

# Listening tools

## Audition and verify

- **Preview EQ.** Flatiron's own software copy of a correction, built from the same export plan as the exporters, so what's auditioned or verified is what an export does.
- **Audition** (`audition`): pink noise, the slow sweep, or the user's WAV, FLAC or MP3 files (decoded with libsndfile, through `soundfile`), with Space flipping the correction on and off at the same playback position. The preamp applies to both states, so they're level-matched. A blind mode hides which is which until revealed. +/− set audition's own volume in 1 dB steps (−40 to +10 dB on the source), kept per profile (`audition_gain_db`) apart from the listening level, since music isn't calibrated like the tones; the status line warns when it would clip at 0 dBFS.
- **Verify** (`verify`): a short session (150 answers by default) with the preview EQ applied to every burst. Each burst's level change from the EQ is recorded as a known offset, so verify trials pool with ordinary ones and stay valid if the settings change later. Afterwards Flatiron refits with the applied filters fixed and reports any feature still significant.

## Tone generator

`tone` is a real-time signal generator for hunting by hand. It renders block by block in the audio callback:

- **Tones**: pure tone, warble, and 1/24, 1/12 and 1/3-octave noise. Noise is white noise through a per-block 2nd-order Butterworth band-pass whose state carries over, normalised by its equivalent noise bandwidth.
- **Smoothing**: frequency (20 Hz to 20 kHz) glides with a 20 ms one-pole smoother in log-frequency. Level, ear, correction on/off and pauses ramp over 10 ms; a change of tone type fades out, swaps and fades in.
- **Motion**: built around tapping, since terminals delay a held key's auto-repeat and report no releases. Each ←/→ press adds a bump to the glide speed: a Hann window over ±0.5 s whose area is one tap size (↑/↓, 1/96 to 1/6 octave, 1/24 by default), so tapping steadily at $r$ per second glides at $r$ tap sizes per second. A press enters the bump at its peak when the tone is still, so it moves at once (half a tap size in all), and at its start once the speed reaches a lone tap's peak (tap size / 0.5 s), so the speed then changes smoothly; between the two the entry point is linear in the speed. Tapping slower than about 2/s gives separate steps, and from about 3/s the speed ripples by under 20%. A press against the motion stops it and adds nothing; the next press moves. Auto-repeat from a held key counts as presses at no more than 10/s, about the fastest steady tapping.
- **Profile**: given a profile, its correction (without its preamp) is applied per channel and can be toggled, and P/D marks are saved to the profile (see "Sweep and tone-generator marks").

# Export formats

All exporters work from one export plan: per-channel filter lists and a preamp (all but TinCan's contour, the last item below, which isn't a correction). LSP and EasyEffects output is checked against LSP's own LADSPA build before writing, when it's installed. PipeWire output is checked through a private filter-chain whenever PipeWire is running. The tolerance is 0.3 dB from 1 to 14 kHz, and an export that misses it isn't written.

| Target | File | Per-channel mechanism | Limit | Checked against |
| --- | --- | --- | --- | --- |
| Equalizer APO / AutoEQ text | `<name>_L.txt`, `<name>_R.txt` | One file per channel | — | — |
| LSP Parametric Equalizer x32 LeftRight | LSP settings `.cfg` | Separate left/right bands | 32 per channel | LSP LADSPA, offline |
| EasyEffects (and Equaliser, macOS) | Preset `.json` | `split-channels`, `left`/`right` | 32 per channel | LSP LADSPA, offline |
| PipeWire filter-chain, builtin `param_eq` | Drop-in `.conf` | `filters1` (L), `filters2` (R) | — | A private filter-chain, when PipeWire is running |
| TinCan | Preset `.toml` | `channel` per filter | 256 filters | — |

By default files are written to the current directory, named `<profile>-<fit hash>` (with `-merged` when merged); `-o FILE` picks another name, and APO text then becomes `FILE_L.txt` and `FILE_R.txt`. TinCan presets go straight into TinCan's preset folder. A folder that doesn't exist is an error, never created. `--preamp safe` or `--preamp DB` overrides the preamp (`0` keeps the uncorrected level for A/B comparison; a warning is printed if boosts can then clip).

- **APO text.** A `Preamp:` line, then `Filter n: ON PK Fc … Hz Gain … dB Q …`. PipeWire's `param_eq` reads it through `filename1`/`filename2`, and REW-style importers accept it.
- **LSP.** Written over a template exported from LSP 1.2.35, changing only band, gain and mode lines. Bands use filter mode 6, "APO (DR)", which matches the RBJ filters within 0.01 dB (the default RLC (BT) mode differs by up to 1.7 dB on narrow bells). The preamp is the input gain; LSP doesn't auto-balance.
- **EasyEffects.** Written over an EasyEffects 7 split-channel preset, with bands in "APO (DR)" mode and the preamp as input gain. EasyEffects runs LSP's equalizer, so the same LADSPA check applies. Equaliser (macOS) imports this format; how it maps Q and mode on import hasn't been verified.
- **PipeWire.** A filter-chain module with `param_eq` filters inline, `bq_peaking` (and shelves) in RBJ form. The preamp is a `bq_highshelf` at frequency 0, which is a broadband gain. It's installed by copying it to `~/.config/pipewire/pipewire.conf.d/` and restarting PipeWire (`systemctl --user restart pipewire`), which adds a "Flatiron <profile>" sink. The check plays a log sweep through a private copy (virtual sink and source, nothing on real devices) and compares the recording with the prediction. It pins `pw-play` and `pw-record` with `node.dont-move`, because a running TinCan moves new streams onto its own sink.
- **TinCan.** TinCan's preset format 1: `format`, `name`, and `[[filter]]` tables with `type`, `channel` (L, R or LR), `frequency`, `gain`, `q` and `enabled`. TinCan's bells are RBJ peaking filters. Presets carry no preamp, since TinCan sets one for everything loaded, so `--preamp` is refused. A filter identical in both channels (a merged preference shelf, for example) is written once, as LR. The preset is named "<profile> Flatiron <date> <time>" (the export's, to the minute), and saved under TinCan's file-name rule into `$XDG_DATA_HOME/tincan/presets/`, (on macOS `~/Library/Application Support/tincan/presets/` unless `XDG_DATA_HOME` is set, as TinCan does), which a running TinCan watches, so it appears straight away; or written to `-o FILE` for TinCan's import. Values outside TinCan's ranges are refused rather than clamped.
- **TinCan contour** (`export -t tincan --contour`). The relative loudness contour $D = \hat L - E$ of both ears with its SD, in TinCan's contour format 1, which TinCan draws under the active presets' combined response so the listener can EQ toward flat by hand. It's not a correction, so `--merge` and `--preamp` are refused, and so is any other target. It's pipeline step 1 alone: any method, no baseline, features or filters, and no checkpoint filters (TinCan draws its own presets over it).
    - Grid: both ears' grid points merged, over the range both measured, clipped to what the reference covers. Each ear's curve is interpolated (linearly in $\log f$) where it has no point of its own. No extrapolation.
    - Level: each ear's own gauge is replaced by its mean over the reference range of "Using cross-ear trials" (1 to 13 kHz), and the ears are set $c_p$ apart there, the balance of the whole contours (the curve is the whole contour, not the tonality). A profile with no cross-ear, centring or threshold data, or with `--no-cross-ear-fit`, has no $c_p$, and its ears are level there. The common level is arbitrary (TinCan removes it), so their joint mean, weighted equally per octave, is taken out.
    - SD: $\sqrt{\operatorname{diag}}$ of $\Sigma_D$ (the reference's uncertainty included, where it has one) after the same centring, so it leaves out each ear's overall level, and with it $c_p$'s uncertainty, which a per-ear SD can't hold.
    - File: `format = 1`, `name`, `frequency` (Hz, to 0.01), `left`, `right`, `left_sd`, `right_sd` (dB, to 0.001; all finite), and a `[flatiron]` table that TinCan keeps but doesn't read: `profile` (`LISTENER/PROFILE`), `reference` (the setting) and `exported` (a local date-time). The name is "<profile> Flatiron <date> <time>" as for a preset, so a contour and a preset exported in the same minute pair up. It's saved under TinCan's file-name rule into `$XDG_DATA_HOME/tincan/contours/`, or to `-o FILE`. Presets and contours are written atomically (a temporary file in the same folder, then renamed), since TinCan watches both folders.

# Architecture

A Python 3.11+ package with a keyboard-driven terminal UI, managed with `uv`. It's intended to run unchanged on Linux and macOS. Its matrices are small (a few hundred rows), so it limits BLAS (OpenBLAS, MKL or Accelerate) to one thread before numpy loads: threading made fits about 8× slower on a 16-core machine. `uv sync` installs it; commands run as `uv run flatiron …`, and tests as `uv run pytest`.

| Concern | Choice |
| --- | --- |
| Playback | `sounddevice` (PortAudio) |
| DSP and fitting | `numpy`, `scipy` |
| UI | `textual` |
| Report | `matplotlib` figures embedded in a static HTML page |
| Tests | `pytest` with `pytest-xdist` (parallel by default; `-n0` for one process) |

## Modules

- `audio/`: biquads, tones (`stimulus.py`), limiter, device listing, the persistent output stream and buffer mixer, the tone generator's synth, and the preview EQ.
- `model/`: grids (with the common grid and the interpolation $A_p$), the trials and fit types, the pitch bias, the hierarchical fit (one ear, and both under the balance prior), grid refinement, and the threshold model.
- `session/`: the adaptive scheduler, the cross-ear planner, the trial runner (scheduler, tones and session file, without UI), threshold sessions, storage (listeners, profiles and sessions, and the one-off migration), and the sweep.
- `fit/`: reference (and the threshold-anchored ones), the listener's loudness-threshold gap (`gap.py`), the cross-ear, centring and threshold rows of the two-ear fit (`interaural.py`), baseline (robust, and joint in `decompose.py`), features, filter fitting, the correction pipeline, the consensus, the profile comparison's alignment and strips, and the per-profile fit (cache, settings, pooling, consensus, checkpoint).
- `export/`: the export plan, the five writers (TinCan's with its contour), the relative contour for that (`contour.py`), the LADSPA host and the truth checks.
- `report/`: figures, the HTML report (with the thresholds view, `thresholds.py`), and the profile comparison.
- `ui/`: the session app (introduction, level, channel check, sweep, trials, the screen between sessions, and the threshold and centring screens), audition, and the tone generator.
- `tincan_live.py`: reading TinCan's state and presets (see "Measurement context").
- `sim/`: the simulated listener, non-adaptive designs, validation, the seating and multi-headphone scenarios, and simulated speakers for the consensus (`sim/consensus.py`).
- `cli.py`: the commands below.
- `apo.py`: parsing Equalizer APO / AutoEQ text (`Preamp:` and `Filter N: ON` lines of type PK, LSC/LS or HSC/HS; OFF filters are skipped, anything else is an error). Writing it lives with the exporters.
- `iso226.py`: the ISO 226:2003 equal-loudness contours.
- `iso389_7.py`: ISO 389-7's free- and diffuse-field thresholds and their difference.
- `paths.py`: the data folder.

## Commands

Commands that work on one profile take it as an optional first argument, `PROFILE` below, written `LISTENER/PROFILE` or just `PROFILE` for the current listener's ("Listeners"). Left out, it's the current listener's only profile; `LISTENER/` alone is that listener's only profile. `tone` uses a profile only if one is named. `measure` adds sessions to an existing profile; `measure NAME --new` starts one. `-d`/`--device` takes an index from `devices` or part of a device's name, and `-n`/`--dry-run` runs with no audio. Frequencies can be given in Hz or with a `k` for kHz (`13k`).

| Command | Does | Options |
| --- | --- | --- |
| `devices` | Lists outputs with host API, channels and native rate, marks the default, and flags Bluetooth, mono and rates other than 48 kHz | — |
| `measure` | Runs sessions (see "Session flow"): comparison trials by default, `--threshold` for threshold sessions (see "Threshold sessions"), `--centre` for centring sessions (see "Centring sessions"); speaker blocks for a speaker profile (see "Speaker sessions") | All: `PROFILE`, `--new`, `-d`, `-n`, `-m`/`--minutes` (at most 15; default 12, threshold 8, centring 5), `--tone noise:N`, `warble:N` or `pure` (a 1/N-octave band; a warble swings over 1/N octave; default `noise:12`, centring `noise:1`), `--debug` (see "Trial"). Comparison and centring: `--no-match` (see "Loudness matching"). Comparison only: `--cross-ear PCT` (default 10; see "Cross-ear trials"), `--active-eq APO_TXT`, `--eq-note`, `--max-match-boost DB`, `-s`/`--sweep`, `--sweep-seconds`; for a speaker profile, `--block N`. An option for another kind of session is refused. |
| `verify` | A short session through the correction | `PROFILE`, `-d`, `-n`, `-m`, `--tone`, `--active-eq`, `--eq-note`, `--no-match`, `--max-match-boost`, and `--trials` (answers, both ears; default 150) |
| `audition` | The correction on and off | `PROFILE`, `-d`, `-n`, `--source pink`, `sweep` or `FILE` (WAV, FLAC or MP3) (repeatable; default pink and sweep) |
| `tone` | The tone generator | `PROFILE`, `-d`, `-n`, `-f`/`--freq` (default 1000), `-e`/`--ear L`, `R` or `both` |
| `listeners` | Lists listeners (profiles, trials per ear, each ear's noise and the trials behind it), or changes them | `new NAME`; `rename OLD NEW` (the folder and the name used in `LISTENER/PROFILE`); `delete NAME` (all their profiles; asks first, `-y`/`--yes` doesn't) |
| `profiles` | Lists profiles (sessions, trials per ear, last date and level, sessions not closed), grouped by listener when there are several, or changes them | `new NAME --kind headphone`, `iem` or `speaker` (with `--channel L` or `R`); `set NAME --kind … --label …`, which affects no trials; `rename NAME NEW` (label and folder); `move NAME --to LISTENER`; `merge INTO FROM…` (see "Listeners"); `delete NAME` (`merge` and `delete` ask first; `-y`/`--yes` doesn't) |
| `sessions` | Lists sessions: trials per ear, minutes, catch-trial accuracy, fast answers, share choosing the first interval (within-ear trials), cross-ear trials, EQ context, verify and not-closed marks, and the profile a merged session came from; then threshold sessions: trials per ear, minutes, the share answered "neither" and of the rest the share in the wrong interval, probes picked, system volume, EQ; then centring sessions: trials, minutes, level, share heard left, EQ | `PROFILE`, `--delete ID` (any kind; a session left open by a crash, say), `-y`/`--yes` |
| `config` | Shows or changes a profile's settings or a listener's (see "Settings") | `PROFILE` or `LISTENER`, the options in "Settings", `--reset NAME,NAME` or `all`, `--checkpoint` |
| `report` | Prints filters and features, and notes on the seating spread, noise and bias; writes the HTML report and opens it | `PROFILE`, `-H`/`--no-html` (write it but don't open it), `--csv FILE` |
| `compare` | Compares profiles (see "Comparing profiles"); writes the HTML page and opens it | Two to eight profiles, from any listeners, `-H`/`--no-html`, `--ear`, `--include-kind iem`, `--broad-spread DB`, `-r`/`--reference REF` (repeatable), and for this run in place of every profile's own settings `--threshold-fit`, `--reference-broad`, `--phon`, `--balance`, `--cross-ear-fit` and the consensus and speaker reference tuning |
| `export` | Writes the correction, or with `--contour` the relative loudness contour for TinCan (see "Export formats") | `PROFILE`, `-t`/`--target` (required: `apo`, `lsp`, `easyeffects`, `pipewire` or `tincan`), `-o`/`--output`, `--merge FILE` or `--merge L=FILE --merge R=FILE`, `--preamp safe` or `DB`, `--contour` (`tincan` only) |
| `simulate` | Runs a simulated listener (see "Validation") | `--trials-per-ear` (default 600), `--seed`, `--design adaptive` or `uniform`, `--scenario consensus`, `consensus-speakers`, `seating` or `speaker`; hidden from help: `--sigma0`, `--lapse` |

`report --csv` writes one row per ear and grid point: `ear,freq_hz,level_db,level_sd,reference_db,baseline_db,baseline_sd,residual_db,residual_sd`. The baseline's SD is the one the report draws (see "The joint baseline"), 0 for the match method.

## Keys

| Screen | Keys |
| --- | --- |
| Level | ↑/↓ ±1 dB, PgUp/PgDn ±5 dB, Enter continue, Esc cancel |
| Channel check | ←/L left, →/R right, Space replay, Enter retry, Esc quit |
| Sweep | Enter start, ↑/P peak, ↓/D dip, Q correction on/off, Esc skip |
| Trials | ↑/1 or click A: A louder, ↓/2 or click B: B louder (the panels are stacked, A on top: ←/→ would point the wrong way on a cross-ear trial whose first burst is in the right ear), Space replay, P pause, U/Backspace undo (the pair plays again), L level (with a warning), Q save and quit, X discard (asks first), D frequencies and levels (with `measure --debug`) |
| Threshold or centring introduction | Enter start, Esc quit |
| Centring trials | ←/L/1 left of centre, →/R/2 right, Space replay, P pause, U/Backspace undo, Q save and quit, X discard, D the levels and the estimate (with `measure --centre --debug`) |
| Threshold trials | ↑/1 or click 1: first, ↓/2 or click 2: second (stacked, as for trials; not ←/→, which would tempt answering with the ear the burst was in), N/0 neither, Space replay, P pause, U/Backspace undo, Q save and quit, X discard, D the burst and the estimate (with `measure --threshold --debug`) |
| Introduction | Enter start, Esc/Q quit |
| Between sessions | Enter next session (or block), L the level, Esc/Q quit; the earplug and position screens between speaker blocks: Enter ready, Esc/Q quit |
| Audition | Space switch, N next source, B blind, R reveal, +/− volume, Q/Esc quit |
| Tone generator | ←/→ frequency, ↑/↓ tap size, G go to a frequency, E ear (left, right, both), S tone type, +/− level, Q correction on/off (given a profile), P/D mark a peak/dip, U undo the last mark, Space pause, Esc quit |

## Listeners

Several people can share one installation. Each listener is a folder of their own (`listeners/<slug>/`) holding their profiles and the caches that belong to them, the shared noise and consensus results among them. A profile's fits treat that folder as their whole world, so the noise, consensus, pooling and session selection all stay within one listener. Only `compare` reaches across: it compares any profiles, labelling each with its listener when they differ.

- **Names.** A profile is named `LISTENER/PROFILE`. A bare `PROFILE` means the current listener's: the one `FLATIRON_LISTENER` names, else the only listener there is. With several and no variable set, a bare name is an error that says how to name one, so a session can't silently go to the wrong person. There's no sticky "current listener" setting for the same reason. Consensus and `--sessions` lists take bare names only, of the same listener.
- **The first listener** is called `default` (label "Default") until renamed with `listeners rename`, which renames the folder. Nothing in a listener refers to its own name, so renaming touches nothing else.
- **Moving a profile** (`profiles move`) moves its folder. It's refused while the profile uses, or is used by, another of its listener's profiles through a consensus or pooling, since those would dangle.
- **Renaming a profile** (`profiles rename`) sets its label and renames its folder to the new slug (`set --label` changes only the label). The listener's other profiles refer to it by slug in a consensus, pooling and a session selection, so those are rewritten to the new one; its sessions' `profile` field is too. Cache entries keyed by the old slug just go unused.
- **Merging profiles** (`profiles merge INTO FROM…`) moves every session of each `FROM` profile, of all three kinds, into `INTO`, and then deletes the `FROM` profiles. It's the same headphones measured under two names, pooling made permanent: each session is one more group in the fit either way, so the profile's fit sees the same trials in the same groups. Only the listener's noise moves, a little, since the sessions now share one profile's curve there instead of each profile having its own. The profiles must be the same kind (and a speaker the same channel). It's refused while another profile uses a `FROM` profile through a consensus or pooling, except `INTO` pooling it: that pooling is dropped, and a session selection naming it names its sessions instead. Each moved session keeps where it came from (`merged_from`, the profile's label), which `sessions` shows. `INTO`'s settings stay; a `FROM` profile's settings that aren't the default and differ from `INTO`'s are listed before the question, since they're lost, as are its checkpoint and session selection. Its tone-generator marks are kept, and the profiles it pooled are pooled into `INTO`. Session ids are timestamps and can coincide; a moved session whose id `INTO` already has takes a suffix (`-2`), and the marks that refer to it follow.
- **Deleting** a profile (`profiles delete`) removes its folder, and is refused while another profile uses it (consensus or pooling). Deleting a listener (`listeners delete`) removes their whole folder. Both ask first.
- **Exports** with several listeners carry the listener's name in the preset or node name and the file name, so two people's presets for the same headphones don't collide.
- **Migration.** The single-listener layout, with `profiles/` at the top, is moved once into `listeners/default/` the first time a command looks for profiles, the noise and consensus caches with it. The profile comparison stays at the top, since it isn't anyone's.

## Data on disk

Everything lives under `~/.local/share/flatiron/` (Linux, or `$XDG_DATA_HOME`) or `~/Library/Application Support/flatiron/` (macOS), as JSON written atomically. Each listener's folder is `listeners/<slug>/`, with a `listener.json` (label, slug, when it was made, and the default measured range if it's been changed); the paths below starting with `profiles/` or `cache/noise/`, `cache/pitch/` and `cache/consensus/` are inside it.

- `profiles/<slug>/profile.json`: label, kind (`headphone` by default, `iem` or `speaker`, the last with its `channel`), settings (only changes from the defaults), the session selection (if not all of its own: session ids and profile slugs), profiles pooled in, the checkpoint (filters per ear, when it was made and on how many trials), the profile's own ends of the measured range (if it sets them), tone-generator marks, the listening level (`level_dbfs`: the last set on a level screen or in the tone generator, for every kind of session and the tone generator), and audition's volume (`audition_gain_db`). A consensus reference is stored in the settings as the string `consensus:slug,slug` (headphones and speakers together; each one's kind says which), with `auto` settings as null. The name `none` is reserved.
- `profiles/<slug>/sessions/<timestamp>.json`: device, sample rate, EQ context (note and APO text), tone (`stimulus`), level and level changes, gap, seed, scheduler settings (loudness matching and its cap among them), the measured range, final grid per ear, channel checks, sweep marks and the correction it played through, tone marks used, the preview EQ for verify sessions, a speaker block's ear, channel and position, and every trial. A trial records the ear (`LR` or `RL` for a cross-ear trial), both frequencies, the offset for each, play order, rove, answer, reaction times, replays, the fast flag, known EQ gains, level, and the undone, retake and peeked flags. The file is saved after every answer. Any kind of session merged in from another profile has `merged_from`, that profile's label.
- `profiles/<slug>/thresholds/<timestamp>.json`: threshold sessions (see "Threshold sessions"): task, device, tone, listening level, gap, seed, system volume, grid, the measured range, any known EQ, channel checks and every trial. A trial records the ear, frequency, level, kind, answer, interval, reaction times, replays, the fast, undone, retake and peeked flags, and any known EQ gain.
- `profiles/<slug>/centring/<timestamp>.json`: centring sessions (see "Centring sessions"): device, tone, listening level, seed, the measured range, whether matching was on, any known EQ, channel checks and every trial.
- `profiles/<slug>/cache/`: perceptual fits (`probit-<hash>.npz`, keyed by trials, sessions, grid, priors, the listener's noise and model version; they hold $\tau_\text{seat}$ and each session's deviation), two-ear fits (`balanced-<hash>-<ear>.npz`, or `joint-<hash>-<ear>.npz` with a `.json` of $c_p$ and its sources; each ear's file also holds its covariance with the other ear's curve and, in a `joint` fit, with $c_p$ and the other extra parameters when cross-ear, centring or threshold data are in, and with `--threshold-fit` the threshold level $k$ and the trials), which consensus entries the profile last used, and the last HTML report.
- `cache/noise/`: the listener's noise per ear, keyed by every member profile's trials, newest 200 kept.
- `cache/pitch/`: the listener's pitch bias, keyed by every member profile's trials and the noise, newest 200 kept.
- `cache/gap/`: the listener's loudness-threshold gap, with each member's low-frequency departure and the ripple, keyed by every member's fits and threshold trials, newest 200 kept (see "Threshold-anchored reference").
- `cache/bias/`: the listener's cross-ear bias and judgment noises, with each member's $c_p$, keyed by everything they depend on, newest 200 kept (see "Using cross-ear trials").
- `cache/consensus/`: split consensus results (see "Consensus reference"), shared by the profiles in each set. `cache/comparison.html`: the last profile comparison.

## Session flow

1. **Setup.** `devices` flags Bluetooth, mono and sample-rate problems; the introduction screen of every session shows the same warnings for the output in use.
2. **Sessions** (`measure`, with `--threshold` or `--centre` for those kinds; `verify` runs the same way). One flow for every kind:
    - **An introduction**, once a run: what the session is and how to answer, the session length, any warnings about the output (Bluetooth, mono, a sample rate other than 48 kHz, as `devices` gives them), and, when TinCan is applying an EQ, which (rechecked every second, so putting TinCan in pass-through shows straight away; see "Measurement context").
    - **The level screen**, once a run. The level is the profile's (`level_dbfs` in `profile.json`), whatever the kind of session: the level screen starts there, and what it sets (or a change mid-session, or in the tone generator) is kept for the next session of any kind and the tone generator. Before one was set, it's the last trial's.
    - **Per session:** the channel check (a burst in each ear in random order, and the listener says which side it was in); the sweep (the first session of a comparison run, if asked); trials until time is up or the listener quits (the fitted contour is never shown during trials); then the screen between sessions, which asks for a reseat (comparison sessions), gives the session's counts, and offers L to change the level for the next. If TinCan's EQ changed since the last session, the next one says so.
    - For a speaker profile, the channel check and the screen between sessions are replaced by a screen for the earplug alone when the open ear changes (and before a run's first block), showing which ear is open and which plugged, then a screen with the position, its angles in large digits; the first of these says how the last block went, then the block's trials, whose status line counts the block's trials. There's no screen between blocks otherwise: only on Q, or when the plan is done (see "Speaker sessions").
    - Keys are the same on the introduction and between sessions: Enter to go on, Esc or Q to quit.
    - A comparison or centring session starts from the listener's noise and the profile's fits, which new trials invalidate (see "Shared noise"); refitting the noise can take several seconds. These fits are made in the background: from the end of each session, while the listener rests, and before the first. A session that still has to wait for them shows a screen saying so.
3. **Look** (`report` and `compare` across headphones; each writes an HTML page and opens it unless `-H`, with the ears side by side): per ear, $\hat L$ with its SD band, the reference, the baseline, the residual with its significance, the features (kept or not, and why), the filters, the correction, and the target (residual plus correction). With two or more sessions, each session's residual is drawn against the average; above five, the band holding the middle 90% of them, weighted by trials. Checkpoint filters are labelled. `report`'s page opens with a header: the date and time, then a line per kind of session the profile has (loudness, threshold, centring) with its sessions and trials, per ear where that applies; cross-ear trials, which are part of comparison sessions, are a third count on the comparison line. Below that come notes and warnings, then five sections, six with threshold sessions: *Loudness contour* (the tonality's channel balance, $c_\text{tonal}$ ±1 SD, since it comes from this fit (see "Using cross-ear trials"); under it the baseline's tilt relative to the reference, both above the graphs; the tilt is the slope of a least-squares line through the baseline against log frequency over the whole grid drawn, in dB/oct, one figure for a shared baseline and one per ear otherwise, none for the match method; then level against reference and baseline, residual and target, and the per-session residuals, with the fitted noise, lapse rate, time-order bias and seating spread (in dB at 5, 8 and 12 kHz) one to a line), *Thresholds* (see "Threshold-anchored reference"), *Features* (the feature tables), *Correction* (the preamp in a line, then the correction curve, with a checkpoint's part dashed, and the filters), *Reference* (the reference named in a line, with a consensus's fitted values and warnings, and drawn with its mean removed; for a consensus reference, its parts and the kept share $k$, see "Consensus reference") and *Settings*.

User-facing text (pages, terminal and screens) states values and warnings and leaves the explanations to this document. Figure titles don't repeat the ear, which heads its column, and "±1 SD" goes in line labels and legends, never in titles. Session counts appear only in the overview line, which starts with the listener's name when there are several listeners.
4. **Adjust** (`config`), **listen** (`audition`), **verify** (`verify`, ideally after `config --checkpoint`), and **export**.

# Validation

**In brief.** There's no ground truth for a real listener, so the code is checked in three ways: unit and truth tests for the parts with a right answer (filters, tones, exporters); simulated listeners, who answer from the same probit model, for the end-to-end behaviour; and real measurements (pilot data), for whether choices hold up in practice, judged by listening as much as by numbers. The simulated criteria are guides rather than gates: they can only test the simulator's own assumptions, so a criterion not met is recorded, not necessarily fixed.

## Unit and truth tests

- The peaking biquad matches the RBJ cookbook.
- Tones stay in band at unit RMS, and nothing leaves above the ceiling.
- The filter fit recovers known filters, and the tone synth glides and ramps without steps.
- Exporters match golden files from real LSP and EasyEffects installs byte for byte.
- When available locally, the LSP and EasyEffects output runs through LSP's LADSPA plugin, and the PipeWire drop-in through a private filter-chain, compared with Flatiron's prediction.
- Cross-ear trials put each burst in its own ear at the planned level difference, stay out of every fit, and their running offset estimate recovers a simulated listener's channel offset.
- The threshold model recovers simulated thresholds, session offsets and false-alarm rates within its error bars; a simulated session finds a known threshold through the real scheduler, in both tasks; the start-up run stops at its first miss; blank intervals are silent; threshold sessions stay out of the profile's sessions.

## Simulated listener

A simulated listener exercises the scheduler, perceptual fit and correction pipeline. `flatiron simulate` reports how well the perceptual fit recovers it, and `sim/validate.py` checks the criteria below end to end. The ground truth per ear is a smooth tilt, plus the default reference's shape (the ISO 226 contour and ISO 389-7's diffuse-field difference), plus a +4 dB excess 1/2 octave wide at 4 kHz, a +5 dB peak at 6.2 kHz (Q 6), a −3 dB dip at 8.4 kHz (Q 10) and a +3 dB peak at 11 kHz (Q 4). Answers come from the same probit model, with $\sigma_0 = 1$ dB, $d_0 = 0.5$ octave and $\lambda = 3\%$.

The criteria: each feature recovered within 1/24 octave in frequency and 1.5 dB in depth, and no false correction above 1.5 dB, after 600 trials per ear. The depth tolerances were relaxed from 1 dB, since the listener's own loudness discrimination is the practical limit. These aren't all met yet: very narrow features (Q 12 to 16) and those near the top of the range (around 11 kHz) come out about 1 to 2 dB shallow, and a null ear can get stray filters up to about 1.3 dB.

## Seating and multi-headphone scenarios

`flatiron simulate --scenario seating` and `--scenario consensus` run the criteria below for what's built, through the real scheduler, for one simulated listener (`--seed`). The command runs the standard headphone scenario; the others described below are `SCENARIOS` in `sim/consensus.py`. The rule for passing a multi-headphone scenario: the listener's own features are never corrected, and only headphone-specific ones are.

Ground truth per ear:

| Component | Contents |
| --- | --- |
| $H$ (listener) | +6 dB at 7 kHz (Q 8), +5 dB at 11 kHz (Q 10), −4 dB at 8.4 kHz (Q 12) |
| $\mathrm{cup}$ (all three headphones) | +4 dB at 9.5 kHz (Q 6) |
| $\mathrm{hp}_1$ | +5 dB at 5.8 kHz (Q 5) |
| $\mathrm{hp}_2$ | −4 dB at 8.0 kHz (Q 10) |
| $\mathrm{hp}_3$ | +3 dB at 10.5 kHz (Q 4), +3 dB at 3.2 kHz (Q 3) |
| Seatings | `reseat()` moves feature frequencies, and can add a deviation with a set spread and resonances only that seating has |
| $\mathrm{spk}_1$ | Random narrow ripple (Gaussian correlation, SD 1/12 octave), 3 dB RMS above 3 kHz, plus a +6 dB peak at 6.3 kHz (Q 6) and a tilt of +1.5 dB per octave |
| $\mathrm{spk}_2$ | Independent random ripple, 3 dB RMS, and a tilt of −2 dB per octave |
| Positions | $u_g$ with $\tau_\text{pos}$ 1, 2.1 and 4 dB at 5, 8 and 12 kHz; 15 positions per ear, 32 trials each, through the real scheduler (`sim/speaker.py`). Each speaker is $H$ plus its own parts, with no $\mathrm{cup}$ |

Each headphone gets its own smooth tilt (−1, +0.5 and −0.3 dB per octave), and every source gets the reference's shape. Headphones get 600 trials per ear, over three sessions of 200, as in the standard validation.

Speaker 1's own peak at 6.3 kHz is there to check that one speaker's colouration never reaches a headphone correction. A variant replaces it with $\mathrm{cup}$'s own peak, to check the split-speakers case: one speaker shows a shared headphone feature and the other doesn't. `--scenario consensus-speakers` runs criteria 3 to 6, with a consensus of all three headphones and the speakers (`SPEAKER_CONFIGS` in `sim/consensus.py`).

Criteria, measured over 14 to 21 simulated listeners for what's built. Code and tests cite them by number.

| # | Criterion | Result | Status |
| --- | --- | --- | --- |
| 1 | **Profile comparison.** Retired: `compare` no longer flags features (see "Comparing profiles") | — | Retired |
| 2 | **Headphones-only consensus.** Every $\mathrm{hp}$ feature is corrected within 1.5 dB. $H$ and $\mathrm{cup}$ are left alone ($\mathrm{cup}$ is invisible without speakers, as designed). No false correction above 1.5 dB | See the table below | Not met by any configuration |
| 3 | **Both speakers.** As in 2, and $\mathrm{cup}$ is also removed from all three headphones within 2 dB. $H$ and speaker 1's 6.3 kHz peak leave no correction | 0 of 42. $\mathrm{cup}$ is corrected by −0.06 dB (median); $H$ left alone in 40 of 42; nothing above 1.5 dB elsewhere in 21, as without speakers. Even with no narrow part in the reference at all (`--consensus-prior 0`), $\mathrm{cup}$ is corrected by only −0.1 dB (median; −2.3 on $\mathrm{hp}_3$), and splitting at 1 or 1.5 octaves instead of 0.75 changes nothing. Between $H$'s 8.4 kHz dip and 11 kHz peak, $\mathrm{cup}$ is a shoulder: its narrow part is +1.9 to +2.5 dB in the truth, and the fits read +0.9 to +1.6 dB with an SD of 0.8 to 1, below detection. The speakers' gain has nothing to remove | Not met: the measurements can't resolve $\mathrm{cup}$ here, whatever the reference |
| 4 | **Split-speakers variant.** With speaker 1's peak moved onto $\mathrm{cup}$, $\mathrm{cup}$ is kept | $\mathrm{cup}$ kept within 1.5 dB in 42 of 42 (as in criterion 3, so this says little); 10 of 42 pass in full, the rest failing on their own features as in criterion 2 | Partly met |
| 5 | **One speaker.** With speaker 2 only, any removal of $\mathrm{cup}$ is marked in the report as resting on one device | The report says when speaker evidence rests on one device. $\mathrm{cup}$ isn't removed (as in 3). With its 3 dB ripple taken as the default 1 dB, $H$ is left alone in 28 of 42, against 40 with both speakers | Met for the note; one speaker as coloured as this one disturbs $H$ |
| 6 | **Low trust.** With `--speaker-colouration 6`, results match criterion 2 within 0.5 dB | 41 of 42 (median change 0.01 dB) | Met |
| 7 | **Speaker model.** $L$ recovers the mean over positions within 1.5 dB RMS from 1 to 13 kHz, at both 20 × 24 and 8 × 60 trials. Its reported SD covers the error about 68% of the time over 50 simulated listeners. It also runs with the fixed $\tau_\text{pos}$ at half the true spread, to show how much a wrong assumption costs | With the listener's noise known (30 listeners): 0.88 dB RMS at 20 × 24 and 1.07 at 8 × 60, coverage 0.72 and 0.68; 0.60 to 0.65 at half the spread (see "Simulations for speakers"). The test runs the default plan, 15 × 32, for two listeners | Met |
| 8 | **Edge cases.** A two-profile consensus runs and warns. Three-headphone soft medians come out near the worked values | The worked values; the two-profile warning | Met |
| 9 | **Seating spread.** With three sessions of about 110 trials per ear, a true $\tau_\text{seat}$ of 2 or 3 dB is recovered within a factor of 1.5, and a true $\tau_\text{seat}$ of zero isn't estimated above 1 dB | Over 40 simulated listeners each, each of the three values within a factor of 1.5 of a true 2 or 3 dB in 63% of cases (the two-value fit, measured the same way: 70%). True 0: $\tau_\text{lo}$ below 1 dB in 82% of runs, $\tau_\text{mid}$ in 32% and $\tau_\text{hi}$ in 52% (the prior's median above 5 kHz is 1.5 dB; the two-value fit's treble value: 67%) | Partly met |
| 10 | **Coverage.** $L$'s reported SD covers the error about 68% of the time at 1, 3 and 8 sessions, and the consensus reference's SD does the same | $L$'s 1 SD covers 69%, 71% and 73% at 1, 3 and 8 sessions (30 listeners each); the consensus reference's SD, with $k$ and the weights held, is 0.95 of Monte Carlo's (median over 14 listeners; 0.92 to 0.99) | Met, a little conservative |
| 11 | **Moving resonances.** A 9 dB resonance in two seatings of three is corrected within 2 dB of its median level. A resonance in one seating of three is dropped. With one session, a seating-specific resonance of up to about twice the prior's spread isn't corrected as confident | 9 dB in all three seatings: −8.0 dB. Over 20 listeners each: in two of three, median −5.0 dB (within 2 dB of −8 in 25% of runs; the two-value fit, −5.7 dB and 45%). In one of three: median 0.0 dB, with 1 dB or more of correction left in 15% of runs (two-value: 35%). 3 dB in one session: left alone in 80% | Partly met: the Gaussian deviation shrinks on-or-off resonances |
| 12 | **Speed.** A per-answer refit takes under 100 ms at 8 sessions of 150 trials on a fully refined 199-point grid, and a block-end pause is no longer than before the hierarchical fit | 10 ms per answer at 8 × 150 trials on 199 points; about 1 s at a block end; about 2 s for a full fit. The third seating-spread value made a full fit about 20% slower and changed nothing else | Met |

For criterion 2, the table gives passes out of 42 headphone checks over 14 simulated listeners. A check passes when the headphone's own features are corrected within 1.5 dB, shared ones are left alone, and nothing else is corrected above 1.5 dB. *Standard* is the ground truth above. *Broad* gives each headphone its own feature about an octave wide, and doubled tilts. *Contour* has a listener off ISO 226 by −4 dB near 2.5 kHz and +11 dB near 9 kHz. *Moved* puts the shared 7 kHz peak up to 0.2 octave apart between headphones, and doesn't judge that peak, since moving it is allowed.

| Configuration | Standard | Broad | Contour | Moved |
| --- | --- | --- | --- | --- |
| Fixed reference (`diffuse`) | 0 | 0 | 0 | 0 |
| Consensus of all three | 13 | 8 | 13 | 7 |
| Consensus of the other two | 4 | 4 | 2 | 0 |

A fixed reference never passes: it corrects the listener's own features and the shared coupling peak, which a pass requires left alone. Before the consensus was split into broad and narrow parts, a consensus of all three smoothed over 1/2 octave passed 0, 0, 0 and 6 (against ISO 226), and unsmoothed 7, 3, 8 and 4.

The scoring favours leaving things alone, and can't tell whether a move is right for a real ear.

$\mathrm{hp}_2$'s 8.0 kHz dip and the listener's 8.4 kHz dip are 0.07 octave apart, inside the 1/12-octave tone, so they often can't be told apart.

# Design evidence

The simulations behind the design decisions, and the broad conclusions drawn from pilot data, grouped by topic. They come from scratch code, not in the repository, run on simulated listeners or on simulated answers drawn from real fits ("known contours": a real fit's contour, noise and trial design, with the answers resampled). They guided the design and aren't a substitute for the criteria above. They weren't re-run as the model changed, so treat the numbers as a record of why the design looks as it does.

## Hierarchical model

**Refit after one new answer** (simulated, prototype):

| Case | Pooled fit | Hierarchical |
| --- | --- | --- |
| 8 sessions × 150 trials, 100 points | 28 ms | 14 ms |
| 8 sessions × 150 trials, 199 points | 151 ms | 33 ms |

**Seating spread.** On pilot data a constant spread of 2 dB or more across frequency was clearly rejected, and spreads under about 1 dB couldn't be told apart from none. Treble spread was clear in some ears and absent in others.

## Three-knot seating spread

The seating spread had two values, below 5 kHz and above 8 kHz. A third, at 12 kHz, was added so that a speaker's position spread, which keeps rising into the top octave, can be represented exactly, and so that headphones and speakers share one model. The prior's shape didn't change. On simulated listeners (three sessions of 110 trials), with a true spread of 0.5, 1 and 4 dB at the three knots, the 12 kHz value read 3.2 dB (median), against 2.45 for the two-value fit, which can't rise above 8 kHz. Coverage was unchanged (criterion 10). The cost is with no true spread: the 8 kHz value sits nearer its prior (criterion 9), since each value now has less data behind it. On pilot data it moved contours and targets by a few tenths of a dB.

## Grid

Pure noise on a real fit's grid and covariance (108 points; 399 on a 1/96-octave grid; $k = 2$):

| Flagging rule | False flags per ear |
| --- | --- |
| Own grid, 2 adjacent points | 1.04 |
| Own grid, 1 point | 2.67 |
| 1/96 grid, 2 adjacent points | 2.61 |
| 1/96 grid, width at least 1/24 octave | 1.51 |
| 1/96 grid, width at least 1/12 octave | 0.57 |

- The covariance has rank 106 on both grids. Neighbour correlation rises from 0.72 to 0.98 on the finer one.
- Consensus SD, measurement noise only, compared with Monte Carlo: per-frequency weights give 0.19 dB against 0.43 dB with $\tau_\text{hp} = 0$, and 0.28 dB against 0.42 dB with $\tau_\text{hp} = 1$ dB. The covariance formula under "The soft median" matches Monte Carlo in both. This test ran on 1/96-octave contours, without robust reweighting.

## Channel balance

Measured with a prototype that applied the prior to each ear's finished fit as a Gaussian update. The test used 150 simulated two-ear listeners (seating spread 0.5 and 1.5 dB, independent between ears) at 1 to 3 sessions of 110 trials per ear. The true L−R difference was one of: none; a mild Gaussian difference (0.5 and 1.5 dB); one of pilot data's size (1 and 2.5 dB); or mild plus a 3 to 5 dB, Q 6 peak in one ear.

Against fitting each ear alone, the target error fell 0.12 to 0.24 dB RMS in every scenario, with fewer misses and false corrections and coverage unchanged. The cost is the ear-specific peak: at 3 sessions, 0.47 of it is corrected, against 0.58 with no prior. Also tried, the same way:

- Firmer priors (0.5 and 1.5 dB, and 1 and 2 dB) and always pooling the ears gained a little more on the target. They kept less of the ear-specific peak (0.28 to 0.39) and made the error bars overconfident.
- Pooling locally where the ears are consistent: the Bayes factor in half-octave windows, equality against a 1.5 and 3 dB difference. Blended by the probability of equality, it did about as well as the prior (0.49 of the peak) with slightly overconfident error bars. Pooled outright where that probability is over 1/2, it gained least and added false corrections, from the steps between pooled and separate.

## Shared noise

- **One noise per ear fits.** On pilot data, letting each profile have its own noise improved the evidence by much less than chance would for the extra parameters, and each profile's own optimum was poorly pinned down. Noise bands and pure tones share without trouble.
- **Small profiles bias it.** Through the real scheduler, with a true $\sigma_0$ of 1.5 dB (16 simulated listeners each), the shared estimate's median was 1.36 dB from one profile of 2 × 100 trials and 1.46 from three, but 0.49 from four profiles of one 100-comparison session each. A profile of 3 × 200 trials gave 1.27 with one new 60-trial profile added and 0.65 with three. Hence the 200-trial minimum for each member.
- **How much one session moves it.** Moving $\sigma_0$ by 5%, or $d_0$ or $r$ by 10%, moves a profile's $L$ by 0.02 to 0.05 dB RMS (0.13 dB at most) and its SDs by about 3%; one session moves the shared values by about that much.
- **The time-order bias isn't shared.** In pilot data it differed clearly between headphones (not as drift: their sessions interleaved in time), and each profile's $\beta_\text{o}$ is already well determined, so sharing it would gain little and remove a real difference.
- **Why speakers need it.** With 24- or 40-trial blocks, each block's deviation absorbs its answers and a speaker profile's own noise estimate collapses (see "Simulations for speakers").

## Treble noise

$r$ was checked on known contours, 40 simulations for each of six ears, against the same fit with $r$ held at 1.

| True $r$ | Fit | $L$ RMS error (below 8 kHz, above) | 95% coverage | Median $r$ read |
| --- | --- | --- | --- | --- |
| 1 | $r = 1$ | 1.47 dB (1.42, 1.54) | 96.6% | |
| 1 | $r$ fitted | 1.48 dB (1.41, 1.60) | 96.4% | 1.13 |
| 2.4 | $r = 1$ | 1.83 dB (1.73, 2.00) | 96.4% | |
| 2.4 | $r$ fitted | 1.79 dB (1.55, 2.26) | 96.0% | 2.19 |

Fitting $r$ costs almost nothing when it isn't needed, but it doesn't help uniformly when it is: the contour below 8 kHz gains 10%, and the treble loses 13%. The likely reason, not verified, is that noisier treble answers leave more to the smoothness prior. $r$ reads about 13% high when the truth is 1, so values up to about 1.4 aren't evidence of a rise.

## Noise variants not adopted

Compared on pilot data by evidence and cross-validated log-likelihood:

- **Noise linear in the pair's separation** (in octaves or in Hz): no effect, or mostly mimicking the treble effect. Trial separations cluster, so the form is barely testable.
- **A separate time-order bias, or separate noise, on replay trials.** Noise on replay trials reads about twice as high, but a replay is chosen after hearing the pair, so replayed trials are selected on the noisy percept: a simulated listener with fixed noise who replays near-zero percepts reproduces the ratio. Either way, the term barely changes the contour on simulated data ($L$'s RMS error 1.38 to 1.40 dB if the cause is selection, 1.83 to 1.75 dB if replay really adds noise, coverage unchanged). It improves prediction of the answers, not the measurement.
- **Other links than the probit.** Much heavier tails (Cauchy) and lighter ones (generalised normal) predicted clearly worse. Moderately heavier tails (logistic, Student-t with 3 or 5 degrees of freedom) gained a little held out, but simulated Gaussian listeners gain as much evidence about half the time, and the contours moved by 0.3 dB at most, so the link stays Gaussian.
- **Hard against easy trials.** The ratio of the noise fitted on hard trials to easy ones matched what simulated Gaussian listeners give.

## Pitch bias

- **A constant bias** (the higher interval heard a fixed amount louder, whatever the separation and frequency) was negligible on pilot data, and too small to explain the contours' tilt, which was mostly the headphones' own.
- **A treble bias** is what the data supported: absent below 2 to 4 kHz and present above, growing with separation up to about a quarter octave. In 40 simulated listeners per truth without a bias (real fits' contours and noise, their real trial design, answers resampled), the evidence gain stayed below 2.6 nats, against 10 to 13 on pilot data. A truth three times rougher than the fit moved the estimate by under 0.1 dB, so over-smoothing a rising treble doesn't look like a bias. It was positive on every headphone ear, so it's the listener's.
- **What it explains.** It lowered the loudness contours' treble excess by a few dB, part of the loudness-threshold gap's excess but not all. Shapes that keep growing to a third of an octave or more could explain all of it, but they approach a bias proportional to the separation, which can't be told from a tilt of $L$, and their evidence is lower.
- **What would settle it.** Trials between bands 1 to 2 octaves apart, compared with the chained short ones, would pin down how the bias grows with separation, and with it how much of the gap is the method's rather than the listener's hearing. The ISO 226 contours come from comparisons with 1 kHz, not from chains of neighbours.

## Soft rejection

On known contours (40 simulations for each of six ears), two runs from the same contour differ by 1.78 dB RMS in the target with the hard test, 1.76 at width 0.5 and 1.74 at width 1, with the error against the truth unchanged. Soft rejection removes the jumps a feature makes as it crosses the threshold (about a third of the largest target changes between nearby fits in pilot data), but doesn't reduce false left/right imbalance: that's measurement noise.

## Filter fit

The fit used to weight by 1/SD and stop within 2 SD, so it could drift up to about 2.5 dB from the target in the treble, where the SD is largest, and jump by itself by a few dB with no change in the target, mostly when the filter count changed by one. Plain dB with a 0.5 dB tolerance keeps the filters on the target. A 1 dB tolerance jumps a little less, but a feature's filter then appears only when its target passes 1 dB, about 1.4 dB at once on a single peak, against 0.7 dB at 0.5 dB.

On known contours (40 simulations per ear, RMS dB, default settings):

| Rule | Filters to truth | Two runs from one contour, total | Narrow filters, mean, most |
| --- | --- | --- | --- |
| 1/SD, within 2 SD (before) | 1.54 | 0.98 | 5.3, 9 |
| Plain dB, within 0.5 dB | 1.48 | 1.00 | 9.8, 18 |

So accuracy and false left/right difference don't change: the rule keeps the filters on the target, and the noise is in the target.

The stop once also counted the fade above $f_\text{hi}$. An error there can't close, so about 9% of runs at 0.75 dB used 14 to 20 narrow filters on a chain of Q 16 filters, and with all the bands gone they lost compensation, moving the total by up to 5 dB. With the stop inside the range and bands held back, no run reaches the budget of 24. With the budget tightened, compensation is about as close to its goal at 6 bands as at 32, and only the narrow corrections suffer.

## Joint baseline

Validation used 300 simulated listeners per scenario (3 to 6 features, 3 to 9 dB, Q 2 to 10, three sessions of 200 trials), all against ISO 226. *Standard* listeners are on ISO 226. *Contour* listeners have two broad Gaussians off ISO 226, −6 to 0 dB near 2 to 3.5 kHz and +5 to +13 dB near 7 to 11 kHz, the condition pilot data showed. The tipping path scales each fit's error bars from 0.8 to 1.2 in 2.5% steps.

| Check | Robust | Joint |
| --- | --- | --- |
| Contour listeners (120), tipping path: median, 90th percentile, largest step; share over 1 dB | 0.12, 5.8, 13.1 dB; 23% | 0.04, 0.20, 1.2 dB; 1% |
| Standard: target RMS error; misses, false corrections per ear; median share corrected (peaks, dips) | 1.674 dB; 0.25, 0.50; 0.68, 0.53 | −0.024 ± 0.013 dB against robust; 0.22, 0.49; 0.67, 0.53 |
| Contour: the same | 2.030 dB; 0.75, 1.39; 0.29, 0.46 | +0.004 ± 0.024 dB against robust; 0.76, 1.35; 0.30, 0.46 |

On pilot data the largest step along the same path fell from up to about 2 dB to about 0.25 dB, and two seeds agreed within 0.02 dB. The aims weren't all met: some steps are still above 0.2 dB, and jittering a contour by 0.3 SD can still move the baseline by a few dB. Those come from the data, not the sampler: the posterior's weight on each reading moves with them. The floor trades steps against false corrections: at 1 dB, 90% of the contour listeners' steps were under 0.13 dB, but false corrections rose by 0.14 to 0.23 per ear.

**Residual covariance with fixed weights.** A version holding each point's posterior feature probability fixed, as the robust fit holds its weights, was tried with an earlier sampler and no floor: on known contours it made 0.07 to 0.22 more false corrections per ear, against 0.02 to 0.07 fewer misses.

**The averaged Jacobian.** Against a parametric bootstrap (800 refits to the data perturbed by $\Sigma_D$, both ears, on five real profiles), the residual's SD from the local Jacobian was off by a factor of 0.49 to 2.07 point by point (median ratio per profile 0.95 to 1.30, one ear's treble median 1.89). From the averaged Jacobian, with 32 refits, it was 0.71 to 1.22 (medians 0.95 to 0.99); 64 refits narrowed that only to 0.71 to 1.10. Using 500 importance draws per proposal in the refits instead of 4,000 changed nothing measurable. Standard deviations taken from the refits directly, without $J$, were noisier (0.38 to 1.83 at 16 refits, 0.61 to 1.40 at 64). On known contours, a 5 dB treble shelf with correlated error ($\Sigma_D$ half white, half smooth over 0.5 octave, SD 0.8 dB), the local Jacobian put the treble residual's SD at 0.6 of the bootstrap's, the averaged one at 1.06. Later, on five profiles against a 300-draw bootstrap (pooling four sets of refits), 32 independent perturbations did a little better than 16 antithetic pairs: RMS log error 0.094 against 0.105, with the median ratio 0.95 either way. Where the baseline's response over the data's error is lopsided rather than straight (a treble block near the edge between readings), any 32-refit estimate scatters by about ±15% from one set of refits to another.

**A blend, not adopted.** The averaged Jacobian's covariance rescaled point by point to the refits' own residual SD, with the log ratio smoothed over ½ octave. It removes the Jacobian's slight low bias (median 0.98 against 0.95) but adds the refits' noise: RMS log error 0.112 at 32 refits and 0.093 at 64, against 0.094 to 0.097 for the averaged Jacobian alone. It would be worth it for higher accuracy at about 100 refits (some 3 s per profile).

**Tried first: a dictionary of bumps.** A smooth tonality plus a regularised horseshoe over a dictionary of about 490 RBJ-shaped bumps no wider than $W$, sampled by Gibbs, failed on two counts. The sampler didn't mix: chains started with every bump off and with every bump on disagreed by several dB, against an aim of 0.1 dB. And bumps tile: two or three adjacent bumps no wider than $W$ sum to anything broad, so the baseline sank to the bottom of the contour. A single moment-matched importance sampler also collapsed on a third of the contour listeners, which the tempering, the mode proposals and the multiple importance sampling fix.

## Shared baseline

80 simulated two-ear listeners in each of three scenarios. Every listener has its own tilt and a contour off ISO 226 in both ears (−6 to 0 dB near 2 to 3.5 kHz, +5 to +13 dB near 7 to 11 kHz), and 3 to 6 random features per ear, independent between the ears (3 to 9 dB, Q 2 to 10), with three sessions of 200 trials per ear. *Same*: the ears' broad shape is identical. *Shelf*: one ear has an extra ±2 to 4 dB, 1 to 1.5-octave bump at 8 to 12 kHz, about the L−R differences pilot data showed above 8 kHz. *Tilt*: the ears' tilts differ by 0.3 to 0.6 dB per octave. The truth is each ear's features alone, since broad shape is kept.

| Scenario | Baseline | Target RMS error, separate | Shared − separate (± SE) | 5th, 95th percentile per ear | False corrections per ear |
| --- | --- | --- | --- | --- | --- |
| Same | robust | 2.380 dB | +0.018 ± 0.029 | −0.42, +0.66 | 0.56 → 0.49 |
| Same | joint | 2.431 dB | −0.041 ± 0.033 | −0.66, +0.53 | 0.49 → 0.47 |
| Shelf | robust | 2.355 dB | +0.009 ± 0.033 | −0.56, +0.77 | 0.53 → 0.51 |
| Shelf | joint | 2.417 dB | −0.028 ± 0.032 | −0.71, +0.52 | 0.48 → 0.44 |
| Tilt | robust | 2.412 dB | −0.030 ± 0.037 | −0.68, +0.60 | 0.61 → 0.56 |
| Tilt | joint | 2.409 dB | −0.030 ± 0.041 | −0.63, +0.81 | 0.54 → 0.45 |

On average it's neutral, with slightly fewer false corrections, and the broad differences between the ears cost nothing measurable: they're broad, so they're kept either way. Single ears move by up to about 2 dB either way. On pilot data it made the two ears' corrections more alike, which was the point.

**A per-ear tilt as well** was tried: each ear gets a level and a slope. In simulation it had the narrowest spread, but on pilot data it gave back most of the difference: a slope between the ears can absorb a broad treble difference. Not adopted, since the point is one broad shape.

## Robust baseline alternatives

Two other ways to stop the robust baseline tipping were tried and rejected:

- **Scaling the robust weights by the residuals' own spread** (MAD, or a lower quantile), held from the Huber pass. That makes the baseline exactly immune to the error bars' scale. But on real fits even the lowest tenth of the residuals sits 1.2 to 7 SD off the stiff baseline, so no noise-only scale exists. The cutoff in effect grows several-fold, the baseline bends into the features, and targets moved by up to 4 dB on ears that never tipped. On known contours it was slightly worse throughout (target +0.03 dB RMS, +0.08 false corrections per ear).
- **A rolling-ball (morphological) baseline**: the average of opening $\circ$ closing and closing $\circ$ opening with a flat element of width 0.5 to 2 $W$ on the lightly smoothed contour, then smoothed. It can't tip: it ignores the error bars' scale entirely. But a flat element only clips a feature where it's narrower than the element, so a feature's skirts stay in the baseline. On known contours, at every width tried, it corrected less of each feature: about 45% against 60%, and dips worst (median 0.33 against 0.69). Feature error rose 0.5 dB and target error 0.1 to 0.2 dB RMS, though with fewer false corrections. In the multi-headphone simulator's contour scenario, against ISO 226, it was about even with the spline at $W$ (narrow-correction error 2.3 against 2.4 dB) and worse when wider, while the consensus reference brought either to 1.0 to 1.1 dB. The reference matters far more there than the baseline does.

# Known limitations

- **The MAP isn't unique.** The lapse term makes the posterior non-concave, so two nearby solutions can exist. On one simulated data set, moving $\sigma_0$ from 1.12 to 1.15 dB moved the contour by up to 1 dB, with nothing else changed. Which solution a fit lands on can depend on small changes to the noise parameters, which is one way a feature near the threshold can flip. Over 45 seeds this averages out (0.66 dB shape error, 1.12 worst).
- **The robust baseline can tip.** Its Tukey weights depend on residual/SD. When a block wider than $W$ sits far off the reference, the baseline either rises to meet it or rejects it as a feature, and the choice can turn on the error bars' scale. Two solutions coexist near the edge.
    - On pilot data, a block 8 to 15 dB above the rest moved the baseline by several dB, and the target by up to 6 dB, for a 2.5% change in the error bars' scale.
    - Any change that shrinks the error bars can tip it, the channel-balance prior included, and so can a new session.
    - Against the consensus reference the block is mostly in the reference, and the baseline is stable (0.4 dB at most per 2.5%).
    - The simulated listeners hardly ever tip (0.5% of them by over 1 dB per 2.5% of SD): they follow ISO 226 closely. The multi-headphone simulator's "contour" scenario has the real condition.
    - The joint baseline, the default, reduces the largest step to about 0.25 dB. Two other fixes were rejected (see "Robust baseline alternatives" under "Design evidence").
    - A shared baseline doesn't stop it tipping, but both ears now tip together.
- **Some covariance between the ears is left out.** The residual's error bars take in the two-ear fit's covariance between the curves and a shared anchor's, but not the other consensus members' own covariance between their ears (see "Shared baseline").
- **Broad corrections are only as good as the reference.** With `--broad-strength` above 0, individual ears can sit several dB off ISO 226 in the ear-gain region, which is why tonality is kept by default.
- **The treble is noisy.** Fit variability above about 8 kHz is high. Reseats and the seating model mitigate it; the correction range stops at 13.1 kHz by default and shouldn't go below 12 kHz unless the measured range itself stops short (a listener's hearing, say).
- **Some results were measured against ISO 226** (`free`), before `diffuse` became the default reference and the simulated listeners' shape, and weren't rerun. They're marked "against ISO 226".
- **Equaliser's (macOS) handling of imported Q and filter mode is unverified.**
- **The consensus reference's $\eta$ is treated as fixed in its error bars.** $\eta$ depends on the data (through $v$ and the speakers' gain), but $E$'s covariance holds it, and the soft medians' weights, at their values. Monte Carlo with $k$ fixed agrees within about 10%; the extra spread from $k$ itself isn't counted.
- **Speakers only reach the narrow part.** The 0.75-octave split puts part of any shared feature into the broad median, which speakers can't touch, so a wide coupling peak can only be partly removed. Narrowing the split would hand the speakers more, and more of their colouration with it. (Criterion 3's failure isn't this: its coupling peak isn't resolved in the headphone fits at all.)
- **One speaker's colouration can pass for the listener's.** Its colouration can't be estimated without a second speaker; it's taken as 1 dB, and a colouration shaped like a headphone feature moves the gain however large it's assumed. The report says when the speaker evidence rests on one device.

# Open questions

- **Seating priors and shape.** The $\tau_\text{seat}$ prior medians and the three-value shape need tuning on more data. Criterion 11 is accepted as partly met for now; if a Gaussian $u_g$ keeps handling on-or-off resonances badly, even with the median rule, a heavy-tailed $u_g$ is the next thing to try.
- **Minimum widths.** 1/12 octave may miss the narrowest features at $k = 2$, so $k$ and the width should be chosen together. The narrow test has a related weakness: "two adjacent points" means 1/24 octave on most of a fit's grid and 1/48 where it's refined. Should it move to a width in octaves too? That would change existing corrections.
- **The $\tau_\text{hp}$ floor.** 0.5 dB is a judgment call, so that the most-measured headphone can't dominate where the profiles happen to agree. Tune it in the simulator.
- **IEMs in the consensus.** Excluded by default, because they lack the pinna and concha. They could be allowed as hearing-only evidence, separating hearing from ear acoustics. Not needed for corrections, so deferred.
- **Heavier tails for the channel balance.** See "Channel balance".

# Speaker profiles

**Built.** Speaker profiles, the block runner, the position plan and the position model (`session/speaker.py`, the runner's speaker mode, `fit/run.py`'s `SPEAKER_PRIORS`, `sim/speaker.py`), speakers in the consensus reference (`fit/consensus.py`; see "Consensus reference"), and the speaker reference ("Speaker reference" below). In this section a group $g$ is a speaker block, which is one session.

**In brief.** Speaker profiles answer the same question as the profile comparison and the consensus: which narrow features belong to the listener, and which to the headphone. They add one thing the headphones can't show: a feature every headphone shares may still be an over-ear coupling artifact, because no speaker has it. A speaker is measured in many short blocks, each at a different position, with the other ear plugged; the hierarchical model averages the positions into one direction-averaged contour per ear. Listed in a consensus reference, that contour decides how much of the headphones' shared narrow structure the reference keeps. It can take a shared feature out of the reference, so it's corrected, but never create a correction of its own. Used as a speaker reference instead, it's the reference itself. Speakers are downstream of the cached perceptual fits, so like every other setting they can be switched on and off without new trials.

## Speaker sessions

**Setup.**

- `flatiron profiles new LISTENER/NAME --kind speaker --channel L` (or `R`): the output channel that drives the speaker. Only one speaker plays: two playing the same burst would comb-filter at the ear. A profile with sessions can't change to or from kind `speaker`, since its sessions mean different things.
- About 1 m away, at least 0.7 m, facing the listener. The level screen runs as usual, once a run.
- **NOT BUILT:** a warning when the level is unusually high (speakers need more drive than headphones, and the room is open); a one-off quiet-room check, in which the listener confirms they can't hear the burst with the speaker muted; and logging the distance, with arm's length marked as near field.

**Blocks.**

- One block = one session file = one open ear and one position, 32 answered trials by default (catch trials and retakes count), about a minute and a half (`measure --block`, 16 to 60). Short blocks are better: more positions average the treble better, and with the listener's noise known, block length matters little otherwise (see "Simulations for speakers").
- **The position plan:** five directions around the open ear (straight ahead, 30° and 60° toward it, side-on, and a rear quarter, turning the chair away), each at three heights (ear level, and about 30° above and below), so 15 positions per ear and 30 blocks in all. Angles are from the head facing straight ahead, upright and level, and the screen puts them that way: "30° above and 60° to the left of your head", about 1 m away. Height comes from moving the speaker, never tilting the head: a tilted head gives the intended height only straight ahead (tilted 30° forward, a side-on speaker is level with the ears and a rear-quarter one below them). At 32 trials that's 480 per ear, which met criterion 7. Prefer turning the chair or head over moving the speaker: it then always faces the listener, so its own on-axis colouration stays the same across positions.
- **Order:** the ears switch every five blocks, to spread fatigue between them, and each run of five is one height. So the speaker's height changes once every five blocks and only the chair turns in between: L at ear level, R at ear level, L high, R high, L low, R low. Within each run of five the directions come in a shuffled order, fixed per profile (seeded by its name and creation time) so a resumed plan keeps it. Whatever comes of having just moved the earplug, or of a run's first blocks, then doesn't always land on the same direction. The direction average is the same either way, since every run of five has one first block, but the per-position residuals and any later model of direction aren't confounded with it. `measure` goes block after block, each starting with a screen giving the position, and, when the open ear changes, one before it just for moving the earplug: with the directions shuffled, a switch isn't marked by the block being straight ahead. The next block is the plan's first position without one, so stopping and starting again picks up where it left off. A block with any answers counts as done.
- **The plan's end:** `measure` stops when every position has a block. Repeating positions isn't supported: blocks at the same nominal position aren't independent draws, so they'd need a nested model (a position's effect shared by its blocks, plus a small placement deviation for each), and the plan doesn't need repeats. Blocks that do share a position (a block relabelled by hand after a placement mistake) are one group in the fit, sharing one deviation, with no placement deviation between them. Repeats would add little anyway: what limits the direction average is having sampled only 15 directions per ear, an error of roughly $\tau_\text{pos}/\sqrt{15}$ (about 0.3, 0.5 and 1 dB at 5, 8 and 12 kHz), and more trials at the same positions don't shrink it. **NOT BUILT:** a second-pass plan, which `measure` would offer once the first is done: 30 more blocks at new positions between the first plan's (directions such as 15°, 45°, 75°, 110° and 160°, at about ±15°), the same ear switching and shuffling. New directions are new draws, so they need no new model and they shrink that sampling error (to about $\tau_\text{pos}/\sqrt{30}$). **NOT BUILT:** typed position labels, and optional numbers (azimuth, elevation, distance) for positions off the plan.
- No seating step. Positions are supposed to differ, and that variation is modelled instead.

**Trials.**

- Same tones, level offsets, rove, catch trials, undo and reaction-time logging as headphone trials. Bursts go to the speaker's channel. The trial's ear is the open ear, and only that ear is scheduled.
- Adaptive selection runs on the pooled speaker model (below), not per block, so a block's trials are spent where the average contour is least certain. A fixed set of anchor pairs repeated across blocks was tried and didn't help (see "Simulations for speakers").
- The grid is refined when a block starts, from the fit of the blocks so far: a block is shorter than the scheduler's 50-trial refinement interval, so it would otherwise never refine.
- The noise is the listener's ("Shared noise"), held for the block like any session's. Speaker trials don't count toward it: a profile's own noise estimate collapses with blocks this short. Until some headphone or IEM profile has 200 trials in the ear, the prior's noise is used, and `measure` says so.
- The channel check is replaced by the plug prompt. A plugged ear can't be verified by listening, so it's a confirmation only, recorded as `plugged` in the session file.

## Positions as random effects

This is the perceptual model with blocks as the groups. Per ear, the loudness contour at block $g$ is $L(f) + u_g(f)$:

- $L$ is the quantity of interest: the average over the plan's directions, with each position weighted equally. It has the same priors as a headphone $L$.
- $u_g$ is block $g$'s deviation, with amplitude $\tau_\text{pos}(f)$ and correlation width 1/12 octave.
- With 32 trials a block can't pin down its own $u_g$. The model doesn't need it to: $L$'s uncertainty includes $\tau_\text{pos}^2$ divided by the number of positions. That's what "averaged, not rejected" means in practice.
- $\tau_\text{pos}$ uses the three seating-spread values, fixed at 1, 2.1 and 4 dB at 5, 8 and 12 kHz (1 dB rising log-linearly to 4 dB). The fixed spread is an assumption, so the report labels it as one. It isn't estimated: with the noise borrowed from the headphones even slightly off, an estimate absorbs the difference (see "Simulations for speakers").
- The noise, the balance prior and the shared baseline are as for a headphone. The balance prior suits a speaker at least as well: both ears hear the same speaker.
- The result is a perceptual fit like any other ($\hat L$ with covariance). `report` shows its contour and features, with no filters and no preamp; `export`, `verify`, `audition` and `tone` refuse a speaker profile. In `compare` it's drawn dashed and doesn't count toward the alignment unless `--include-kind speaker` (or fewer than two headphones are compared). In a consensus reference it only gates the headphones' narrow part.

The SD covers the sampling of positions and the judgment noise. It doesn't cover bias from the plan itself: 15 fixed directions aren't a random draw, so if they miss a region, nothing in the error bars shows that.

Averaging in dB fills in a moving notch less than a true diffuse-field (power) average would. "Open questions for speakers" covers whether that's worth correcting.

## Speaker reference

**In brief.** `config -r speaker:A` uses a speaker profile's direction-averaged loudness contour as $E$ directly. With a reference-class monitor in a well-treated room it's the closest Flatiron gets to measuring the listener's own HRTF the way it measures a headphone. `speaker:A,B` takes several speakers' soft median. Unlike a speaker in a consensus, which only gates the headphones' shared narrow structure, here the speakers are the reference, broad shape and all, so their colouration and the room's go straight into the correction; `--reference-broad diffuse` or `free` keeps only their narrow structure, on a built-in broad shape.

- **Members.** Speaker profiles of the same listener, listed by name, never the profile being corrected. Profiles that share trials through pooling can't be used together, as for a consensus, and their fits take the corrected profile's `--balance`, as a consensus's members do.
- **One speaker.** $E$ is its $\hat L$ on its own grid, mean removed, with its covariance plus its colouration: $\Sigma_E = \Sigma_{\hat L} + C$, where $C$ is $\sigma_\text{spk}^2$ correlated over 1/12 octave, as in the consensus (step 7). $E$ is independent of the headphone's fit, so $\Sigma_D = \Sigma_L + A\,\Sigma_E A^{\mathsf T}$, with $A$ the interpolation onto the headphone's grid.
- **Several.** Their soft median, each with its colouration in its covariance and its own constant offset fitted by the same robust loss (as the consensus's broad part is; "Consensus reference", step 4), on the common grid. With two, that's their precision-weighted mean, and the report says so.
- **Colouration** (`--speaker-colouration`, default `auto`): estimated from how much two or more speakers' narrow parts differ beyond their noise, pooled over pairs and both ears, as for a consensus; else 1 dB. It only widens the error bars, so a feature has to stand further out of a coloured speaker's reference to count. A speaker's broad colouration (its tilt, the room's modes) isn't in it; that's what `--reference-broad` is for.
- **Broad shape** (`--reference-broad`). `measured`, the default: the speakers' own. `diffuse` or `free`: each speaker is split with the consensus's 0.75-octave smoother, and $E$ is that reference's broad part plus the speakers' narrow part (or the soft median of their narrow parts), with their covariances added. The broad part is the contour at `--phon`, which `config` and `report` warn about.
- **The threshold fit.** A speaker reference has no threshold version until speakers have threshold sessions, so it can't be used with `--threshold-fit` (see "Threshold-anchored reference").
- **Range.** The correction stays inside what the speakers' common grid covers, as it does for a consensus.
- **Report.** The reference line names the speakers and any built-in broad shape; the notes give the colouration and where it came from, and with one speaker warn that its colouration and the room's can't be told from the listener's own structure. The reference figure draws $E$ (±1 SD) and its broad part.
- It isn't validated in simulation: whether it beats the standard references depends on the speaker and the room, which a simulation can only assume.

## What the speaker work adds

| Command | Option | Does |
| --- | --- | --- |
| `profiles new` | `--kind speaker --channel L` or `R` | A speaker profile, and the channel that drives the speaker |
| `measure` | `--block N` (speaker only, 16 to 60, default 32) | Runs speaker blocks down the position plan; refuses `--sweep` |
| `compare` | `--include-kind speaker` | Lets speakers count toward the alignment and strips, as `iem` can |
| `simulate` | `--scenario speaker` | Criterion 7 for one simulated listener |
| `config` | `-r consensus:A,B,SPEAKER`; `--speaker-window`, `--speaker-colouration`, `--gain-sd` | Speakers in a consensus reference (see "Consensus reference") |
| `config` | `-r speaker:A[,B]`; `--speaker-colouration`, `--reference-broad` | A speaker reference (see "Speaker reference") |
| `simulate` | `--scenario consensus-speakers` | Criteria 3 to 6 for one simulated listener |

On disk:

- `profile.json`: `kind: speaker` and `channel`. A headphone profile's consensus reference lists speakers among its slugs, a speaker reference is stored as `speaker:slug,slug`, and its settings hold the speaker options.
- Speaker session files: `speaker`, holding `open_ear`, `channel`, `position` (`label`, `azimuth`, `elevation`), `block` and `plugged`. Trials are unchanged.

Modules:

- `session/speaker.py`: the position plan and its progress; the runner's speaker mode (one ear, the speaker's channel); `ui/app.py`'s block screen; `sim/speaker.py`: positions as draws from the model's prior, blocks through the real scheduler, and criterion 7.
- `fit/consensus.py`: the speakers' narrow parts in the split consensus, their gain, and the colouration and $s_\eta$ estimates; the speaker reference (`speaker_reference`); `sim/consensus.py`: simulated speakers and criteria 3 to 6.

## Simulations for speakers

Scratch code driving the real scheduler and the hierarchical fit (with the three-value spread), one ear, 480 trials per ear in blocks of 24, 40, 60 or 120, each block a new position. Positions deviate from the population mean by a draw from the model's own prior, with $\tau_\text{pos}$ 1, 2.1 and 4 dB at 5, 8 and 12 kHz. The listener has $\sigma_0 = 1.3$ dB, treble noise ×1.5, 3% lapses and a 1 dB time-order bias; the features are the design example's. 30 simulated listeners per configuration. Error is against the population mean, level and slope removed, over 1 to 13 kHz.

With the noise known and $\tau_\text{pos}$ fixed at the truth:

| Blocks × trials | RMS error, all / above 8 kHz | Median SD, all / above 8 kHz | 1 SD coverage | Coverage, $\tau_\text{pos}$ fixed at half |
| --- | --- | --- | --- | --- |
| 20 × 24 | 0.88 / 1.07 dB | 0.91 / 1.15 dB | 0.72 | 0.65 |
| 12 × 40 | 0.90 / 1.07 dB | 0.91 / 1.20 dB | 0.71 | 0.64 |
| 8 × 60 | 1.07 / 1.30 dB | 1.04 / 1.40 dB | 0.68 | 0.60 |
| 4 × 120 | 1.00 / 1.40 dB | 1.00 / 1.46 dB | 0.71 | 0.62 |

- **Noise.** Estimated from the speaker blocks themselves, $\sigma_0$'s median was 0.11 to 0.40 dB at 24 and 40 trials a block (true 1.3), 1.0 to 1.2 at 60 (with 3 to 23% of runs below 0.5) and 1.3 to 1.4 at 120. Each short block's deviation absorbs its answers. Hence the listener's noise, and short blocks.
- **Estimating $\tau_\text{pos}$.** With the noise known and a nearly flat prior, the median estimate at each of the three frequencies was 0.55 to 1.3 times the truth at every block size, with 10–90% ranges as wide as 0.45 to 1.9 times; all three were within a factor of 1.5 in 13 to 47% of runs. Coverage stayed at 0.66 to 0.73. With the noise estimated as well, it ran to the 15 dB bound at 24 and 40 trials a block: the runaway an earlier prototype saw, which held the noise fixed but used random pairs and 192 trials.
- **Noise borrowed and off** (24- and 40-trial blocks, 30 listeners each): with $\tau_\text{pos}$ fixed, giving the fit $\sigma_0$ 25% low, 33% high, or treble noise ×1 against a true ×1.5 left the RMS error at 0.89 to 0.92 dB, and coverage moved only between 0.66 and 0.77. With $\tau_\text{pos}$ estimated (nearly flat prior), it absorbed the difference: $\sigma_0$ 25% low sent the estimates to 1.6 to 4.7 times the truth at 24 trials a block, and treble noise ×1 sent the 12 kHz value to the 15 dB bound, while coverage stayed at 0.69 to 0.85. The estimate would be meaningless as a finding, so $\tau_\text{pos}$ is fixed.
- **Anchor pairs.** A quarter of each block on a fixed set of pairs 1/6 octave apart, repeated across blocks (six pairs once each, or three twice), changed neither the contour's error (within ±0.1 dB RMS) nor the $\tau_\text{pos}$ estimates. Repeats in a block are what would make positions comparable, and a few per block are too few against a deviation's dozens of free dimensions. They aren't used.

## Open questions for speakers

- **dB vs power averaging over positions.** A diffuse field averages power, which fills in moving notches more than averaging perceived dB does. A power average of per-position posteriors is possible, but each position is barely measured, so it'd be noisy. Proposed: dB averaging, with the expected bias at notch frequencies estimated in the simulator before deciding.
- **The default $\sigma_\text{cup}$.** In the consensus it's 1 dB of narrow structure (`--coupling`), and it mostly sets how little of the headphones' shared narrow structure is kept below about 4 kHz, where $a$ is small. Too small, and a coupling artifact every headphone shows stays in the reference; too large, and the listener's own treble structure is partly corrected even without speakers. (The joint model's open question, whether its Gaussian $\mathrm{cup}$ prior would ever let speakers remove a 4 dB peak, no longer applies.)
- **Is the assumed $\tau_\text{pos}$ right?** It can't be estimated from the speaker blocks alone without the borrowed noise being exact (see "Simulations for speakers"). Real speaker data, compared across the plan's positions in the per-position panel of the report, are the check.
- **The open ear.** Earplug attenuation and bone conduction should leave the plugged ear about 30 dB down in the treble, enough for loudness comparisons in the open ear. A block with the "plugged" ear actually open should look different; that check is deferred until there's real speaker data.
- **Room.** The position spread absorbs room comb filtering along with HRTF variation. A small, reflective room may make $\tau_\text{pos}$ large enough that speakers rarely move a decision. With $\tau_\text{pos}$ fixed, the model can't see that, so whether to estimate it matters here too. The report should show weak speaker evidence as weak, not hide it.

# Sources

- [PipeWire filter-chain documentation](https://docs.pipewire.org/devel/page_module_filter_chain.html)
- [LSP Parametric Equalizer x32 LeftRight (GStreamer LV2 listing)](https://gstreamer.freedesktop.org/documentation/lv2/lsp-plug-in-plugins-lv2-para-equalizer-x32-lr.html)
- [Equaliser for macOS (cvknage/equaliser)](https://github.com/cvknage/equaliser)
- [EasyEffects preset example with left/right bands](https://gist.github.com/ryuukk/1702e352b4de3217cad1e971cb46e181)
