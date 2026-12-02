# Flatiron

Flatiron is software designed to estimate the upper-mid and treble frequency response of headphones and generate corrective EQ profiles, with a specific aim of smoothing out narrow treble resonances. This is a subset of what other auto-EQ software claims to do; however, most such existing software is based on measurements of headphones on standardized test rigs, whereas both the real frequency response you experience from any given headphone and the ideal target curve will depend on your specific anatomy, meaning the results are often lackluster, especially in the treble. In contrast, Flatiron estimates the behavior of your exact headphones on your exact head through a series of perceived loudness trials.

Of course, this approach has its own drawbacks. See [How it works](#how-it-works) for more information.

## Installation

Flatiron can be installed system-wide by cloning this repository and running one of the following commands from the directory root.
```sh
uv tool install -e .
# or
pip install .
```
Alternatively, it can be invoked locally without installation as `uv run flatiron`.

## Usage

Some common commands and options are described below. For full usage instructions, use the `--help/-h` flag or see [the design doc](DESIGN.md).

### Quick start

```sh
# create a new profile for a pair of headphones
flatiron profiles new HD600

# perform the listening trials
flatiron measure HD600
flatiron measure --threshold HD600

# view a report of the measured loudness contour
flatiron report HD600

# generate a corrective EQ preset
flatiron export HD600 --target easyeffects -o HD600.json
```
Before measurement, you may also want to adjust the upper end of the measured frequency range with `flatiron config --default-max-measured <N>k`. This value should be set to the highest frequency you can hear clearly at reasonable volume, probably about 1 kHz below the absolute upper threshold of your hearing, which can be determined by a tone sweep (e.g. with `flatiron tone`). The default is `15k`.

### Profiles and listeners

Each listening device (headphone or speaker) has its own _profile_, which is associated to a single _listener_. Profiles are specified with the syntax `<LISTENER>/<PROFILE>`, but if only a single listener exists then the listener can be omitted, as in the examples above. By default there is a single listener called `default`. If only a single profile exists it can be omitted as well. A listener should correspond to a single individual who is performing the tests; certain configuration options and fitted parameters of the perceptual model are shared across all profiles for the same listener.

Profiles are managed with `flatiron profiles` and listeners with `flatiron listeners`. Running either command bare prints a list, and each has `new`, `rename`, and `delete` subcommands.

### Measurement

 `flatiron measure <PROFILE>` begins a measurement run for the specified profile. Measurements are divided into _sessions_ of fixed length, each of which contains a number of _trials_. During each trial, one or more tones will be played after which you'll be prompted for some kind of input, the details of which depend on the type of measurement chosen. In all cases, the tones can be replayed any number of times with spacebar before answering. An active session can be quit at any time with "Q" or "Esc" and your responses up to that point will still be saved.

The default measurement type is the comparison test. Two tones will be played at different frequencies and volumes and you'll be asked to select the one that sounds louder. This is the primary method used to calculate the loudness contour and is the only measurement type that is strictly necessary to generate a corrective EQ preset for a profile.

The other primary type is the threshold test which is selected with `--threshold`. In this case, only a single, very quiet tone will be played and you'll be asked to select which of two time intervals it occurred in. If you don't think you heard any tone at all you can skip the trial with "N". This test is best done in a quiet environment. It has less resolution than the comparison test but is better for fixing the broadband shape of the loudness contour, which makes comparisons to standardized reference contours more reliable. Note that the `--threshold-fit` option must be set for threshold measurements to be incorporated into the contour measurement in this way.

The final measurement type is the centering test, selected with `--centre`. A single stereo burst will be played and you'll be asked which side of the center line of your head you perceived it as coming from. This can identify net channel imbalances in your headphones, which the other two test types are insensitive to, but Flatiron currently makes no attempt to correct such imbalances even if identified.

For all three test types, multiple tone types are available, which can be chosen with the `--tone` flag: band-limited noise (`noise[:DIVS]`), a warble tone (`warble[:DIVS]`), and a pure sine wave (`pure`). `DIVS` is an optional integer specifying the bandwidth of `noise` or `warble` in terms of divisions of an octave. The default is 12th-octave noise (`noise:12`), except for the centering test which uses full-octave noise (`noise:1`).

If the `--sweep` flag is present, before the sessions a tone sweep will be played. You can mark regions where you hear a rise or fall in the volume and this will be used to narrow in on frequency regions of interest during the trials.

300-400 comparison trials is enough for a basic measurement and 1000 should give a stable fit. Individual trials should go quickly; the fit assumes an element of error and randomness in your responses so it isn't necessary to overthink them. 

### Reports

`flatiron report <PROFILE>` opens an HTML page showing the measured loudness contour, planned corrections, and more for the specified profile. `flatiron compare <PROFILE1> <PROFILE2> ...` shows the loudness contours of multiple profiles overlaid. `compare -r <REFERENCE>` (repeatable, and including `consensus:` references) draws reference contours alongside them, and `compare --threshold-fit` compares the threshold-referred contours instead. `compare` ignores the profiles' own settings, but takes the relevant `config` options for that run. The `--no-html/-H` flag on either command suppresses the detailed report and prints only the simplified summary to the command line.

### Configuration

There are many options that can be configured to control the statistical model and correction scheme used. These can be set using `flatiron config <TARGET> --<OPTION1> <VALUE1> --<OPTION2> <VALUE2> ...`. `--reset <OPTION1>,<OPTION2>,...` resets the specified options to their default values, and `--reset all` resets all options. For most options, `<TARGET>` is a profile, but a handful of options are associated to listeners instead. Some of the most important options and what they control are described in [How it works](#how-it-works). `flatiron config -h` prints a full list, with detailed descriptions available in [the design doc](DESIGN.md).

### Exporting presets

`flatiron export <PROFILE> -t <PRESET FORMAT> -o <FILE>` generates a corrective EQ preset for the specified profile. The currently supported formats are `apo` (for Equalizer APO and AutoEQ), `easyeffects` (for EasyEffects and Equaliser), `lsp` (for the LSP Parametric Equalizer plugin), `pipewire` (a configuration file for a filter chain that can be dropped into `pipewire.conf.d`), and `tincan` (for [TinCan](https://github.com/daultmcc/tincan)). For `tincan`, `-o` can be left out, in which case the preset is exported directly to TinCan's preset folder.

### Validation

There are a few commands that let you verify the accuracy of a current fitted contour. `flatiron tone` is a tone generator that lets you manually sweep the frequency (in either or both ears, with any tone type) to look for resonances. This can be useful in its own right for manual EQ, but if you provide a profile you can also toggle the corrections on and off to see the effect they have. `flatiron verify` runs trials similar to `measure` but with the correction applied, and `flatiron audition` lets you toggle the corrections while playing a provided audio clip.


### Speakers

Flatiron can also measure speakers, not to produce a corrective EQ preset, but to establish a more accurate reference contour for correcting headphones. (See [References](#references) for more information.) To create a speaker profile, use `flatiron profiles new --kind speaker --channel {L|R}`. The behavior of `measure` for speaker profiles is slightly different than for headphones, with shorter sessions ("blocks") that ask you to plug a specific ear with an ear plug and change the position of your head between each. Only the comparison test type is currently supported for speakers.

## How it works

The perceived frequency response of a headphone is the product of the intrinsic frequency response of the driver and the combined acoustics of the headphone cup and your ears. A "neutral" headphone is one in which this perceived response closely matches the natural frequency response of your ears alone for far-field, environmental sounds, which is sometimes called your head-related transfer function or HRTF. Understood in this way, neutrality isn't an intrinsic property of headphones alone; a headphone may sound neutral to one listener and not to another, not because of any subjective preference but because of physiological differences. Flatiron tries to measure the perceived frequency response of a headphone on your head specifically through the perception-based tests outlined above so that major discrepancies from your HRTF can be identified and corrected with EQ. These subjective tests are much less precise than measurements on a standardized test rig, but nevertheless may still be more reliable
in the treble where resonances of the ear canal and inner ear become relevant and anatomical variance is large.

The broad pipeline is as follows:
1. A perceived _loudness contour_ is calculated from your responses during measurement trials.
2. A _reference_ contour representing (an approximation of) your HRTF is subtracted to obtain a relative loudness contour.
3. A smooth _baseline_ is fit to and then subtracted from the relative contour to give the _residual_.
4. _Features_ (either peaks or valleys) deviating significantly from the baseline are corrected with an EQ filter.

### Loudness contour measurement

The loudness contour is calculated using empirical Bayesian inference, assuming that your responses during the trials are determined by that contour plus some random noise and a few confounding perceptual biases. See [the design doc](DESIGN.md) for details of the model. An important limitation of the comparison test type is that only the relative loudness of nearby frequencies are ever directly tested, so small errors can compound to make the broad shape of the contour unreliable. One purpose of the baseline is to absorb these broadband errors, making the corrections focus on the more trustworthy narrow features, but this only partially mitigates the problem. A more direct solution is the threshold test, which doesn't suffer from the same compounding errors. When comparison and threshold trials are used together, the threshold data will be used to anchor the broadband shape of the loudness contour while the fine structure is still inferred primarily from the more precise comparison trials. This joint fit is opt-in (by default threshold trials are just ignored) and can be toggled with the `--threshold-fit` option. 

### References

Getting an accurate estimate of your HRTF is one of the hardest parts of the correction process, and Flatiron offers multiple methods, configurable with the `--reference`/`-r` option. In principle, your HRTF can be measured directly using the same perceptual testing methodology that Flatiron uses with headphones, applied to a speaker. However, this will only give usable results if you have a reference-class studio monitor and a very acoustically well-treated room. If you are so lucky, then `speaker:<PROFILE>` will use the measured loudness contour of a speaker profile directly as the reference contour (several speakers can be listed, `speaker:<PROFILE1>,<PROFILE2>,...`, and are combined much like a consensus). For the rest of us, there are a few alternatives. 

By default, the fixed, standardized loudness contours defined in ISO 389-7 and ISO 226 are used. These come in two flavors: diffuse-field (`diffuse`, the default) and free-field (`free`). The difference arises from the fact that the frequency response of the human ear varies with the direction that the sound arrives from, so a person doesn't actually have a single unambiguous HRTF. Diffuse-field resolves this by averaging over all possible incidence directions, while free-field considers only sound coming from directly ahead.

Using a standardized reference contour has the same issue as using measurements of headphones taken on a standardized rig: it doesn't account for your specific anatomy. Since HRTFs (especially in diffuse field) are generally less "spiky" than the perceived response of headphones, the problem is less dire and the standardized curves can give acceptable results, but it still isn't ideal. Also, comparison-only contours often disagree significantly with the standardized references, so augmenting with the threshold test is more or less mandatory. For these reasons, if you have access to multiple headphones of reasonable quality, the "consensus" reference may be a better option, which can be selected as `consensus:<PROFILE>[,...]`. This combines the measured loudness contours of the chosen profiles in a way that keeps only features which are present in a majority of them, under the assumption that those are more likely to be coming from your ears. The accuracy can be further improved by including a speaker profile (even a very noisy one) as well. It won't contribute directly to the consensus contour like the headphone profiles but will help identify artificial features that are nevertheless present on every headphone because of a generic acoustic interaction between your ears and any headphone cup. Lastly, if you want to use a consensus of profiles to identify narrow features unique to your HRTF but stick with the broad tonality of one of the standardized curves, the `--reference-broad {diffuse|free}` option enables this (and works the same way with a speaker reference).

### Feature identification and correction

Because of the aforementioned limitations of the measurement methodology, Flatiron is conservative by default with the EQ presets it generates. It only attempts to smooth (perhaps you could even say "iron") out large-amplitude narrow features, ignoring broad tonality and any deviations smaller than the estimated measurement error. This is achieved in a few ways. First is with the baseline (step 3 of the pipeline) which absorbs any overall tilt in the measured contour compared to the chosen reference. Then, peaks and valleys in the remaining residual are corrected only if they are both smaller than a certain width (`--width`/`-w`, default one octave) and can be distinguished from random noise with greater than a certain statistical significance (`--k-narrow`/`-k`, default 2 sigma). By setting `--broad-strength`, features wider than the selected cutoff will also be partially corrected (with 100 corresponding to full correction), with their own statistical significance threshold `--k-broad`.  

Finally, much more aggressive correction methods that shortcut steps 3 and 4 of the pipeline entirely can be selected with `--method`. `match` attempts to naively correct the measured contour to the reference, with no other limitations, and `smooth` ignores the reference entirely and simply removes any feature narrower than `--smooth-width`. (Alternatively, `smooth` can be thought of as `match` with a smoothed version of the measured contour as the reference.) These will probably give poor results but are available for experimentation.
