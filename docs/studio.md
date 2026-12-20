# Selecting a studio

Run `python studio.py --help` for setup options. The same command is available through `python reproduce.py --setup-only`. Both call the same isolated entry point. Neither calls the full renderer, the production grader or the tuning controller.

## What the recordings decide

1. **The source supplies the performance.** Setup stages one source and two or three distinct professional references. The stereo analysis estimates meter, tempo, notes, accents and section boundaries. It reserves passages before choosing instruments. The initial example covers as many active roles as possible. Another contrasts in density or level. Extra passages can cover sparse parts. Each excerpt is at most four bars and 39 seconds, and shorter than the recording.
2. **The references supply a mix range.** Setup measures seven frequency bands, low bass relative to upper bass, persistent harmonics, loudness, dynamics and stereo width. Tone, bass balance and width influence the paired listening tests. Other measurements are saved for later. A range allows different professional mixes to disagree. Whole-track summaries can hide differences between sections. The four grading targets remain fixed.
3. **The machine supplies candidates.** Wavelength inventories plug-ins, synth presets and sample banks. Setup looks for one-shots in the given folders. It interleaves sources and categories for up to 12 candidates per role and adds a synthesized alternative when training data permits. The first two usable explicit states get priority. A discovered file is only a candidate. Setup does not buy, activate or install software. A player-specific map such as NKI needs a compatible instrument and saved state.

## What gets tested

The ledgers are in the private setup directory.

| File | Evidence |
| --- | --- |
| `inputs.json`, `plan.json`, `targets.json` | Input hashes, estimated performance, reserved passages and professional profiles |
| `catalog.json`, `bank.json` | Inventory, warnings and role-specific shortlists |
| `auditions.json` | Wavelength playback, estimated level adjustment, component distances and errors for each eligible excerpt |
| `pairs.json` | Up to nine combinations of the three best kicks and basses |
| `effects.json` | Matched dry and processed comparisons, including rejected options |
| `studio.json` | Selected and alternate sounds, requirements, faders, routing, effects, ensemble measurements, key checks and readiness |
| `studio-template.json`, `studio.lock.json` | Empty track template and file fingerprints |

Each instrument plays identical notes and velocities within a role. Setup separates the audition audio into estimated guides and assigns drum energy by onset proximity. Scores use relative spectral shape, envelope, attack, width and role-specific pitch, harmonic or decay features. Estimates may include other sounds. Lower distance indicates a closer match for the same part. It does not measure percent accuracy or identify the original synth.

The dry ranking gives 75% weight to the mean distance and 25% to the worst eligible passage, with a small warning penalty. A missing trial disqualifies that candidate. The kick and bass comparison gives 60% to their mean individual distance and 40% to how the pair fits the ensemble. The ensemble check includes low-frequency motion from the source.

Setup tests a fixed set of effects against the dry sound at matched RMS. The decision uses 60% isolated fit and 40% ensemble fit. To qualify, a change must improve the average by more than 0.002 without worsening any eligible passage by more than 0.008. These thresholds are heuristics. Each role can keep one effect. Setup then reopens the selected sounds together. A shared preview trim keeps the highest measured sample peak at or below −3 dBFS on the probes.

The reserved passages contribute to the initial transcription. Their audio stays out of audition matching and sound synthesis. After selection, each required key is tested alone at two velocities using synthetic notes. A silent key or missing role marks setup incomplete. This checks playback, not the realism of every articulation. The stage exits with code 2 on an incomplete configuration.

## Verify and reuse

```sh
python studio.py --verify --out runs/setup
```

Verification checks the staged recordings, the Wavelength binary, settings and local dependencies of the selected sounds and alternates. It repeats the key checks and compares the ensemble stem hashes exactly. A non-deterministic plug-in can fail strict verification. Use trusted local assets and keep them in place. A saved plug-in state may also depend on vendor-managed content outside the lock.

The template contains no notes. To attach your own Wavelength note lists in Python, use the checked handoff. It builds a dictionary in memory. The example assumes the studio has a lead part.

```python
from studio import make_job

notes = {"lead": [{"key": 60, "beat": 0, "dur": 0.5, "vel": 0.7}]}
job = make_job("runs/setup", notes)
```

Use `lead`, `pad`, `bass`, `kick`, `snare` and `hats` for the active parts. Beat positions and lengths are in quarter notes. Inactive parts and ducking without a trigger are omitted. The job has no reference audio. The full production command has its own sound-design path, so it does not automatically load a setup folder. Keep the private configuration, generated samples and input recordings out of source control.
