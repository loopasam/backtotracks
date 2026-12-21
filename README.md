![Back to Tracks — from a stereo mix to editable parts](docs/cover.svg)

**Back to Tracks** rebuilds an instrumental recording as an editable [Wavelength](https://wavelength.run/) project. Give it one song and two or three mix references. It transcribes the parts, auditions instruments and drum kits, renders new performances and compares successive mixes locally.

[Quick start](#quick-start) · [Studio setup](#studio-setup) · [Orchestration](docs/orchestration.md) · [Outputs](#outputs) · [How scoring works](#how-scoring-works) · [Tests](#tests)

> **Experimental.** Start with a short instrumental that has a steady pulse and distinct parts. The system estimates a new arrangement from the recording. It cannot recover the original studio session or recreate vocals.

## Quick start

Use **Python 3.11+** and install the [Wavelength CLI](https://github.com/austinginder/wavelength/releases). Put `wavelength` on your PATH or set `WAVELENGTH_EXE` to its full path. The built-in sampler plays instruments generated locally, so you can start without third-party plugins.

```sh
git clone https://github.com/loopasam/backtotracks.git
cd backtotracks
python -m pip install -r requirements.txt
```

Choose three different recordings. The **source** supplies the melody, timing, phrasing and arrangement. The **references** define a range for production qualities such as tonal balance, bass distribution and loudness. Pick tracks with a similar style and instrumentation. They do not need to share a key or tempo.

To check what's available on this machine, start with [Studio setup](#studio-setup). To preview the proposed instruments without choosing sounds, rendering or starting a run, use

```sh
python arrangement.py --source song.wav
```

The [arrangement planner](docs/orchestration.md#adaptive-tracks) chooses a track count for each song. A solo melody can stay on one track. A repeating call and response can become two leads with separate sounds, MIDI notes, effects and faders. The preview prints the proposed track names, note counts and reasons for each split. Use the same optional `--bpm` and `--meter` hints for preview and production.

The following command starts the full production workflow.

```sh
python reproduce.py --source song.wav --references mix-a.wav mix-b.wav --out runs/first --port 8800
```

By default, the controller can replace instruments and drum hits using Wavelength's built-in sounds and locally generated samples. To add your own library, [create an inventory](#studio-setup) and pass its directory with `--inventory runs/setup`. The inventory stays unchanged. Use `--generated-only` for the original fixed-instrument workflow.

Open [the live dashboard](http://127.0.0.1:8800/) while the command runs. Listen to the source and any pass, compare spectra, and see which adjustments the grader kept or rolled back. After the run, reopen the same dashboard with `python serve.py runs/first --port 8800`.

- **Audio inputs** must be at least four seconds long. The reader supports mono and stereo 48 kHz PCM WAV files at 16, 24 or 32 bits. Install [FFmpeg](https://ffmpeg.org/download.html) for other sample rates or formats. Use `FFMPEG_EXE` if it is outside PATH.
- **On Windows**, `.\run.ps1` accepts the same arguments as `python reproduce.py`. Set `REPRO_PYTHON` to select a specific Python executable.
- **For a quick check**, add `--max-passes 1` to render and grade the initial take. Use a fresh output directory for each experiment.

## Studio setup

Setup is a reusable inventory for the machine. It needs no song or reference tracks. Use a fresh, private directory.

```sh
python reproduce.py --setup-only --library "samples" --out runs/setup
python studio.py --verify --out runs/setup
```

- Repeat `--library` for more sample roots. Setup also reads `WAVELENGTH_SAMPLES_PATH`. Add trusted states with `--state "vst3:Instrument=patch.vstpreset"`.
- Add `--check-playback` to the scan for short synthetic MIDI checks. Discovery alone does not render audio.
- Open `Inventory.md` for coverage and warnings. `catalog.json` keeps the full file index, sample banks, kit maps, plug-ins, presets and documented effects. Setup chooses no sounds or mix settings.

To use that inventory in production, run a separate command in a fresh directory.

```sh
python reproduce.py --inventory runs/setup --source song.wav --references mix-a.wav mix-b.wav --out runs/with-library --port 8800
```

[Inventory checks and the production boundary](docs/studio.md)

## Tuning with an agent

An unattended run now tries native Wavelength changes alongside sound replacements and offline corrections. To let a model choose each trial, add `--step` to the initial command. The baseline counts against the pass budget. The run pauses before validation.

```sh
python wavelength_tools.py --run runs/first
python orchestrate.py runs/first
python orchestrate.py runs/first --preview edit.json
python orchestrate.py runs/first --trial edit.json
```

Each trial starts from the current winner. The grader decides whether to keep it. Use `--finish` when ready to lock the selection. The [orchestration guide](docs/orchestration.md) covers native edits, training feedback, replay and the optional [Codex skill](skills/backtotracks/SKILL.md). These commands run locally and make no model API calls.

## Outputs

```sh
python export.py runs/first
```

The export command builds and verifies `runs/first/Studio.zip`. Choose what to open based on what you want to change.

| I want to… | Open in the archive |
| --- | --- |
| Hear the selected mix | `master.wav` · stereo, 48 kHz, 24-bit |
| Edit the notes of individual instruments in a DAW | `Wavelength/Song.mid` |
| Inspect the inferred tracks and routing | `plan.json` and `Wavelength/choices.json` |
| Change instruments or the native arrangement | `Wavelength/job.json` and its adjacent `media/` folder |
| Remix the processed audio | `Stems/` · lead, pad, bass, drums, hats and effects return |
| Inspect a decision | `selection.json`, `validation.json` and the reports under `passes/` |

The exported job uses the winning sounds. The archive includes generated media. Third-party samples, plug-in files and saved states stay on your machine. To move a project, read `Read me.txt` in the archive for relinking instructions. The local run's `Wavelength/job.json` keeps the original paths.

The Wavelength job includes accepted native changes and precedes any offline mix corrections. MIDI cannot represent every automation curve, articulation or audio clip. To reproduce the selected master exactly, line up all six printed stems at time zero with unity gain. Include `residual.wav`, which carries shared processing and the rounding remainder.

## How scoring works

The first render gives the system a baseline. Each new proposal starts from the best accepted pass. The controller can swap individual instruments, drum hits and coordinated kits. It can also adjust instrument levels, bass timing, chord voicing, transients, dynamics, tone and stereo width. A weaker proposal stays in the history so you can inspect it without losing the better mix.

| Score | Target | What it measures |
| --- | ---: | --- |
| Music | 95/100 | Notes, harmony, drum pattern, arrangement and tempo |
| Feel | 90/100 | Accents, groove, articulation and changes in energy |
| Sound | 90/100 | Instrument character, bass weight, harmonic richness and depth |
| Production | 90/100 | Tonal balance, dynamics, stereo image, artifacts and delivery |

The grader evaluates up to **36 measures and 10 quality gates**. It chooses passes using training passages and checks reserved passages after locking the winner. The dashboard shows the full-song scores throughout. A high average can still hide a missed note or a dropout, so the gates matter too.

**Complete** means the run finished. Check `passed` in `status.json` to see whether the full render and every evaluated passage met all applicable requirements. These scores are estimates. A pitched kick can obscure the bass detector, and overlapping instruments can confuse transcription. The engine uses a single tempo grid and routes the editable instruments into five musical stems for grading.

[Read the workflow and scoring details →](docs/workflow.md)

## Running another pass

| Goal | Command or option |
| --- | --- |
| Limit the budget, including the initial take | `--max-passes 3` |
| Use less memory during grading | `--workers 1` |
| Supply a known tempo and beats per bar | `--bpm 120 --meter 4` |
| Resume an interrupted run after input staging | `python reproduce.py --out runs/first --resume` |
| Verify the selected render from the original run folder | `python replay.py runs/first` |
| See all options | `python reproduce.py --help` |

## Tests

```sh
python -m unittest discover -s . -p "test_*.py" -v
```

Set `BTT_INTEGRATION=1` with Wavelength installed to exercise unattended and stepped sessions, independent instrument changes, interruption and resume, replay and export.

Tests synthesize their own signals. Native integration tests require Wavelength and are skipped if the CLI is unavailable. The full suite has been exercised on Windows with Python 3.12, NumPy 2.3.5 and Wavelength 0.6.0.

## Local files and privacy

Processing runs locally. The optional dashboard binds to the loopback interface. Each run directory contains copies of the input audio, so keep it private. The studio export excludes the input recordings but includes generated audio, file names, hashes and measurements. Review it before sharing.

The repository contains the engine, tests and documentation. Bring your own source recording and mix references.
