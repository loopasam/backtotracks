![Back to Tracks — from a stereo mix to editable parts](docs/cover.svg)

**Back to Tracks** rebuilds an instrumental recording as an editable [Wavelength](https://wavelength.run/) project. Give it one song and two or three mix references. It transcribes the parts, synthesizes instruments, renders a new performance and compares successive mixes locally.

[Quick start](#quick-start) · [Studio setup](#studio-setup) · [Outputs](#outputs) · [How scoring works](#how-scoring-works) · [Tests](#tests)

> **Experimental.** Start with a short instrumental that has a steady pulse and distinct parts. The system estimates a new arrangement from the recording. It cannot recover the original studio session or recreate vocals.

## Quick start

Use **Python 3.11+** and install the [Wavelength CLI](https://github.com/austinginder/wavelength/releases). Put `wavelength` on your PATH or set `WAVELENGTH_EXE` to its full path. The built-in sampler plays instruments generated locally, so you can start without third-party plugins.

```sh
git clone https://github.com/loopasam/backtotracks.git
cd backtotracks
python -m pip install -r requirements.txt
```

Choose three different recordings. The **source** supplies the melody, timing, phrasing and arrangement. The **references** define a range for production qualities such as tonal balance, bass distribution and loudness. Pick tracks with a similar style and instrumentation. They do not need to share a key or tempo.

To choose instruments and stop before producing a take, start with [Studio setup](#studio-setup). The following command starts the full production workflow.

```sh
python reproduce.py --source song.wav --references mix-a.wav mix-b.wav --out runs/first --port 8800
```

Open [the live dashboard](http://127.0.0.1:8800/) while the command runs. Listen to the source and any pass, compare spectra, and see which adjustments the grader kept or rolled back. After the run, reopen the same dashboard with `python serve.py runs/first --port 8800`.

- **Audio inputs** must be at least four seconds long. The reader supports mono and stereo 48 kHz PCM WAV files at 16, 24 or 32 bits. Install [FFmpeg](https://ffmpeg.org/download.html) for other sample rates or formats. Use `FFMPEG_EXE` if it is outside PATH.
- **On Windows**, `.\run.ps1` accepts the same arguments as `python reproduce.py`. Set `REPRO_PYTHON` to select a specific Python executable.
- **For a quick check**, add `--max-passes 1` to render and grade the initial take. Use a fresh output directory for each experiment.

## Studio setup

Use a fresh, private directory. The setup command transcribes the song, measures the professional references and auditions short parts in Wavelength. It stops before the first production pass.

```sh
python reproduce.py --setup-only --source song.wav --references mix-a.wav mix-b.wav mix-c.wav --library "samples" --out runs/setup
python studio.py --verify --out runs/setup
```

- **Choose the available sounds.** Repeat `--library` for more sample roots. Setup also reads `WAVELENGTH_SAMPLES_PATH`. Optional `--state "vst3:Instrument=patch.vstpreset"` adds a trusted local instrument state. Use only plug-ins and samples you trust. With no external libraries, setup can use built-in and locally synthesized sounds.
- **Inspect the decision.** Open `Studio.md` for the chosen sounds, alternatives, levels, effects, reference ranges and gaps. The empty `studio-template.json` contains Wavelength tracks, routing and fader settings. The performance map stays separate. [Read the selection method and handoff](docs/studio.md).
- **Check repeatability.** Verification checks files, runs individual key tests and replays the short ensemble probes. A setup directory cannot be resumed as a production run. The existing full production command still designs its own sounds.

## Outputs

```sh
python export.py runs/first
```

The export command builds and verifies `runs/first/Studio.zip`. Choose what to open based on what you want to change.

| I want to… | Open in the archive |
| --- | --- |
| Hear the selected mix | `master.wav` · stereo, 48 kHz, 24-bit |
| Edit the notes in a DAW | `Wavelength/Song.mid` |
| Change instruments or the native arrangement | `Wavelength/job.json` and its adjacent `media/` folder |
| Remix the processed audio | `Stems/` · lead, pad, bass, drums, hats and effects return |
| Inspect a decision | `selection.json`, `validation.json` and the reports under `passes/` |

The MIDI and Wavelength job capture the performance **before** the offline mix corrections. To reproduce the selected master exactly, line up all six printed stems at time zero with unity gain. Include `residual.wav`, which carries the effects return and rounding remainder.

## How scoring works

The first render gives the system a baseline. Each new proposal starts from the best accepted pass. The controller can adjust instrument levels, bass timing, chord voicing, transients, dynamics, tone and stereo width. A weaker proposal stays in the history so you can inspect it without losing the better mix.

| Score | Target | What it measures |
| --- | ---: | --- |
| Music | 95/100 | Notes, harmony, drum pattern, arrangement and tempo |
| Feel | 90/100 | Accents, groove, articulation and changes in energy |
| Sound | 90/100 | Instrument character, bass weight, harmonic richness and depth |
| Production | 90/100 | Tonal balance, dynamics, stereo image, artifacts and delivery |

The grader evaluates up to **36 measures and 10 quality gates**. It chooses passes using training passages and checks reserved passages after locking the winner. The dashboard shows the full-song scores throughout. A high average can still hide a missed note or a dropout, so the gates matter too.

**Complete** means the run finished. Check `passed` in `status.json` to see whether the full render and every evaluated passage met all applicable requirements. These scores are estimates. A pitched kick can obscure the bass detector, and overlapping instruments can confuse transcription. The current engine uses a single tempo grid and five instrument roles.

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

Tests synthesize their own signals. Native integration tests require Wavelength and are skipped if the CLI is unavailable. The full suite has been exercised on Windows with Python 3.12, NumPy 2.3.5 and Wavelength 0.6.0.

## Local files and privacy

Processing runs locally. The optional dashboard binds to the loopback interface. Each run directory contains copies of the input audio, so keep it private. The studio export excludes the input recordings but includes generated audio, file names, hashes and measurements. Review it before sharing.

The repository contains the engine, tests and documentation. Bring your own source recording and mix references.
