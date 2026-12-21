---
name: backtotracks
description: Operate BackToTracks to reconstruct an instrumental, inspect Wavelength controls, or improve a graded reproduction with native instrument, MIDI and mix edits. Use for BackToTracks projects and their production workflow.
---

# Back to Tracks

Run commands from the BackToTracks checkout. If this installation includes `local.md`, use its machine paths. Otherwise use Python 3.11+ with NumPy 2 and set `WAVELENGTH_EXE` if the CLI is outside PATH. Keep run data, proposals, audio, and library paths private.

## Choose the operation

- To inspect a source arrangement without launching production, run `python arrangement.py --source SOURCE`. Optional `--bpm` and `--meter` hints should match the planned run. This prints the proposed parts and their note counts without choosing sounds.
- For a capabilities question or setup only, inspect `python wavelength_tools.py --run INVENTORY` or `python studio.py --verify --out INVENTORY`. Omit `--run` for the cached registry. These need no song. A saved inventory chooses no sounds.
- For an authorized new reconstruction, use one source, two or three production references, an empty output folder and the requested pass budget. Start the machine-controlled session with `python reproduce.py --step --source SOURCE --references REF1 REF2 --out RUN --max-passes 7 --inventory INVENTORY`. Omit the inventory for factory and generated sounds. Count the baseline as pass one. For a live monitor across steps use `python serve.py RUN` in a separate process.
- For an existing run inspect `python orchestrate.py RUN`. Continue only within the user's scope. A preview, inspection, test, or request for advice grants no permission to render a song. Use synthetic inputs for software tests.

## Make a decision

Read `trackCount`, `roles`, `orchestration` and `tracks` from the current overview. A role may have multiple tracks or be absent. Target the exact inferred track ID for instrument changes and use its own `choices` list. Added layers inherit the source track's grading role. The shared stem scores describe the whole role, so inspect individual parts before changing them.

1. Use the current winner, `next`, training losses, failed gates and reference targets. Higher loss means a weaker fit. Use `python orchestrate.py RUN --evidence bassWeight` (or another metric) for the direction and magnitude of a difference. Use only training feedback for decisions. Keep full-song reports and reserved passages out of optimization.
2. Inspect `--job` for exact notes, routing and current controls. Look up the installed format with `python wavelength_tools.py --run RUN --detail` or `--docs effects --section Automation`. For a trusted plug-in use `--run RUN --plugin NAME --search TEXT` to resolve units and writable parameters. A listed plug-in does not guarantee working presets.
3. Form a targeted musical hypothesis. Prefer correcting a note, envelope, balance or timing problem at its source. Compare instrument or kit changes on the same performance. Use automation for changes across sections. Keep the style and expression of the source while using the reference range for production.

## Submit a trial

Write a private JSON file using both integers from `next`. For example, when the selected bass needs more low end and has no inserts to preserve, a proposal could be

```json
{"pass":2,"parent":1,"change":"Lift bass below 94 Hz to match the measured shortfall","tracks":{"bass":{"fx":[{"type":"eq","bands":[{"type":"lowshelf","freq":94,"gain":1.9}]}]}}}
```

Native fields belong under `job` or `tracks.<name>`. Objects merge recursively, arrays replace, and null deletes. Preserve wanted FX and notes. Use `noteEdits` by track and zero-based index for individual notes. See `docs/orchestration.md` in the checkout for layers, instrument changes, asset approval and mastering.

- `python orchestrate.py RUN --preview FILE` compiles a proposal without playback. Check the resulting job. Some invalid settings can only be detected at render time.
- `python orchestrate.py RUN --trial FILE` renders and grades once. The grader keeps or rejects it. Re-read `next` after every attempt, including rollbacks. Never edit run snapshots or scores. Correct invalid proposals before retrying. Stop on repeated execution failure.
- `python orchestrate.py RUN --auto` delegates one iteration to the built-in policy. For autonomous tuning, repeat within the authorized budget while `next` exists. If the user asked for only a trial, leave it open.
- To finish an authorized production run, `python orchestrate.py RUN --finish` permanently locks the best accepted take and evaluates reserved passages. Use `python replay.py RUN` to verify reproducibility and `python export.py RUN` for the portable studio. Report the selected pass, validation and missed targets separately from completion. Distinguish the editable performance from any later offline corrections.
