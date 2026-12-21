# Operating the production studio

BackToTracks has two ways to choose a trial. The built-in policy runs locally and ranks a bounded set of musical changes. In a stepped session an agent can propose any supported native musical edit, including settings outside that shortlist. Both use the same Wavelength renderer, training grader and selection lock. No service or agent API key is required.

## Start and inspect

Use a new private folder and a trusted installation. Set `WAVELENGTH_EXE` or put Wavelength on PATH. The optional [Codex skill](../skills/backtotracks/SKILL.md) can be copied as a folder to `~/.codex/skills/backtotracks`. Open the checkout when invoking `$backtotracks`.

```sh
python reproduce.py --step --source song.wav --references pro-a.wav pro-b.wav --inventory runs/setup --out runs/session --max-passes 7
python orchestrate.py runs/session
python orchestrate.py runs/session --evidence bassWeight
python orchestrate.py runs/session --job
```

The first command grades a baseline, then exits. Omit `--inventory` for factory sounds and locally generated samples. Run `python serve.py runs/session` separately to keep the dashboard open between invocations.

The JSON overview lists training losses, failed gates, reference targets, the accepted project, instrument options, offline mix passes, budget, and the exact `next` pass and parent. Its `assigned` IDs identify the underlying bank choices. Read `tracks` for live instrument overrides. Lower training loss is better. A positive timbre `medianDeltaDb` means a candidate partial is louder relative to its own fundamental than the source partial is to its fundamental. Use the per-measure evidence to choose a direction. Keep full-song grades and reserved passages out of trial decisions.

## Discover the installed controls

```sh
python wavelength_tools.py --run runs/session
python wavelength_tools.py --detail
python wavelength_tools.py --docs job-format --section builtin:synth
python wavelength_tools.py --docs effects --section Automation
python wavelength_tools.py --run runs/session --plugin vst3:Vial --search "Filter 1 Cutoff"
python orchestrate.py runs/session --find snare
```

The discovery tool reads the installed manual and registry. A named plug-in query loads that plug-in, so use trusted installations. Use the exact identifier, unit and range returned by the engine. An instrument may expose hundreds of parameters without supporting a preset browser. The registry cannot guarantee activation, reliable offline rendering or repeatable output.

## Propose and grade one change

Create a private JSON file outside the pass directories. Copy both numbers from `next`. For example, if the accepted job has a pad and no existing buses, try sending it to a short shared room.

```json
{
  "pass": 2,
  "parent": 1,
  "change": "Test a short room behind the pad",
  "job": {
    "buses": [{"name":"Room","fx":[{"type":"reverb","decay":1.3,"mix":1}]}]
  },
  "tracks": {"pad": {"sends": {"Room": -18}}}
}
```

```sh
python orchestrate.py runs/session --preview room.json
python orchestrate.py runs/session --trial room.json
```

Preview compiles the complete job without rendering. A trial renders once and returns the updated overview. Check `history`, `selected`, and `next` before every proposal. Rollback advances the pass number while retaining the parent. Stale identifiers and invalid proposals fail without a grade. Preview checks structure and assets. Wavelength checks further controls during playback. Inspect warnings because some plug-ins ignore or clamp settings.

Objects merge recursively, arrays replace in full, and `null` deletes a key. Preserve desired inserts, buses and notes when replacing arrays. A proposal may combine the following fields.

| Field | Effect |
| --- | --- |
| `choices` | Select qualified sound IDs by base role. A change loads the matched fader and resets instrument-specific settings. Processing, performance and other roles are preserved. |
| `layers` | Clone a base track before applying track edits. `{"air":"pad"}` adds a layer routed to the pad stem. `{"air":null}` removes it. Use unique lowercase names up to 31 characters with digits or hyphens. |
| `tracks` | Native fields by track name. Includes plug-in, preset, registered state, synth patch, sampler mapping, clips, drum, parameters, mixer, inserts, sends, automation, articulations, MIDI effects, groove and notes. Changing the plug-in clears incompatible instrument settings. |
| `noteEdits` | Edit zero-based indices after track edits. `{"lead":{"3":{"vel":0.73,"vibrato":0.08}}}` modifies one note. Use the full notes array to add, remove or reorder notes. |
| `job` | Tempo map, meter changes, groove, harmony, markers, buses, master chain and normalization. Setting master loudness removes peak normalization. The grading grid remains fixed to the source. |
| `finish` | Omit to keep the accepted processing. An explicit `"native"` prints the Wavelength mix directly at PCM24. An explicit `"linked"` uses the reference target and linked limiter. Either explicit setting clears inherited offline corrections for this trial. Later accepted offline steps can still apply. |

For example, this alternative second trial creates a new sound over the original MIDI and moves its cutoff. Set the layer level and replace inherited effects deliberately.

```json
{
  "pass": 2,
  "parent": 1,
  "change": "Try a quiet triangle layer with a slow filter opening",
  "layers": {"air": "pad"},
  "tracks": {
    "air": {
      "plugin": "builtin:synth", "preset": "Init", "gain": -29, "fx": [],
      "synth": {"osc":[{"wave":"triangle"}],"amp":{"attack":0.05,"release":0.24}},
      "automation": {"params":{"cutoff":[[0,900],[8,3200]]}}
    }
  }
}
```

## Boundaries and recovery

- The pass budget includes the baseline. Automatic trials use `--auto` once per call. A null `next` means stop. Training success, four consecutive rejections or the budget end the search. No trial can edit the grader, thresholds, reference files or validation split.
- Keep the sample rate, duration, channel alignment, stem capture and output destinations fixed. Automatic fallbacks are disabled. Native renders allow up to 64 tracks routed into five graded roles plus a return. Shared processing is carried by the return. Muting affects the mix, while the original role remains available.
- Use exact paths returned by `--find` for library sounds and registered states. Source and reference file hashes are excluded. New external files require a new inventory. Plug-ins and complex libraries remain trusted local code and data. The engine cannot audit everything loaded internally by a plug-in.
- `python orchestrate.py runs/session --finish` locks the winning project and evaluates reserved passages. Completion and passing are separate. Check `status.json` and `validation.json`. `python replay.py runs/session` verifies the winning lineage. `python export.py runs/session` verifies the printed stems and packages editable files. Third-party assets require relinking.
- If a process stops before the baseline or during finalization, use `python reproduce.py --resume --out runs/session --step --max-passes 7` before selection, or omit `--step` to finish a locked run. During a stepped session, check the overview after interruption before retrying. Plain `--resume` continues the automatic policy through finalization. Never run two writers on the same folder.
