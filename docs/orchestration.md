# Operating the production studio

BackToTracks has two ways to choose a trial. The built-in policy runs locally and ranks a bounded set of musical changes. In a stepped session an agent can propose any supported native musical edit, including settings outside that shortlist. Both use the same Wavelength renderer, training grader and selection lock. No service or agent API key is required.

## Adaptive tracks

Preview a source with `python arrangement.py --source song.wav`. This reads the recording and prints JSON. It requires no inventory or reference files, creates no run and makes no instrument choices. Production performs the same analysis when you start a new studio run.

The planner begins with the transcribed notes. It separates kick and snare, drops empty parts and looks for recurring differences within each remaining part.

| Evidence in the recording | Possible split |
| --- | --- |
| Short attacks alternating with held notes | Chord stabs and sustained backing |
| Different upper harmonic levels at the same relative pitch | Dark and bright leads, or sub and fuller bass |
| Notes consistently stronger on opposite sides of the stereo field | Independent left and right parts with initial pan settings |
| Different attack spectra or hat decays | Alternate drum sounds or open and closed hats |

Each group needs at least four measured attacks in the non-reserved material, spread over at least 350 ms. The planner checks whether the measurements form two distinct groups. Changes of key or velocity alone do not justify a split. Similar chord tones normally count as one attack. A reserved passage can follow a learned rule but cannot set a threshold. This analysis estimates playable parts. It cannot identify the original plug-ins, reliably disentangle unison layers or recover notes the transcription missed.

The [planner](../arrangement.py) allows up to three lead tracks, three chord tracks and two each for bass, kick, snare and hats. The 14-track ceiling bounds automatic audition cost. Most songs need fewer. Each normalized note goes to exactly one inferred track. The main track keeps its familiar ID, such as `lead`. A second track might be `lead-bright`. Each gets its own candidate list, key checks, sound, level and effects. Two tracks can choose the same patch if it fits both performances.

The layout stays fixed during automatic comparisons. The orchestrator can add or remove explicit layers in stepped mode. The overview reports the active `trackCount`, a `roles` map including layers, and inferred `orchestration` evidence. Use exact track names from `tracks` when editing. The dashboard compares the instruments in each pass with its parent. The score stays comparable because the grader always receives lead, pad, bass, drums, hats and the shared return. Pre-existing runs retain their saved layout. The `--generated-only` path keeps its original fixed arrangement.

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
| `choices` | Select qualified sound IDs by inferred track name from the matching `choices` list. A change loads the matched fader and resets instrument-specific settings. Processing, performance and sibling tracks are preserved. |
| `layers` | Clone an inferred track before applying edits. `{"air":"pad"}` adds a layer routed to the pad stem. If `lead-bright` exists, `{"echo":"lead-bright"}` inherits its notes and routes to lead. `{"air":null}` removes the added layer. Use unique lowercase names up to 31 characters with digits or hyphens. |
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
