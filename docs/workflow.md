# How Back to Tracks chooses a take

[Back to the quick start](../README.md#quick-start)

## What comes from each recording

| Input | Used for | Saved evidence |
| --- | --- | --- |
| Source song | Beat grid, sections, notes, phrasing, local energy and tone | `plan.json` |
| Two or three mix references | Spectral ranges, low-frequency distribution, sustain and target loudness | `targets.json` |
| Studio inventory and generated instruments | New MIDI performance on a song-dependent number of tracks routed to five musical buses | `Wavelength/choices.json`, `Wavelength/job.json` |
| Rendered mix and six stems | Corrections, integrity checks, scoring and selection | `passes/<n>/` |

[Input staging](../session.py) verifies file hashes and writes working copies as 48 kHz stereo PCM. [Transcription](../analysis.py) estimates one clock for the entire recording and assigns notes to lead, pad, bass, drums and hats. A pickup or a ringing tail can make the first and last passages longer or shorter than four bars.

[Adaptive orchestration](orchestration.md#adaptive-tracks) assigns every normalized note to one track. `plan.json` records note indices within each part, track names, character and the measurements behind each split. For overlapping pitched tracks, the audition guide divides energy by note timing and harmonic frequencies. Percussion guides use proximity to each hit. These guides are estimates.

[Instrument selection](../studio_auditions.py) compares sounds using those training guides. The main kick and bass are checked together with other instruments playing in context. Wavelength plays the selected instruments and exports MIDI. The reference recordings supply measurements and are excluded from the performance.

## What the loop can change

1. **Initial selection.** Compare up to 12 library or factory choices and a generated alternative per active part. Score attack, envelope, tone, and role-specific pitch, harmonics or decay. Check isolated keys at two velocities. Compare up to nine kick and bass pairs in context, then test fixed effects against dry controls. Save the qualified choices in `Sounds/options.json`. Render and grade the initial performance.
2. **Replacement passes.** On even passes, prioritize a weak part using the accepted parent's training scores and failed gates. Give pitched instruments and coordinated percussion changes an early opportunity when both exist. Proposals can change a single hit, a pitched sound, or several kit components together. Skip previously tried assignments. Keep role processing, adjust the replacement's fader using matched audition levels, and rerender the same notes. Reapply all accepted mix steps in order, including intermediate mastering and 24-bit rounding.
3. **Native trials.** The [native policy](../native_policy.py) starts on passes 5 and 7 and repeats that pair every six passes if the budget allows. It ranks edits using training errors and gates. The [orchestrator](orchestration.md) can instead propose a native change on any pass after the baseline. Later renders inherit the winning settings.
4. **Mix passes.** On other odd passes or when no fresh sound choice remains, adjust balance, bass timing, chord voicing, transients, space or tone. A failed automatic native trial falls back to the regular policy. After three unavailable replacements in one pass, switch to a mix adjustment. A failed explicit edit returns control to the orchestrator without spending a scored pass.
5. **Keep or roll back.** All trials use the same training rule. A rejected proposal changes neither the active instruments nor the mix. The dashboard shows each pass's parent and decision. When selection locks, the winning editable job and MIDI are copied to `Wavelength/`. The native instrument job precedes any offline corrections.

The initial performance uses transcription across the whole song to establish which keys must be playable. Sound matching and scoring for decisions exclude reserved audio. A part with no training evidence keeps a generated fallback. Trials search the qualified shortlist and do not rescan or exhaust every file on the machine.

See the [policy](../tuning.py), [mix controls](../controllers.py), [bass controls](../lowend.py) and [voicing controls](../voicing.py). The default budget is seven passes including the baseline. The loop stops early when all training passages pass or four consecutive proposals are rejected.

## Training and validation

The system divides the song into contiguous passages. When at least two are available, it reserves the third passage, or the second if there are only two, then every fourth passage after that. It selects up to six of the remaining passages for training, spread across the track.

The full mix is graded at every step. Only the training passage scores drive acceptance. The original source still informs transcription and local expression throughout the song. This tests how well the selected controls work elsewhere in the **same recording**. To evaluate generalization, start another run with a different recording.

### Why a higher score can lose

A proposal can raise the whole-song average while damaging a weak passage. For each training passage, the [selection code](../assessment.py) computes the relative deficit for each category as the positive part of `(target − score) / target`. It combines these deficits with failed gates and a small reward for higher scores.

```text
passage loss = 100 × (mean deficit + 0.37 × largest deficit)
             + 0.9 × failed gates − 0.012 × mean score

training loss = 0.74 × mean passage loss + 0.26 × worst passage loss
```

Lower is better. A proposal that meets every training requirement wins over one that falls short. Otherwise, every training passage must be gradable and training loss must decrease by more than 0.025. The parent, settings and decision are stored with each proposal.

The [grader](../grader.py) can deactivate individual measures when the source lacks usable evidence. The [performance and delivery gates](../metrics/rules4.py) cover level-matched improvement, peak integrity, mono compatibility, lead accuracy, kick impact, local dropouts and the weakest sound measure. The [production gates](../metrics/production41.py) cover tonal balance, bass distribution and harmonic richness. Check the applicable gates and evidence in `passes/<n>/score.json`.

## Reading a finished run

- **Which take won?** `selection.json` locks the pass and master hash before the reserved passages are scored. `validation.json` then covers every passage.
- **Why did a take lose?** Inspect its `record.json` and `training.json`. Each correction also has a `config.json` with the chosen settings and feedback from the parent.
- **Can I change the result?** Edit a copy of the exported project. For another optimization run, use a new output directory. Resume is for an interrupted run with the original inputs.
- **Can I reproduce the master?** Keep the full run folder, environment, external sound libraries and original Wavelength binary. Replay uses frozen candidate measurements and assignments. [Replay](../replay.py) verifies the recorded decisions, rebuilds the selected chain in a temporary directory, and checks MIDI, stem and master hashes. It uses the saved training measurements without regrading.
- **Why does the bass score look wrong?** Compare the bass stem with the mix, then mute drums and listen again. A pitched kick can trigger extra detected bass notes. Check onset timing and pitch alongside the level before increasing bass gain.

The loudness and true-peak meters are approximate. The scores are useful for comparing iterations under the same setup. They do not certify fidelity, mastering quality or listener preference.
