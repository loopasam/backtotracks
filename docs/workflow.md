# How Back to Tracks chooses a take

[Back to the quick start](../README.md#quick-start)

## What comes from each recording

| Input | Used for | Saved evidence |
| --- | --- | --- |
| Source song | Beat grid, sections, notes, phrasing, local energy and tone | `plan.json` |
| Two or three mix references | Spectral ranges, low-frequency distribution, sustain and target loudness | `targets.json` |
| Generated instruments | New MIDI performance, sample banks and five dry parts | `Wavelength/choices.json`, `Wavelength/job.json` |
| Rendered mix and six stems | Corrections, integrity checks, scoring and selection | `passes/<n>/` |

[Input staging](../session.py) verifies file hashes and writes working copies as 48 kHz stereo PCM. [Transcription](../analysis.py) estimates one clock for the entire recording and assigns notes to lead, pad, bass, drums and hats. A pickup or a ringing tail can make the first and last passages longer or shorter than four bars.

[Instrument selection](../instruments.py) compares generated voices against training material. Wavelength plays the selected instruments and exports MIDI. Subsequent passes change these locally rendered parts. The reference recordings provide measurements. Their audio is never mixed into the output.

## What the loop can change

1. **Baseline.** Render the Wavelength performance, apply linked gain and peak control, and print the stems.
2. **Balance.** Adjust the relative levels of instruments, add a stereo room return and follow the measured pulse.
3. **Detail.** Reconcile bass timing and octave emphasis, chord voicing and percussion attacks.
4. **Refinement.** Rank the remaining problems across low end, voicing, percussion, dynamics and tone. Apply bounded corrections to the current winner. If a proposal loses, try another group.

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
- **Can I reproduce the master?** Keep the full run folder, environment and original Wavelength binary. [Replay](../replay.py) verifies the recorded decisions, rebuilds the selected chain in a temporary directory, and checks MIDI, stem and master hashes. It uses the saved training measurements without regrading.
- **Why does the bass score look wrong?** Compare the bass stem with the mix, then mute drums and listen again. A pitched kick can trigger extra detected bass notes. Check onset timing and pitch alongside the level before increasing bass gain.

The loudness and true-peak meters are approximate. The scores are useful for comparing iterations under the same setup. They do not certify fidelity, mastering quality or listener preference.
