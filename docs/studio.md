# Studio inventory

The studio is reusable across songs. It records which resources the machine has and which ones produced sound when tested. It has no source, reference recordings, arrangement, assigned instruments, kit choices, mix settings or scores.

## Scan

```sh
python studio.py --library "my samples" --library "other sounds" --out runs/inventory
python studio.py --verify --out runs/inventory
```

`python reproduce.py --setup-only` accepts the same inventory arguments as `python studio.py`. Pass `--check-playback` to a new scan to test supported entries with synthetic MIDI. No recordings are needed. The engine scans plug-ins and can execute their code, so use trusted local plug-ins and sound sources.

| Data | How to interpret it |
| --- | --- |
| Plug-ins | Wavelength registry entries, including built-ins, version and blocking information when available |
| Effects | Built-in processors documented by the installed Wavelength binary. These are listed without testing DSP or choosing settings. |
| Presets | The built-in synth's full preset list. Optional `--state "vst3:Instrument=patch.vstpreset"` registers a trusted local patch. Repeat for multiple patches. |
| Sample libraries | Wavelength banks, kit folders, kit key maps and loop collections, plus all recognized files under the declared roots and `WAVELENGTH_SAMPLES_PATH` |
| Drum tags | Filename and folder hints for individual files. A tag does not establish what the recording sounds like. |
| Playback | When requested, each supported bank, kit, synth preset, built-in drum instrument and registered state gets a four-note signal. Only a non-silent result counts as sounded. Inspect warnings for missing keys and unsupported features. |

Playback checks do not test every individual sample or articulation. An untested file may be useful. A player-specific map may require an additional player or license. A silent response can also result from a limited keyboard range. The scan makes no installation or licensing changes.

## Output

- `Inventory.md` summarizes resources, checks and warnings.
- `catalog.json` contains the uncapped inventory, file paths, detailed MIDI mappings and individual test results. Keep it private.
- `status.json` records completion and the catalog checksum. A scan error returns code 2. Individual sound failures are recorded independently and do not prevent the other entries from being inventoried.

Verification checks the saved catalog checksum, Wavelength binary and existence of recorded local paths. It does not re-test playback, hash sample contents or find new files. Rescan into a new folder when the library changes. The production command refuses to resume an inventory directory.

## Production boundary

Instrument and kit choices depend on each song and the other parts in the mix. They belong in production trials. A trial can propose alternatives, compare them on the same passages, then keep or roll back the change using the grader. The inventory stays unchanged throughout.

`studio_catalog.shortlist(catalog)` constructs an initial candidate list on demand. `studio_auditions.propose_sounds` contains the excerpt comparisons and effect trials. These helpers are separate from setup. The current full production controller still uses its original sound-design path and does not yet run these proposals iteratively. Older saved experiments can still be opened with `studio_auditions.load_studio` or checked using `studio_auditions.verify`.
