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

## Using this inventory in production

Pass `--inventory runs/inventory` to a new production run. The controller snapshots the verified inventory into the private run directory. Without this flag it uses factory presets, built-in drums and synthesized samples. You can [preview the track layout](orchestration.md#adaptive-tracks) independently of the inventory.

Each inferred track gets its own shortlist. The search uses the track's character to prioritize relevant candidates such as plucks for a short part or strings for a sustained part. The audition then measures how well each candidate fits that track's training audio. A second lead or a second hi-hat can change sounds independently.

The [audition code](../studio_auditions.py) constructs a bounded shortlist per part, checks each candidate against identical training excerpts and verifies playback of the required MIDI keys. It excludes failed playback entries, checks actual kit maps against the keys the score uses, and can assemble kits from matching families of one-shots. Where two drum articulations share a file the map records that alias. A missing note in a mapped kit remains missing.

The [replacement policy](../studio_policy.py) compares alternatives during production using the current winner's training feedback. [The workflow guide](workflow.md) explains acceptance and rollback. For a finished run, `sounds.json` records the winning assignment, native performance pass and applied mix passes. The machine inventory never records a winner.

A saved inventory contains private paths and may refer to executable plug-ins. Use trusted local catalogs. Keep your external sounds installed at the same locations for resume and replay. Rebuild the inventory after changes. Earlier standalone audition experiments can still be opened with `studio_auditions.load_studio` and checked with `studio_auditions.verify`.
