"""Package a completed, locked run without redistributing the input recordings."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import re
import tempfile
import wave
import zipfile

import numpy as np

if __package__:
    from .common import ALL, SR, digest, load, require
else:
    from common import ALL, SR, digest, load, require


def _audio(frames):
    """Expand signed little-endian PCM24 integers, leaving room to sum six channels."""
    b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    return (b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8


def _check_mix(master, stems):
    with ExitStack() as stack:
        tracks = [stack.enter_context(wave.open(str(f), 'rb')) for f in [master, *stems]]
        length = tracks[0].getnframes()
        require(length > 0 and all(
            (f.getnframes(), f.getframerate(), f.getnchannels(), f.getsampwidth())
            == (length, SR, 2, 3) for f in tracks), 'Expected aligned 48 kHz stereo PCM24')
        for i in range(0, length, SR):
            n = min(SR, length - i)
            blocks = [v.readframes(n) for v in tracks]
            require(all(len(b) == 6*n for b in blocks), 'Truncated WAV')
            require(np.array_equal(_audio(blocks[0]), sum(map(_audio, blocks[1:]))),
                    'The six printed stems do not sum to the master')
        return length


def _project(job, add):
    """Follow only this generator's local SFZ banks and drum-kit sample paths."""
    libraries = set()
    for track in job['tracks']:
        sampler = track['sampler']
        if 'sfz' in sampler:
            name = sampler['sfz']
            require(re.fullmatch(r'media/[\w.-]+\.sfz', name), 'Invalid SFZ path')
            bank = add('Wavelength/' + name)
            for line in bank.read_text('utf-8-sig').splitlines():
                if not line.strip():
                    continue
                match = re.fullmatch(r'<region>\s+sample=([\w.-]+\.wav)(?:\s+[\w]+=[\w.+-]+)*\s*', line.strip())
                require(match, 'Invalid generated SFZ region')
                libraries.add('media/' + match[1])
        else:
            libraries.update(sampler['kit'].values())
    require(libraries, 'No sampler assets found')
    for name in sorted(libraries):
        require(re.fullmatch(r'media/[\w.-]+\.wav', name), 'Invalid sample path')
        sample = add('Wavelength/' + name)
        with wave.open(str(sample), 'rb') as w:
            require(w.getnframes() and w.getframerate() == SR, 'Invalid sampler asset')


def package(folder):
    folder = Path(folder).resolve(strict=True)
    paths, hashes = {}, {}
    def add(name, expected=None, arc=None):
        f = folder / name
        require(f.is_file() and f.resolve() == f and f.resolve().is_relative_to(folder),
                'Missing file or unsafe link ' + name)
        key = arc or name
        require(key not in paths, 'Duplicate archive path ' + key)
        paths[key] = f
        hashes[key] = digest(f)
        require(not expected or hashes[key] == expected, 'Changed file ' + name)
        return f

    state = load(add('status.json'))
    require(state.get('finished') and not state.get('error'), 'Run has not finished')
    lock = load(add('selection.json'))
    chosen = state['selected']
    require(type(chosen) is int and chosen > 0 and lock['selected'] == chosen,
            'Selection and final run disagree')
    master = add('master.wav', lock['sha256'])
    selected = 'passes/' + str(chosen) + '/'
    require(digest(folder / selected / 'render.wav') == hashes['master.wav'], 'Master mismatch')
    manifest = load(add(selected + 'Stems/manifest.json', arc='Stems/manifest.json'))
    require(manifest['renderSha256'] == hashes['master.wav'], 'Manifest mismatch')
    stems = []
    for k in ALL:
        name = 'Stems/' + k + '.wav'
        sha = manifest['residualSha256'] if k == 'residual' else manifest['parts'][k]['sha256']
        stems.append(add(selected + name, sha, arc=name))
    frames = _check_mix(master, stems)

    native = load(add('native.json'))
    add('plan.json', native['analysis'])
    project = {name: add('Wavelength/' + name, native['assets'][name])
               for name in ('job.json', 'Song.mid', 'choices.json')}
    with project['Song.mid'].open('rb') as midi:
        require(midi.read(4) == b'MThd', 'Invalid MIDI header')
    job = load(project['job.json'])
    _project(job, add)

    # Only follow the selected ancestry. Discarded alternatives stay in the journal.
    journal = {r['id']: r for r in state['passes']}
    require(journal[chosen]['renderSha256'] == hashes['master.wav'], 'Selection hash mismatch')
    require(journal[1]['renderSha256'] == native['wav'], 'Baseline hash mismatch')
    lineage = []
    i = chosen
    while i is not None:
        require(type(i) is int and i > 0 and i in journal and i not in lineage, 'Invalid lineage')
        row = journal[i]
        prefix = f'passes/{i}/'
        require(row['accepted'] and row == load(add(prefix + 'record.json')), 'Pass journal mismatch')
        require(row['training'] == load(add(prefix + 'training.json')), 'Training report mismatch')
        parent = row['parent']
        if parent is not None:
            cfg = load(add(prefix + 'config.json'))
            require(cfg['parent'] == parent and parent < i, 'Controller parent mismatch')
        lineage.append(i)
        i = parent
    require(lineage[-1] == 1, 'Missing initial take')
    add(selected + 'score.json')
    for f in sorted((folder / selected).glob('section-*.json')):
        if re.fullmatch(r'section-[0-9]+\.json', f.name):
            add(selected + f.name)
    for name in ('targets.json', 'inputs.json', 'validation.json', 'benchmark.json',
                 'Results.md', 'Scorecard.csv', 'summary.json', 'report.json'):
        if (folder / name).is_file():
            add(name)
    # No raw inputs, intermediate audio, native bounces, or arbitrary run files.
    for f in sorted((folder / 'Comparison').rglob('*')):
        if f.is_file() and f.suffix.lower() in {'.json', '.csv', '.md', '.txt'}:
            f.read_text('utf-8-sig')
            add(f.relative_to(folder).as_posix())
    if 'inputs.json' in paths:
        denied = {r.get(k) for r in load(paths['inputs.json'])['files'] for k in ('sha256', 'inputHash')}
        require(denied.isdisjoint(hashes.values()), 'An input recording was included')

    notes = f"""Reproduction studio
{state.get('title') or folder.name}

Selected pass {chosen} · {frames/SR:.3f} seconds · {job['tempo']} BPM
Controller lineage {' → '.join(str(k) for k in reversed(lineage))}

master.wav is the finished 48 kHz stereo, 24-bit print. Place all six Stems
files at time zero, at unity and without normalization, warping or additional
master processing. Include residual.wav for the return and rounding remainder.
Their sum was verified sample for sample against the master.

Wavelength/Song.mid contains the notes. To render the instrument performance
with Wavelength, extract the whole archive, keep the media folder beside
job.json and run this command inside Wavelength.

wavelength render job.json --out render --no-png --stems float --deliver wav:24

The native job precedes the offline mix and mastering stages. Use the printed
stems to reproduce the final balance. Controller settings and training results
are under passes. The input recordings, which the offline tuning process
requires, are excluded. The reports retain measurements and file identifiers.
"""
    extra = {'Read me.txt': notes.encode('utf8')}
    hashes['Read me.txt'] = hashlib.sha256(extra['Read me.txt']).hexdigest()
    extra['SHA256SUMS.txt'] = ''.join(f'{v}  {k}\n' for k, v in sorted(hashes.items())).encode('utf8')
    target = folder / 'Studio.zip'
    with tempfile.NamedTemporaryFile(dir=folder, suffix='.partial', delete=False) as temp:
        partial = Path(temp.name)
    try:
        with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for name, f in paths.items():
                z.write(f, name)
            for name, content in extra.items():
                z.writestr(name, content)
        with zipfile.ZipFile(partial) as z:
            require(sorted(z.namelist()) == sorted([*paths, *extra]), 'Archive entry mismatch')
            for name, sha in hashes.items():
                with z.open(name) as f:
                    require(hashlib.file_digest(f, 'sha256').hexdigest() == sha,
                            'Archive readback mismatch ' + name)
            require(z.read('SHA256SUMS.txt') == extra['SHA256SUMS.txt'], 'Hash list mismatch')
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runfolder', type=Path)
    print(package(parser.parse_args().runfolder))
