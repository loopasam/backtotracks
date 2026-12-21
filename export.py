"""Package a completed, locked run without redistributing the input recordings."""
import argparse
from contextlib import ExitStack
import hashlib
import json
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
                match = re.fullmatch(r'<region>\s+sample=([\w.-]+\.wav)(?:\s+(?!sample=)[\w]+=[\w.+-]+)*\s*', line.strip())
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


_ABSOLUTE = re.compile(r'[a-zA-Z]:[/\\]|\\\\|(?<![\w.-])[/\\](?!\s|$)|(?:~|\.\.)[/\\]')


def _redact(value):
    """Remove stray local paths in diagnostic strings or dictionary keys."""
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items() if not _ABSOLUTE.search(k)}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if isinstance(value, str) and _ABSOLUTE.search(value):
        return '[local path omitted]'
    return value


def _native_paths(folder, job, picks, bank, add):
    """Relink all native channels. Only open files from the pinned generator bank."""
    pins = {}
    for pick in picks.values():
        for raw, sha in pick['assets'].items():
            require(pins.setdefault(raw, sha) == sha, 'Conflicting native asset pins')
    generated = {}
    options = folder/'Sounds/options.json'
    if 'Sounds/options.json' in bank:
        require(options.resolve() == options and digest(options) == bank['Sounds/options.json'],
                'Changed sound options')
        generated = {raw: sha for rows in load(options).values() for row in rows
                     if row['kind'] == 'generated' for raw, sha in row['assets'].items()}
    links, included = {}, {}
    media = folder/'Sounds/generated/media'

    def include(arc):
        name = 'Sounds/generated/' + arc.removeprefix('Wavelength/')
        raw = str(folder/name)
        require(pins.get(raw) and generated.get(raw) == pins[raw], 'Unpinned generated media')
        if arc not in included:
            included[arc] = add(name, pins[raw], arc=arc)
        return included[arc]

    def link(raw):
        if isinstance(raw, dict):
            return dict(raw, file=link(raw.get('file')))
        require(isinstance(raw, str) and Path(raw).is_absolute() and '..' not in Path(raw).parts
                and not raw.startswith(('//', '\\\\')), 'Invalid native asset reference')
        path = Path(raw)
        if raw in generated:
            require(path.parent == media, 'Unsafe generated media path')
            name = 'media/' + path.name
            sampler = dict(sfz=name) if path.suffix == '.sfz' else dict(kit={'0':name})
            _project(dict(tracks=[dict(sampler=sampler)]), include)
            return name
        # Directory-backed instruments pin their member files, not the directory.
        require(raw in pins or any(Path(p).is_relative_to(path) for p in pins),
                'Unpinned external asset')
        if raw not in links:
            ext = path.suffix.lower()
            ext = ext if re.fullmatch(r'\.[a-z0-9]{1,12}', ext) else ''
            links[raw] = f'external/asset-{len(links)+1:03}{ext}'
        return links[raw]

    def channel(obj):
        for field in ('state', 'ir'):
            if field in obj:
                obj[field] = link(obj[field])
        if 'patch' in obj and Path(obj['patch']).is_absolute():
            obj['patch'] = link(obj['patch'])
        for field in ('fx', 'loopFx', 'bands'):
            for child in obj.get(field, []):
                channel(child)
        for clip in obj.get('clips', []):
            source = clip['file']
            if isinstance(source, dict) and 'render' in source:
                channel(source)
            else:
                clip['file'] = link(source)
        sampler = obj.get('sampler', {})
        for slot in ('sample', 'sfz', 'multisample', 'soundfont', 'dspreset', 'exs', 'patch', 'kit', 'map'):
            if slot not in sampler:
                continue
            item = sampler[slot]
            if slot in ('kit', 'map') and isinstance(item, dict):
                for key, value in item.items():
                    if slot == 'map' and isinstance(value, dict) and 'file' not in value:
                        continue  # Gain, pan or tuning only.
                    item[key] = link(value)
            else:
                sampler[slot] = link(item)

    for item in [*job['tracks'], *job.get('buses', []), job.get('master', {})]:
        channel(item)
    return links


def _portable(folder, job, choices, sound, add, bank, orchestration=None):
    """Rewrite the verified winning project in memory. Never open external assets."""
    media = folder / 'Sounds/generated/media'
    picks = choices['choices']
    native = 'finish' in sound
    ids = sound['ids']
    # The locked score identifies tracks with their own auditioned bank.
    # Native layers may share a role but never replace those assignments.
    if orchestration is None:
        base = {k:k for k in ids}
    else:
        base = {k:r['role'] for k,r in orchestration['tracks'].items()}
    roles = choices.get('roles', {}) if native or orchestration is not None else {k:k for k in picks}
    require(set(base) == set(ids) and set(roles) == set(picks)
            and (native or set(picks) == set(ids))
            and set(roles.values()) == set(base.values())
            and all(roles.get(k) == role and picks[k]['id'] == ids[k] for k,role in base.items()),
            'Wrong studio choices')
    tracks = job['tracks']
    require(len(tracks) == len(picks) and {t['name'] for t in tracks} == set(picks),
            'Wrong studio tracks')
    for track in tracks:
        name = track['name']
        require(roles[name] in ('lead', 'pad', 'bass', 'kick', 'snare', 'hats')
                and re.fullmatch('[a-z][a-z0-9-]{0,30}', name), 'Unexpected studio role')
        spec = {k: track[k] for k in ('plugin', 'preset', 'state', 'sampler') if k in track}
        require(spec == picks[name]['sound'], 'Instrument and job disagree')
    links = _native_paths(folder, job, picks, bank, add) if native else {}
    public = {k: choices[k] for k in ('version', 'method', 'sampleRate', 'frames', 'tempo',
              'beatsPerBar', 'origin', 'gains', 'settings') if k in choices}
    public['choices'] = {}
    if native or orchestration is not None:
        public['roles'] = roles
    included = {}
    for track in tracks:
        role = track['name']
        pick = picks[role]
        spec = {k: track[k] for k in ('plugin', 'preset', 'state', 'sampler') if k in track}
        public['choices'][role] = dict({k: pick[k] for k in (
            'id', 'kind', 'name', 'gainDb', 'loss', 'parameters', 'aliases', 'kitId') if k in pick},
            sound=spec, fx=track.get('fx', []))
        if native:
            continue
        local = pick['kind'] == 'generated'
        if local:
            sampler = spec.get('sampler', {})
            require(spec.get('plugin') == 'builtin:sampler' and 'state' not in spec
                    and (('sfz' in sampler) != ('kit' in sampler))
                    and isinstance(sampler.get('kit', {}), dict)
                    and all(isinstance(v, str) for v in sampler.get('kit', {}).values())
                    and not {'sample', 'multisample'}.intersection(sampler), 'Unexpected generated instrument')

        def relink(raw, slot):
            require(isinstance(raw, str) and raw, 'Missing studio path')
            if local:
                path = Path(raw)
                require(path.parent == media and path.is_absolute() and '..' not in path.parts,
                        'Unsafe generated media path')
                return 'media/' + path.name
            # Preserve repeated MIDI-key aliases without exposing a private basename.
            if raw not in links:
                ext = Path(raw).suffix.lower()
                ext = ext if re.fullmatch(r'\.[a-z0-9]{1,12}', ext) else ''
                links[raw] = f'external/{role}-{slot}{ext}'
            return links[raw]

        if 'state' in spec:
            track['state'] = spec['state'] = relink(spec['state'], 'state')
        sampler = spec.get('sampler', {})
        for slot in ('sample', 'sfz', 'multisample', 'kit'):
            if slot not in sampler:
                continue
            if slot == 'kit' and isinstance(sampler[slot], dict):
                kit = sampler[slot]
                for key in sorted(kit):
                    require(re.fullmatch(r'[0-9]{1,3}', key), 'Invalid kit key')
                    entry = kit[key]
                    if isinstance(entry, dict):
                        entry['file'] = relink(entry['file'], 'key-' + key)
                    else:
                        kit[key] = relink(entry, 'key-' + key)
            else:
                sampler[slot] = relink(sampler[slot], slot)
        if local:
            def include(arc):
                name = 'Sounds/generated/' + arc.removeprefix('Wavelength/')
                expected = pick['assets'].get(str(folder / name))
                require(expected, 'Unpinned generated media')
                if arc not in included:
                    included[arc] = (add(name, expected, arc=arc), expected)
                require(included[arc][1] == expected, 'Conflicting generated media pins')
                return included[arc][0]
            _project({'tracks': [track]}, include)
    require(_redact(job) == job, 'Unrecognized local path in studio job')
    return public, sorted(links.values())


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
        require(expected is None or hashes[key] == expected, 'Changed file ' + name)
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
    journal = {r['id']: r for r in state['passes']}
    require(len(journal) == len(state['passes']) and chosen in journal and 1 in journal, 'Invalid journal')
    studio = 'soundBank' in native
    expected = native['assets']
    rewritten, links = {}, []
    if studio:
        sound = load(add('sounds.json'))
        require(sound and sound == lock.get('sound') == journal[chosen].get('sound'),
                'Selected sound lock mismatch')
        expected = sound['projectHashes']
        require(journal[1]['sound']['projectHashes'] == native['assets'], 'Baseline project mismatch')
    else:
        require('sound' not in lock and 'sound' not in journal[chosen], 'Missing sound bank lock')
    require(all(isinstance(expected.get(name), str) and expected[name]
                for name in ('job.json', 'Song.mid', 'choices.json')), 'Missing project hash')
    project = {name: add('Wavelength/' + name, expected[name])
               for name in ('job.json', 'Song.mid', 'choices.json')}
    with project['Song.mid'].open('rb') as midi:
        require(midi.read(4) == b'MThd', 'Invalid MIDI header')
    job = load(project['job.json'])
    if studio:
        orchestration = load(paths['plan.json']).get('orchestration')
        public, links = _portable(folder, job, load(project['choices.json']), sound, add,
                                  native['soundBank'], orchestration)
        rewritten.update({'Wavelength/job.json': job, 'Wavelength/choices.json': public})
    else:
        _project(job, add)

    # Only follow the selected ancestry. Discarded alternatives stay in the journal.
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
        if parent is not None or studio:
            cfg = load(add(prefix + 'config.json', row['sound']['configHash'] if studio else None))
            require(cfg['parent'] == parent and (parent is None or parent < i), 'Controller parent mismatch')
        lineage.append(i)
        i = parent
    require(lineage[-1] == 1, 'Missing initial take')
    if studio:
        origin = sound['project']
        require(origin in lineage and journal[origin]['sound']['projectHashes'] == expected
                and journal[origin]['sound']['ids'] == sound['ids'], 'Wrong selected project origin')
    add(selected + 'score.json')
    for f in sorted((folder / selected).glob('section-*.json')):
        if re.fullmatch(r'section-[0-9]+\.json', f.name):
            add(selected + f.name)
    reports = ('targets.json', 'inputs.json', 'validation.json', 'benchmark.json',
               'Results.md', 'Scorecard.csv', 'summary.json', 'report.json')
    for name in reports:
        if studio and not name.endswith('.json'):
            continue
        if (folder / name).is_file() or (studio and name in native['soundBank']):
            add(name, native['soundBank'].get(name) if studio else None)
    # No raw inputs, intermediate audio, native bounces, or arbitrary run files.
    for f in ([] if studio else sorted((folder / 'Comparison').rglob('*'))):
        if f.is_file() and f.suffix.lower() in {'.json', '.csv', '.md', '.txt'}:
            f.read_text('utf-8-sig')
            add(f.relative_to(folder).as_posix())
    if 'inputs.json' in paths:
        denied = {r.get(k) for r in load(paths['inputs.json'])['files'] for k in ('sha256', 'inputHash')}
        require(denied.isdisjoint(hashes.values()), 'An input recording was included')

    extra = {}
    relink = ''
    if studio:
        # Only these in-memory copies are changed. The original lock contains
        # pre-redaction project hashes. SHA256SUMS verifies the portable files.
        for name in list(paths):
            if name.endswith('.json'):
                doc = rewritten[name] if name in rewritten else load(paths[name])
                safe = _redact(doc)
                if name in rewritten or safe != doc:
                    del paths[name]
                    extra[name] = (json.dumps(safe, indent=2, allow_nan=False) + '\n').encode()
        relink = ('\nThe original project hashes identify the locked local files. SHA256SUMS.txt\n'
                  'verifies the portable copies. Local asset paths have been removed.\n')
        if links:
            relink += ('\nBefore rendering, install the required plug-ins and relink these missing\n'
                       'assets in Wavelength/job.json to your own licensed files or folders.\n'
                       'Use Wavelength/choices.json for instrument names and MIDI key assignments.\n'
                       'The external files and plug-in states are excluded.\n\n'
                       + ''.join('  ' + path + '\n' for path in links))
    tempo = f"{job['tempo']} BPM" if type(job.get('tempo')) in (int,float) else 'Tempo map in job.json'
    if studio and sound.get('finish') == 'native' and sound.get('mixes') == []:
        processing = ('The Wavelength job includes the final mix and mastering settings.\n'
                      'Back to Tracks applied no additional offline mix corrections.')
    else:
        processing = ('The Wavelength job precedes offline mix processing. Use the printed\n'
                      'stems to reproduce the final balance.')
    notes = f"""Reproduction studio
{_redact(state.get('title') or ('Selected performance' if studio else folder.name))}

Selected pass {chosen} · {frames/SR:.3f} seconds · {tempo}
Controller lineage {' → '.join(str(k) for k in reversed(lineage))}

master.wav is the finished 48 kHz stereo, 24-bit print. Place all six Stems
files at time zero, at unity and without normalization, warping or additional
master processing. Include residual.wav for the return and rounding remainder.
Their sum was verified sample for sample against the master.
{relink}
Wavelength/Song.mid contains the notes. To render the instrument performance
with Wavelength, extract the whole archive, keep the media folder beside
job.json and run this command inside Wavelength.

wavelength render job.json --out render --no-png --stems float --deliver wav:24

{processing}
Controller settings and training results are under passes. The input recordings
are excluded. The reports retain measurements and file identifiers.
"""
    extra['Read me.txt'] = notes.encode('utf8')
    hashes.update({name: hashlib.sha256(data).hexdigest() for name, data in extra.items()})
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
