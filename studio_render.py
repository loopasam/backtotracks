"""Render the selected studio once, with no instrument search or source audio input."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from common import ROLES, SR, db, gain, require, rms
from instruments import _clean, _json, _wav
from studio_plan import PITCHED, ROLES as PARTS, parts
from studio_probe import _dependencies, _environment
from studio_selection import track


def _check_sound(sound, events):
    require(isinstance(sound, dict) and not set(sound)-{'plugin','preset','state','sampler'},
            'Expected an instrument specification')
    sampler = sound.get('sampler', {})
    require(isinstance(sampler, dict), 'Invalid sampler')
    assets = [sound.get('state'), *(sampler.get(k) for k in ('sample','sfz','multisample'))]
    kit = sampler.get('kit')
    if isinstance(kit, dict):
        missing = {str(n['key']) for n in events} - set(kit)
        require(not missing, f'Unmapped kit keys: {sorted(missing)}')
        assets.extend(v.get('file') if isinstance(v, dict) else v for v in kit.values())
    else:
        assets.append(kit)
    for asset in assets:
        if asset is not None:
            require(isinstance(asset, str) and Path(asset).is_absolute() and Path(asset).exists(),
                    f'Expected absolute path to a local studio asset: {asset}')


def _tracks(notes, picks, bpm):
    events = parts({'notes':notes})
    active = [k for k in PARTS if events[k]]
    require(active and set(active) == set(picks), 'Studio must match all active roles')
    tracks = {}
    for role in active:
        pick = picks[role]
        require(isinstance(pick.get('name'), str) and pick['name'].strip(), 'Missing instrument name')
        _check_sound(pick['sound'], events[role])
        fader = float(pick['gainDb'])
        require(-60 <= fader <= 12, f'Invalid {role} fader')
        channel = PITCHED.index(role) if role in PITCHED else 9
        rows = [dict(key=n['key'], vel=n['velocity'], beat=n['start']*bpm/60,
                     dur=n['duration']*bpm/60, channel=channel) for n in events[role]]
        t = track(role, pick['sound'], rows, pick.get('fx', []))
        t.update(gain=fader, pan=0., harmony=role in PITCHED)
        tracks[role] = t
    return _dependencies(active, tracks)


def _native(wl, directory, tracks):
    with tempfile.TemporaryDirectory(prefix='settings-', dir=directory) as profile:
        env = _environment(Path(profile))

        def run(*args):
            result = subprocess.run([str(wl), *args, '--json'], cwd=directory, env=env,
                                    capture_output=True, stdin=subprocess.DEVNULL, timeout=600)
            if result.returncode:
                detail = (result.stderr or result.stdout).decode('utf8', 'replace')[-1600:]
                raise RuntimeError(f'Wavelength {args[0]} failed: {detail}')
            report = json.loads(result.stdout)
            if not report.get('ok') or report.get('failedTracks') or report.get('defaultsApplied'):
                raise RuntimeError(f'Invalid Wavelength {args[0]} result: {str(report)[:900]}')
            return report

        midi = run('export', 'job.json', '--out', 'Song.mid')
        path = directory/'Song.mid'
        if (midi.get('notes') != sum(len(t['notes']) for t in tracks)
                or midi.get('tracks') != len(tracks) or not path.is_file()
                or path.read_bytes()[:4] != b'MThd'):
            raise RuntimeError('Incomplete MIDI export')
        return run('render', 'job.json', '--out', 'render', '--no-png',
                   '--stems', 'float', '--deliver', 'wav:24', '--jobs', '0')


def _capture(directory, frames, tracks, report):
    items = report.get('tracks') or []
    if (report.get('sampleRate') != SR or report.get('dropouts')
            or [r.get('name') for r in items] != [t['name'] for t in tracks]):
        raise RuntimeError('Unexpected native capture, dropouts or missing parts')
    warnings = report.get('warnings') or []
    for warning in [*warnings, *(v for r in items for v in r.get('warnings') or [])]:
        if 'matched no sample zone' in str(warning).lower():
            raise RuntimeError(f'Unmapped studio notes: {warning}')
    out = directory/'render'
    mix = _wav(out/'mix.wav', frames)
    if not mix.any():
        raise RuntimeError('Silent native mix')
    buses = {role: np.zeros_like(mix) for role in ROLES}
    for i, (t, item) in enumerate(zip(tracks, items), 1):
        role = t['name']
        file = out/'stems'/f'{i:02d}-{role}.wav'
        if (item.get('notes') != len(t['notes'])
                or (directory/item.get('file', '')).resolve() != file):
            raise RuntimeError(f'Invalid {role} capture')
        x = _wav(file, frames)
        if np.max(np.abs(x)) <= 1.e-7:
            raise RuntimeError(f'Silent {role} instrument')
        buses['drums' if role in ('kick','snare') else role] += x*gain(t['gain'])
    # The files are post-insert, pre-fader. Recover the shared normalization
    # from the native float mix because Wavelength rounds its JSON gain to 0.1 dB.
    premix = sum(buses.values())
    power = float(np.sum(premix*premix))
    scale = float(np.sum(premix*mix))/power if power else 0.
    if not 0 < scale < np.inf:
        raise RuntimeError('Invalid native normalization')
    for x in buses.values():
        x *= scale
    buses['residual'] = mix-sum(buses.values())
    fraction = rms(buses['residual'])/rms(mix)
    if not fraction <= 1.e-5:
        raise RuntimeError('Native mix does not reconstruct from selected instruments')
    return buses, dict(normalizeGainDb=round(float(db(scale)), 6),
                       relativeResidualRms=fraction, noteCount=sum(r['notes'] for r in items),
                       warnings=warnings, dropouts=[])


def render(directory: Path, source, plan, wl: Path, picks: dict) -> dict:
    """Export an editable project and MIDI. Return five aligned buses plus residual.

    The caller verifies the setup manifest. The source supplies only frame count
    and format validation. Note times are absolute seconds including any pickup.
    """
    bpm, meter, origin, notes, _ = _clean(source, plan, {})
    tracks = _tracks(notes, picks, bpm)
    wl, directory = Path(wl).resolve(), Path(directory).resolve()
    if not wl.is_file():
        raise FileNotFoundError(wl)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('job.json','Song.mid','choices.json','render','sounds.json','defaults.json'):
        if (directory/name).exists() or (directory/name).is_symlink():
            raise FileExistsError(directory/name)
    # Wavelength rounds fractional durations upward to a whole frame.
    job = dict(tempo=bpm, sampleRate=SR, timeSignature=[meter,4], leadIn=0, tail=0,
               blockSize=512, length=(len(source)-.01)/SR, normalize=-3., tracks=tracks)
    if 0 <= origin < len(source)/SR:
        job['markers'] = [dict(name='Downbeat', beat=origin*bpm/60)]
    _json(directory/'job.json', job)
    report = _native(wl, directory, tracks)
    stems, capture = _capture(directory, len(source), tracks, report)
    voices = {k:row['name'] for k,row in picks.items()}
    gains = {t['name']:t['gain'] for t in tracks}
    _json(directory/'choices.json', dict(
        version=1, method='Selected studio', sampleRate=SR, frames=len(source), tempo=bpm,
        beatsPerBar=meter, origin=origin, choices=picks, gains=gains, capture=capture,
        settings=dict(voices=voices, gains=gains)))
    return stems
