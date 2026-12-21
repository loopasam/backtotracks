"""Print a selected performance, optionally with native Wavelength controls."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from common import ROLES, SR, db, gain, require, rms
from instruments import _clean, _json, _wav
from studio_plan import PITCHED, ROLES as PARTS, parts, roles as plan_roles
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


def _tracks(plan, picks):
    bpm = plan['bpm']
    events = parts(plan)
    roles = plan_roles(plan)
    active = [k for k in roles if events[k]]
    require(active and set(active) == set(picks), 'Studio must match all active tracks')
    # Preserve the original three melodic channels and GM percussion. Separate
    # pitched splits can sustain the same key independently after MIDI export.
    extra = iter(i for i in range(len(PITCHED), 16) if i != 9)
    tracks = {}
    for name in active:
        role = roles[name]
        pick = picks[name]
        require(isinstance(pick.get('name'), str) and pick['name'].strip(), 'Missing instrument name')
        _check_sound(pick['sound'], events[name])
        fader = float(pick['gainDb'])
        require(-60 <= fader <= 12, f'Invalid {name} fader')
        channel = 9
        if role in PITCHED:
            channel = PITCHED.index(role) if name == role else next(extra, None)
            require(channel is not None, 'Too many pitched tracks for separate MIDI channels')
        rows = [dict(key=n['key'], vel=n['velocity'], beat=n['start']*bpm/60,
                     dur=n['duration']*bpm/60, channel=channel) for n in events[name]]
        t = track(name, pick['sound'], rows, pick.get('fx', []))
        pan = plan.get('orchestration', {}).get('tracks', {}).get(name, {}).get('pan', 0.)
        require(-1 <= pan <= 1, 'Invalid track pan')
        t.update(gain=fader, pan=pan, harmony=role in PITCHED)
        tracks[name] = t
    return _dependencies(active, tracks)


def _native(wl, directory, tracks, *, controlled=False):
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
        if not path.is_file() or path.read_bytes()[:4] != b'MThd':
            raise RuntimeError('Incomplete MIDI export')
        if not controlled and (midi.get('notes') != sum(len(t['notes']) for t in tracks)
                               or midi.get('tracks') != len(tracks)):
            raise RuntimeError('Incomplete MIDI export')
        report = run('render', 'monitors.json' if controlled else 'job.json',
                     '--out', 'render', '--no-png', '--stems', 'float', '--deliver', 'wav:24',
                     '--jobs', '0')
        if controlled:
            # MIDI effects can multiply notes. Audio clips have no MIDI track.
            counts = [row.get('notes') for row in report.get('tracks') or []]
            if (any(type(n) is not int or n < 0 for n in counts)
                    or midi.get('tracks') != sum(n > 0 for n in counts)
                    or midi.get('notes') != sum(counts)):
                raise RuntimeError('MIDI export differs from rendered performance')
            report['midiOmissions'] = midi.get('left out', [])
        return report


def _capture(directory, frames, tracks, report, roles=None):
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
        name = t['name']
        role = roles[name] if roles is not None else name
        slug = re.sub('-+', '-', name).rstrip('-')
        file = out/'stems'/f'{i:02d}-{slug}.wav'
        if (item.get('notes') != len(t['notes'])
                or (directory/item.get('file', '')).resolve() != file):
            raise RuntimeError(f'Invalid {name} capture')
        x = _wav(file, frames)
        if np.max(np.abs(x)) <= 1.e-7:
            raise RuntimeError(f'Silent {name} instrument')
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


def base_job(source, plan, picks):
    """Build the native instrument job from the score, including any pickup."""
    bpm, meter, origin, notes, _ = _clean(source, plan, {})
    tracks = _tracks(dict(plan, notes=notes, bpm=bpm), picks)
    # Wavelength rounds fractional durations upward to a whole frame.
    job = dict(tempo=bpm, sampleRate=SR, timeSignature=[meter,4], leadIn=0, tail=0,
               blockSize=512, length=(len(source)-.01)/SR, normalize=-3., tracks=tracks)
    if 0 <= origin < len(source)/SR:
        job['markers'] = [dict(name='Downbeat', beat=origin*bpm/60)]
    return job


def _prepare(wl, directory):
    wl, directory = Path(wl).resolve(), Path(directory).resolve()
    if not wl.is_file():
        raise FileNotFoundError(wl)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('job.json','Song.mid','choices.json','render','sounds.json','defaults.json',
                 'monitors.json','edits.json'):
        if (directory/name).exists() or (directory/name).is_symlink():
            raise FileExistsError(directory/name)
    return wl, directory


def render(directory: Path, source, plan, wl: Path, picks: dict) -> dict:
    """Export the initial instrument project, MIDI and five buses plus residual."""
    job = base_job(source, plan, picks)
    tracks = job['tracks']
    if any(t['pan'] for t in tracks):
        # Record host pan law with post-fader monitors, just like native edits.
        return render_job(directory, source, plan, wl, picks, job, plan_roles(plan))
    wl, directory = _prepare(wl, directory)
    _json(directory/'job.json', job)
    report = _native(wl, directory, tracks)
    roles = plan_roles(plan) if 'orchestration' in plan else None
    stems, capture = _capture(directory, len(source), tracks, report, roles)
    voices = {k:row['name'] for k,row in picks.items()}
    gains = {t['name']:t['gain'] for t in tracks}
    choices = dict(
        version=1, method='Selected studio', sampleRate=SR, frames=len(source), tempo=job['tempo'],
        beatsPerBar=job['timeSignature'][0], origin=float(plan['origin']), choices=picks,
        gains=gains, capture=capture,
        settings=dict(voices=voices, gains=gains))
    if roles is not None:
        choices['roles'] = roles
    _json(directory/'choices.json', choices)
    return stems


def _monitored(job, roles):
    """Record the host's post-fader output without approximating automation in Python.

    Bus stems are pre-fader, sends are post-pan. A monitor's return gain of
    10**(-8000/20) is zero even in double precision. No monitor feeds the mix.
    Keep the editable job and the MIDI export free of these internal buses.
    """
    tracks = job['tracks']
    names = [t['name'] for t in tracks]
    require(len(names) == len(roles) and set(names) == set(roles) and names,
            'Expected one unique role assignment per track')
    require(set(roles.values()) <= set(PARTS), 'Unknown studio role')
    buses = list(job.get('buses', []))
    for item in [*tracks, *buses]:
        require(isinstance(item, dict) and isinstance(item.get('name'),str)
                and item['name'].strip() and isinstance(item.get('output',''),str)
                and isinstance(item.get('sends',{}),dict), 'Invalid channel routing')
    taps = {}
    copies = []
    for t in tracks:
        role = roles[t['name']]
        stem = 'drums' if role in ('kick', 'snare') else role
        sends = dict(t.get('sends', {}))
        if not t.get('mute'):
            name = taps.setdefault(stem, 'bttmonitor'+stem)
            sends[name] = 0
        copies.append(dict(t, sends=sends))
    require(taps, 'Cannot render a muted project')
    for item in [*tracks, *buses]:
        for key in [item['name'], item.get('output',''), *item.get('sends',{})]:
            # Bus filenames use lowercase and strip punctuation.
            slug = re.sub('[^a-z0-9]', '', key.lower())
            require(slug not in taps.values(), 'Reserved monitor name')
    buses.extend(dict(name=n, gain=-8000, stem=True) for n in taps.values())
    return dict(job, tracks=copies, buses=buses), taps


def _check_report(directory, tracks, report):
    items = report.get('tracks') or []
    if (report.get('sampleRate') != SR or report.get('dropouts') or report.get('failedTracks')
            or [r.get('name') for r in items] != [t['name'] for t in tracks]):
        raise RuntimeError('Unexpected native capture, dropouts or missing parts')
    unsupported = ('unknown setting', 'unknown parameter', 'unknown field', 'matched no sample zone',
                   'have no drums sound', 'have no fx sound', 'not played', 'not mapped',
                   'instruments ignore state', 'only play on builtin:sampler and builtin:synth',
                   'no sidechain input', 'could not load', 'rendered silence', 'fallback',
                   'changed no parameter', 'no parameter changed', 'plugin skipped')
    warnings = report.get('warnings') or []
    for warning in [*warnings, *(w for t in items for w in t.get('warnings') or [])]:
        if any(word in str(warning).lower() for word in unsupported):
            raise RuntimeError(f'Unapplied Wavelength control or missing sound: {warning}')
    for i,(t, item) in enumerate(zip(tracks, items), 1):
        name = t['name']
        file = (directory/item.get('file','')).resolve()
        if (file.parent != directory/'render/stems' or not file.name.startswith(f'{i:02d}-')
                or not file.is_file() or file.suffix != '.wav'):
            raise RuntimeError(f'Invalid native stem for {name}')
        if (item.get('levels',{}).get('silent',True)
                or (not item.get('notes') and t['plugin'] != 'builtin:audio')):
            raise RuntimeError(f'Silent {name} instrument')
        if t['plugin'].startswith('builtin:'):
            if item.get('plugin') != t['plugin']:
                raise RuntimeError(f'Instrument did not apply on {name}')
        elif (not item.get('plugin') or item['plugin'].startswith('builtin:')
              or t.get('state') and not item.get('stateFormat')
              or t.get('params') and not item.get('paramsApplied')
              or t.get('automation',{}).get('params') and not item.get('automatedParams')):
            raise RuntimeError(f'Instrument, state or parameters did not apply on {name}')


def _post_fader(directory, frames, job, taps, report):
    """Capture instrument stems and account for downstream processing once."""
    _check_report(directory, job['tracks'], report)
    mix = _wav(directory/'render/mix.wav', frames)
    if rms(mix) <= 1.e-7:
        raise RuntimeError('Silent native mix')
    monitors = {r['name']:r for r in report.get('buses') or []}
    stems = {}
    for role in ROLES:
        if role not in taps:
            stems[role] = np.zeros_like(mix)
            continue
        tap = taps[role]
        path = directory/'render/stems'/f'bus-{tap}.wav'
        if (directory/monitors.get(tap,{}).get('file','')).resolve() != path:
            raise RuntimeError(f'Missing post-fader stem: {role}')
        stems[role] = _wav(path, frames)
        if np.max(np.abs(stems[role])) <= 1.e-7:
            raise RuntimeError(f'Silent post-fader stem: {role}')

    master = job.get('master', {})
    shared = bool(job.get('buses') or master.get('fx') or master.get('automation'))
    if shared:
        # No exact attribution of shared nonlinear DSP. Keep instrument levels
        # at the reported static gain; print the entire difference as a return.
        levels = report['mix']
        scale = gain(master.get('gain',0.) + levels['normalizeGainDb'] + levels['loudnessGainDb'])
    else:
        # JSON rounds gains to 0.1 dB. A dry render allows exact reconstruction.
        premix = sum(stems.values())
        power = float(np.sum(premix*premix))
        scale = float(np.sum(premix*mix))/power if power else 0.
    if not 0 < scale < np.inf:
        raise RuntimeError('Invalid native output gain')
    for x in stems.values():
        x *= scale
    stems['residual'] = mix - sum(stems.values())
    fraction = rms(stems['residual']) / rms(mix)
    if not np.isfinite(fraction) or (not shared and fraction > 1.e-5):
        raise RuntimeError('Invalid post-fader reconstruction')
    return stems, dict(stemGainDb=round(float(db(scale)), 6), sharedProcessing=shared,
                       relativeResidualRms=fraction, noteCount=sum(r['notes'] for r in report['tracks']),
                       midiOmissions=report.get('midiOmissions', []),
                       warnings=report.get('warnings', []), dropouts=[])


def render_job(directory, source, plan, wl, picks, job, roles):
    """Render an asset-verified native proposal and retain its editable job."""
    require(set(picks) == set(roles), 'Missing native instrument choices')
    require(job['sampleRate'] == SR and job.get('leadIn', 0) == 0
            and np.ceil(job['length']*SR) == len(source), 'Native frame alignment changed')
    monitored, taps = _monitored(job, roles)
    wl, directory = _prepare(wl, directory)
    _json(directory/'job.json', job)
    _json(directory/'monitors.json', monitored)
    tracks = job['tracks']
    report = _native(wl, directory, tracks, controlled=True)
    stems, capture = _post_fader(directory, len(source), job, taps, report)
    gains = {t['name']:t.get('gain',0.) for t in tracks}
    voices = {k:row['name'] for k,row in picks.items()}
    _json(directory/'choices.json', dict(
        version=2, method='Wavelength controls', sampleRate=SR, frames=len(source),
        tempo=job.get('tempo',120), beatsPerBar=job.get('timeSignature',[4,4])[0],
        origin=float(plan['origin']),
        choices=picks, roles=roles, gains=gains, capture=capture,
        settings=dict(voices=voices, gains=gains)))
    return stems
