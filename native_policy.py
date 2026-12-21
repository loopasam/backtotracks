"""Small, repeatable native trials for unattended runs.

The generic patch interface is wider than this search policy. Training losses
are unsigned, so these are hypotheses to grade, never claims that e.g. the
bass must be boosted. Try both directions for balance and timing.
"""
from copy import deepcopy
from math import isfinite


def _different(before, patch):
    """Does a recursive merge (lists replaced) change this object?"""
    return any(k not in before or (
        _different(before[k], v) if isinstance(v, dict) and isinstance(before[k], dict)
        else before[k] != v) for k, v in patch.items())


def suggest(job, feedback, attempt):
    """Propose one native job edit, based only on the parent and training feedback.

    attempt counts automatic native trials, starting at zero. Rotate across
    the ranked alternatives, including on rollback to an identical parent.
    """
    if type(attempt) is not int or attempt < 0:
        raise ValueError('Expected a nonnegative native attempt')
    losses = feedback.get('losses', {})
    gates = set(feedback.get('failed', ()))
    if any(not isfinite(v) for v in losses.values()):
        raise ValueError('Non-finite training loss')
    active = {t['name']: t for t in job.get('tracks', []) if not t.get('mute')}
    if not active:
        return None
    trials = []

    def add(change, metrics, checks, tracks=None, top=None):
        # The largest error drives the test. Corroborating metrics break ties.
        values = [max(0., min(1., losses.get(m, 0.))) for m in metrics]
        priority = .8 * max(values) + .2 * sum(values) / len(values)
        if gates.intersection(checks):
            priority += .6
        tracks = {k: v for k, v in (tracks or {}).items() if _different(active[k], v)}
        if priority and (tracks or top and _different(job, top)):
            trials.append((priority, dict(change=change, tracks=tracks, job=top or {})))

    def insert(role, effect, change, metrics, checks=()):
        if role not in active:
            return
        chain = active[role].get('fx', [])
        # Do not keep stacking the same treatment, or turn on bypassed inserts.
        for old in chain:
            if old.get('type') == effect['type']:
                if old['type'] != 'eq' or any(
                        b['type'] == effect['bands'][0]['type'] for b in old.get('bands', [])):
                    return
        add(change, metrics, checks, {role: dict(fx=[*chain, effect])})

    bass = 'bass' if 'bass' in active else 'kick'
    if 'kick' in active and active['kick'].get('notes'):
        insert('bass', dict(type='duck', trigger='kick', depth=2, attack=4, hold=18, release=105),
               'Make room for the kick with a short bass duck',
               ('interplay', 'separation', 'attack'), ('kick',))
    for delta in (1.5, -1.5):
        insert(bass, dict(type='eq', bands=[dict(type='lowshelf', freq=112, gain=delta)]),
               f'Test {bass} weight below 112 Hz ({delta:+g} dB)',
               ('bassWeight', 'bass', 'bassCharacter'), ('lowBalance',))
    insert('kick', dict(type='compressor', threshold=-23, ratio=2, attack=18,
                        release=90, mix=.45, match='static'),
           'Preserve the kick attack while controlling its tail',
           ('transients', 'attack', 'drums'), ('kick',))

    # Keep the pitch, duration, event count and written rhythms intact.
    for role in ('hats', 'snare', 'bass'):
        if role in active and active[role].get('notes'):
            inherited = job.get('groove', {}).get('lay', 0.)
            lay = active[role].get('groove', {}).get('lay', inherited)
            for offset in (.012, -.012):
                if abs(lay + offset) <= .04:
                    add(f'Test {role} timing ({offset:+g} beat)', ('groove', 'micro'), (),
                        {role: dict(groove=dict(lay=round(lay + offset, 5)))})
            break

    for role in ('lead', 'pad', 'bass'):
        t = active.get(role)
        if not t:
            continue
        synth = t['plugin'] == 'builtin:synth'
        if synth or (t['plugin'] == 'builtin:sampler' and not t['sampler'].get('oneShot')):
            onset, tail = {'lead': (.006, .19), 'pad': (.048, .42), 'bass': (.004, .09)}[role]
            envelope = dict(attack=onset, release=tail)
            patch = dict(synth=dict(amp=envelope)) if synth else dict(sampler=envelope)
            metric = dict(lead='articulation', pad='fullness', bass='bassCharacter')[role]
            add(f'Shape {role} attack and release', (metric, 'envelope'), (), {role: patch})
        if synth and role == 'lead' and 'cutoff' not in t.get('automation', {}).get('params', {}):
            cutoff = dict(value=4700, lfo=dict(rate='2/1', depth=.18, shape='sine'))
            add('Vary lead filter brightness over eight beats', ('timbre', 'instruments', 'micro'),
                (), {role: dict(automation=dict(params=dict(cutoff=cutoff)))})

    # Preserve other automation, including existing user-authored gain rides.
    for role in ('lead', 'pad', 'hats', 'snare'):
        if role in active and 'gain' not in active[role].get('automation', {}):
            swell = dict(value=0, lfo=dict(rate='1/1', depth=.7, shape='sine'))
            add(f'Test a gentle {role} volume swell', ('energy', 'tension', 'progression', 'accents'),
                ('drop',), {role: dict(automation=dict(gain=swell))})
            break

    sustained = next((k for k in ('pad', 'lead', 'bass') if k in active), None)
    if sustained:
        insert(sustained, dict(type='saturate', drive=5., mix=.32, match='static'),
               f'Add level-matched harmonics to {sustained}',
               ('richness', 'harmony', 'fullness'), ('sustain',))
    for delta in (1.25, -1.25):
        insert('lead', dict(type='eq', bands=[dict(type='highshelf', freq=2700, gain=delta)]),
               f'Test lead presence above 2.7 kHz ({delta:+g} dB)',
               ('timbre', 'melody', 'stemBalance', 'balance'), ('toneRange', 'lead'))

    pan = {role: dict(pan=position) for role, position in [('hats', .14), ('pad', -.1)]
           if role in active and 'pan' not in active[role].get('automation', {})
           and abs(active[role].get('pan', 0)) < .18}
    if 'phase' not in gates:
        add('Place ' + ' and '.join(pan) + ' in the stereo image', ('stereo', 'separation'), (), pan)
    buses = job.get('buses', [])
    sends = {k: dict(sends={'Ambience': db}) for k, db in
             [('lead', -20), ('pad', -18), ('snare', -22)] if k in active}
    if sends and not any(t['name'] == 'Ambience' for t in [*job['tracks'], *buses]):
        room = dict(name='Ambience', fx=[dict(type='reverb', mix=1, decay=1.3, highpass=240)])
        add('Test a shared short reverb return', ('depth', 'density', 'transitions'), (), sends,
            dict(buses=[*buses, room]))

    # Leave peak management at the end and the existing master target untouched.
    chain = job.get('master', {}).get('fx', [])
    if not any(e.get('type') == 'width' for e in chain):
        width = dict(type='width', amount=.84, monoBelow=105)
        add('Narrow the image and center low frequencies', ('bandWidth', 'translation'),
            ('phase',), top=dict(master=dict(fx=[width, *chain])))
    if not any(e.get('type') == 'compressor' for e in chain):
        glue = dict(type='compressor', threshold=-24, ratio=1.45, attack=26, release=140,
                    mix=.48, match='static')
        add('Test gentle parallel master compression', ('dynamics', 'mastering', 'smoothness'),
            ('delivery', 'gain'), top=dict(master=dict(fx=[glue, *chain])))

    if not trials:
        return None
    trials.sort(key=lambda pair: pair[0], reverse=True)
    return deepcopy(trials[attempt % len(trials)][1])
