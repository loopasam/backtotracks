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


def suggest(job, feedback, attempt, roles=None):
    """Propose one native job edit, based only on the parent and training feedback.

    attempt counts automatic native trials, starting at zero. Rotate across
    the ranked alternatives, including on rollback to an identical parent.
    A track-to-role map lets split instruments share evidence but keep their
    own settings. Omit it to replay a legacy six-part policy.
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

    def members(role):
        if roles is None:
            return [role] if role in active else []
        return sorted((k for k in active if roles.get(k, k) == role
                       and active[k]['plugin'] != 'builtin:audio'), key=lambda k: (k != role, k))

    def preferred(*families):
        for family in families:
            names = members(family)
            if names:
                return names
        return []

    def add(change, metrics, checks, tracks=None, top=None):
        # The largest error drives the test. Corroborating metrics break ties.
        values = [max(0., min(1., losses.get(m, 0.))) for m in metrics]
        priority = .8 * max(values) + .2 * sum(values) / len(values)
        if gates.intersection(checks):
            priority += .6
        tracks = {k: v for k, v in (tracks or {}).items() if _different(active[k], v)}
        if priority and (tracks or top and _different(job, top)):
            trials.append((priority, dict(change=change, tracks=tracks, job=top or {})))

    def insert(name, effect, change, metrics, checks=()):
        chain = active[name].get('fx', [])
        # Do not keep stacking the same treatment, or turn on bypassed inserts.
        for old in chain:
            if old.get('type') == effect['type']:
                if old['type'] != 'eq' or any(
                        b['type'] == effect['bands'][0]['type'] for b in old.get('bands', [])):
                    return
        add(change, metrics, checks, {name: dict(fx=[*chain, effect])})

    for trigger in members('kick'):
        if not active[trigger].get('notes'):
            continue
        for bass in members('bass'):
            insert(bass, dict(type='duck', trigger=trigger, depth=2, attack=4, hold=18, release=105),
                   f'Make room for the {trigger} with a short {bass} duck',
                   ('interplay', 'separation', 'attack'), ('kick',))
    for bass in preferred('bass', 'kick'):
        for delta in (1.5, -1.5):
            insert(bass, dict(type='eq', bands=[dict(type='lowshelf', freq=112, gain=delta)]),
                   f'Test {bass} weight below 112 Hz ({delta:+g} dB)',
                   ('bassWeight', 'bass', 'bassCharacter'), ('lowBalance',))
    for kick in members('kick'):
        insert(kick, dict(type='compressor', threshold=-23, ratio=2, attack=18,
                          release=90, mix=.45, match='static'),
               f'Preserve the {kick} attack while controlling its tail',
               ('transients', 'attack', 'drums'), ('kick',))

    # Keep the pitch, duration, event count and written rhythms intact.
    for family in ('hats', 'snare', 'bass'):
        available = [k for k in members(family) if active[k].get('notes')]
        for name in available:
            inherited = job.get('groove', {}).get('lay', 0.)
            lay = active[name].get('groove', {}).get('lay', inherited)
            for offset in (.012, -.012):
                if abs(lay + offset) <= .04:
                    add(f'Test {name} timing ({offset:+g} beat)', ('groove', 'micro'), (),
                        {name: dict(groove=dict(lay=round(lay + offset, 5)))})
        if available and roles is None:
            break

    for role, metric, onset, tail in [('lead', 'articulation', .006, .19),
                                      ('pad', 'fullness', .048, .42),
                                      ('bass', 'bassCharacter', .004, .09)]:
        for name in members(role):
            t = active[name]
            synth = t['plugin'] == 'builtin:synth'
            if synth or (t['plugin'] == 'builtin:sampler' and not t['sampler'].get('oneShot')):
                envelope = dict(attack=onset, release=tail)
                patch = dict(synth=dict(amp=envelope)) if synth else dict(sampler=envelope)
                add(f'Shape {name} attack and release', (metric, 'envelope'), (), {name: patch})
            if synth and role == 'lead' and 'cutoff' not in t.get('automation', {}).get('params', {}):
                cutoff = dict(value=4700, lfo=dict(rate='2/1', depth=.18, shape='sine'))
                add(f'Vary {name} filter brightness over eight beats', ('timbre', 'instruments', 'micro'),
                    (), {name: dict(automation=dict(params=dict(cutoff=cutoff)))})

    # Preserve other automation, including existing user-authored gain rides.
    for family in ('lead', 'pad', 'hats', 'snare'):
        available = [k for k in members(family) if 'gain' not in active[k].get('automation', {})]
        for name in available:
            swell = dict(value=0, lfo=dict(rate='1/1', depth=.7, shape='sine'))
            add(f'Test a gentle {name} volume swell', ('energy', 'tension', 'progression', 'accents'),
                ('drop',), {name: dict(automation=dict(gain=swell))})
        if available and roles is None:
            break

    for sustained in preferred('pad', 'lead', 'bass'):
        insert(sustained, dict(type='saturate', drive=5., mix=.32, match='static'),
               f'Add level-matched harmonics to {sustained}',
               ('richness', 'harmony', 'fullness'), ('sustain',))
    for lead in members('lead'):
        for delta in (1.25, -1.25):
            insert(lead, dict(type='eq', bands=[dict(type='highshelf', freq=2700, gain=delta)]),
                   f'Test {lead} presence above 2.7 kHz ({delta:+g} dB)',
                   ('timbre', 'melody', 'stemBalance', 'balance'), ('toneRange', 'lead'))

    pan = {k: dict(pan=position if i % 2 == 0 else -position)
           for role, position in [('hats', .14), ('pad', -.1)]
           for i, k in enumerate(members(role))
           if 'pan' not in active[k].get('automation', {}) and abs(active[k].get('pan', 0)) < .18}
    if 'phase' not in gates:
        parts = ' and '.join(pan)
        if len(parts)>145:
            parts = f'{len(pan)} tracks'
        add('Place ' + parts + ' in the stereo image', ('stereo', 'separation'), (), pan)
    buses = job.get('buses', [])
    sends = {k: dict(sends={'Ambience': db}) for role, db in
             [('lead', -20), ('pad', -18), ('snare', -22)] for k in members(role)}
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
