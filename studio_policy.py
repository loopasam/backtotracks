"""Choose local instrument changes from prequalified options and training errors.

The controller can accept or reject any suggestion. Only complete assignments
identify a repeat, so the same sound can be reconsidered with a different band.
"""
from math import isfinite


PITCHED = ('lead', 'pad', 'bass')
DRUMS = ('kick', 'snare', 'hats')

# A direct musical mismatch is stronger evidence than a shared mix symptom.
EVIDENCE = {
    'lead':  ('melody', 'timbre', 'articulation', 'envelope', 'micro'),
    'pad':   ('harmony', 'richness', 'fullness', 'depth', 'density'),
    'bass':  ('bass', 'bassWeight', 'bassCharacter', 'interplay', 'articulation'),
    'kick':  ('drums', 'interplay', 'transients', 'attack', 'bassWeight'),
    'snare': ('drums', 'accents', 'transients', 'attack', 'groove'),
    'hats':  ('drums', 'groove', 'accents', 'micro', 'attack'),
}

GATES = {
    'lead': ('lead',),
    'sustain': ('pad',),
    'lowBalance': ('bass', 'kick'),
    'kick': ('kick',),
}


def _urgency(feedback, role):
    losses = feedback.get('losses', {})
    primary, *rest = EVIDENCE[role]
    shared = [float(losses.get(k, 0.)) for k in rest]
    direct = float(losses.get(primary, 0.))
    if not all(isfinite(v) for v in [direct, *shared]):
        raise ValueError('Non-finite training loss')
    gate = any(role in GATES.get(g, ()) for g in feedback.get('failed', ()))
    return .50*direct + .30*max(shared) + .20*sum(shared)/len(shared) + .40*gate


def _groups(drums, options, current):
    """Prefer real kits. A staggered bank of individual hits can fill gaps."""
    kits = {}
    alternatives = {}
    for k in drums:
        alternatives[k] = []
        for row in options[k]:
            kit = row.get('kitId')
            if kit is not None and kit != '':
                # The highest-ranked playable sound for this role in this kit.
                kits.setdefault(kit, {}).setdefault(k, row)
            if row['id'] != current[k]:
                alternatives[k].append(row)
    for group in kits.values():
        if len(group) >= 2:
            yield group, True
    # Try the best alternatives together, then the next best, and so on.
    # This takes linear space even with hundreds of hits on each instrument.
    available = {k: seq for k, seq in alternatives.items() if seq}
    if len(available) >= 2:
        for i in range(max(map(len, available.values()))):
            yield {k: seq[min(i, len(seq)-1)] for k, seq in available.items()}, False


def proposals(feedback, current, choices, history):
    """Return ordered {track: candidate_id} changes against the accepted parent.

    Pass only assessment.training_feedback and the chronological assignment
    history, including rejected trials. The neighborhood consists of isolated
    changes, known drum kits, and joint percussion alternatives by audition
    rank. Do not enumerate the product of every instrument in the catalog.
    """
    # A split part has its own sound history, but shares the grader's role
    # evidence. Earlier banks have only canonical names and no role field.
    roles = {}
    options = {}
    for k in current:
        rows = choices.get(k, ())
        role = rows[0].get('role', k) if rows else k
        if role not in EVIDENCE or (k in EVIDENCE and k != role):
            raise ValueError('Unknown or conflicting instrument role')
        roles[k] = role
        ids = set()
        for row in rows:
            key = row['id']
            if row.get('role', k) != role:
                raise ValueError('Inconsistent instrument role for '+k)
            if not isinstance(key, str) or not key or key in ids or not isfinite(row['loss']):
                raise ValueError('Invalid or duplicate candidate for '+k)
            ids.add(key)
        options[k] = sorted(rows, key=lambda row: row['loss'])
    tracks = sorted(roles, key=lambda k: ((PITCHED+DRUMS).index(roles[k]), k != roles[k], k))
    drums = [k for k in tracks if roles[k] in DRUMS]

    previous = [*history, current]
    if any(state.keys() != current.keys() or
           any(not isinstance(v, str) or not v for v in state.values()) for state in previous):
        raise ValueError('Expected complete studio assignments with string IDs')

    def key(state):
        return tuple(state[k] for k in tracks)

    seen = {key(p) for p in previous}
    urgency = {k: _urgency(feedback, roles[k]) for k in tracks}
    tested = {k: {p[k] for p in previous} for k in tracks}
    groups, singles = [], []
    for group, real_kit in _groups(drums, options, current):
        change = {k: r['id'] for k, r in group.items() if r['id'] != current[k]}
        if len(change) < 2:
            continue
        loss = sum(r['loss'] for r in group.values())/len(group)
        groups.append(((not real_kit, -len(group), -max(urgency[k] for k in change), loss), change))
    for k in tracks:
        alternatives = (row for row in options[k] if row['id'] != current[k])
        for i, row in enumerate(alternatives):
            cid = row['id']
            # Try a fresh voice for a weak role before recycling a previous
            # choice in another context. Spread trials across available roles.
            score = urgency[k]/len(tested[k])
            singles.append(((cid in tested[k], i, -score, row['loss']), {k: cid}))

    def unseen(items):
        moves = []
        for _, change in sorted(items, key=lambda pair: pair[0]):
            assignment = key({**current, **change})
            if assignment not in seen:
                seen.add(assignment)
                moves.append(change)
        return moves

    kits = unseen(groups)
    individual = unseen(singles)
    pitched = next((c for c in individual if roles[next(iter(c))] in PITCHED), None)
    drum = kits[0] if kits else next((c for c in individual if roles[next(iter(c))] in DRUMS), None)
    # Reserve one early opportunity per family even when called again after
    # each trial. A lone hit does not consume an available multi-hit trial.
    pitch_tried = any(len(tested[k]) > 1 for k in tracks if roles[k] in PITCHED)
    percussion_tried = any(sum(p[k] != previous[0][k] for k in drums) >= (2 if kits else 1)
                           for p in previous)
    first = [c for c, tried in ((pitched, pitch_tried), (drum, percussion_tried))
             if c is not None and not tried]
    first.sort(key=lambda c: -max(urgency[k] for k in c))
    remaining = [c for c in individual if c not in first]
    other_kits = [c for c in kits if c not in first]
    # Revisit kits regularly without crowding out single-role experiments.
    result = first[:]
    for i in range(max(len(remaining), len(other_kits))):
        if i < len(remaining):
            result.append(remaining[i])
        if i < len(other_kits):
            result.append(other_kits[i])
    return result
