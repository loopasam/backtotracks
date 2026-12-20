"""Human-readable summary of a local setup. Original recordings are never embedded."""
from common import load
from studio_plan import ROLES


def clean(v):
    return str(v).replace('|',r'\|').replace('\n',' ').replace('<','&lt;').replace('>','&gt;')


def effect(fx):
    kind=fx['type']
    if kind=='eq':
        return ' + '.join(f"High-pass filter at {b['freq']} Hz" for b in fx['bands'])
    if kind=='duck':
        return (f"Kick-triggered ducking by {fx['depth']} dB with {fx['attack']} ms attack, "
                f"{fx['hold']} ms hold and {fx['release']} ms release")
    if kind=='compressor':
        return f"Compressor at {fx['threshold']} dB, {fx['ratio']:g}∶1 ratio"
    return kind.title()+f" at {100*fx['mix']:g}% wet"


def observations(checks,goals):
    """Flag differences shared by all previews without changing any target."""
    rows=[q for q in checks if 'profile' in q]
    if not rows:
        return []
    lines=[]
    for label,preview,pro in [
        ('Stereo side level',[q['context']['widthDb'] for q in rows],goals['widthDb']),
        ('Low bass relative to upper bass',[q['profile']['lowRatioDb'] for q in rows],goals['bass'])]:
        direction='below' if max(preview)<min(pro) else 'above' if min(preview)>max(pro) else ''
        if direction:
            lines.append(f'{label} was {direction} the reference range in every audition '
                         f'({min(preview):+.2f} to {max(preview):+.2f} dB against {min(pro):+.2f} to {max(pro):+.2f} dB).')
    return lines


def report(folder):
    cfg=load(folder/'studio.json')
    inventory=load(folder/'catalog.json')
    counts=inventory['counts']
    goals=cfg['targets']
    manifest=load(folder/'inputs.json')
    results=load(folder/'auditions.json')
    pairs=load(folder/'pairs.json')
    effects=load(folder/'effects.json')
    exposed=load(folder/'plan.json')['sections']
    parts=cfg['roles']
    complete='Setup complete' if cfg['ready'] else 'Needs attention'
    attempts=sum(r['tried'] for r in cfg['counts'].values())
    successes=sum(r['usable'] for r in cfg['counts'].values())
    checks=sum(r['tested'] for r in cfg['coverage'].values())
    missed=sum(len(r['failed']) for r in cfg['coverage'].values())
    lines=[
        '# Studio setup · '+clean(manifest['files'][0]['name']),
        '',
        f"**{complete}** · {cfg['tempo']:g} BPM · {cfg['beatsPerBar']}/4 · {cfg['duration']:.2f} seconds",
        '',
        'The studio stopped before production. These are instrument auditions. There is no full-song take or reproduction score.',
        '',
        '## Selected instruments',
        '',
        '| Part | Sound | Gain | Processing | Alternate | Usable / tried |',
        '|---|---|---:|---|---|---:|']
    for role in ROLES:
        if role not in cfg['requirements']:
            continue
        stats=cfg['counts'][role]
        pick=parts.get(role)
        if not pick:
            lines.append(f"| {role.title()} | Unresolved | — | — | — | 0 / {stats['tried']} |")
            continue
        alt=pick.get('alternate') or {}
        chain=' + '.join(effect(x) for x in pick['fx']) or 'Dry'
        lines.append(f"| {role.title()} | {clean(pick['name'])} | {pick['gainDb']:+.1f} dB | {chain} | "
                     f"{clean(alt.get('name','—'))} | {stats['usable']} / {stats['tried']} |")
    lines+=['',f"The local scan counted {counts['audio']:,} audio files, {counts['sampleEntries']} library entries and "
            f"{counts['builtinPresets']} built-in presets. {successes} of {attempts} role and sound combinations returned usable measurements.",
            '',f"**Playback check** · {checks-missed} of {checks} isolated notes sounded. Each required MIDI key was tested at 40% and 85% velocity after selection.",
            '',f"Ensemble trim {cfg['masterTrimDb']:+.1f} dB. This is a preview safety margin. Final mastering has not run.",
            '', '## Reference settings','',
            '| Mix reference | Loudness (LUFS) | Side / mix (dB) | Low / upper bass (dB) |',
            '|---|---:|---:|---:|']
    for name,level,spread,low in zip(goals['referenceFiles'],goals['loudness'],goals['widthDb'],goals['bass']):
        lines.append(f'| {clean(name)} | {level:.2f} | {spread:.2f} | {low:+.2f} |')
    lines+=['', '### Ensemble checks','',
            '| Audition | Side / mix (dB) | Low / upper bass (dB) | Sample peak with trim (dBFS) |',
            '|---|---:|---:|---:|']
    for q in cfg['ensemble']:
        if 'profile' in q:
            lines.append(f"| Section {q['section']} | {q['context']['widthDb']:.2f} | "
                         f"{q['profile']['lowRatioDb']:+.2f} | {q['peakDb']+cfg['masterTrimDb']:+.2f} |")
    lines+=['','Stereo width uses the side signal relative to the whole mix. The bass ratio compares 20–120 Hz with 120–250 Hz. '
               'These short tests can flag differences worth checking later. The reference values summarize entire tracks.']
    lines+=['']+['- '+v for v in observations(cfg['ensemble'],goals)]
    lines+=['',f"Proposed master target **{goals['targetLufs']:.2f} LUFS**. The reference ranges guide tonal balance, bass distribution and stereo width. "
            'The source supplies notes, timing, articulation and instrumentation. The measurements use approximate meters.',
            '', 'Locked targets · '+' · '.join(f'{k.title()} {v}' for k,v in goals['scores'].items()),
            '', '## Selection evidence','',
            '| Source passage | Start | End | Purpose |','|---|---:|---:|---|']
    for w in cfg['windows']:
        lines.append(f"| {w['section']} | {w['start']:.3f} s | {w['end']:.3f} s | Audition |")
    for j in goals['reserved']:
        w=exposed[j-1]
        lines.append(f"| {j} | {w['start']:.3f} s | {w['end']:.3f} s | Reserved for later validation |")
    lines+=['', 'Each candidate plays the same part in each eligible passage. The source is separated into estimated roles. '
            'The measurements account for tone, envelope, stereo width, attack and per-role pitch or decay. '
            'Lower distance means a closer match within that role. These are selection distances, not percentages of accuracy.',
            '', '| Part | Auditioned notes | MIDI range | Selected distance | Closest dry options |','|---|---:|---:|---:|---|']
    for k,row in parts.items():
        need=cfg['requirements'][k]
        short=', '.join(
            f"{clean(v['name'])} {v['loss']:.3f}" for v in results[k][:3] if 'loss' in v)
        lines.append(f"| {k.title()} | {need['auditionEvents']} | {'–'.join(map(str,need['fullRange']))} | {row['loss']:.3f} | {short} |")
    if pairs:
        lines+=['',f"**Kick and bass** · {len(pairs)} pairs compared. Their combined fit includes low-frequency motion and the professional mix range."]
        for k in ('kick','bass'):
            if parts[k]['id']!=results[k][0]['id']:
                lines.append(f"The preferred {k} changed from {clean(results[k][0]['name'])} in isolation to "
                             f"{clean(parts[k]['name'])} when paired.")
    lines+=['','## Processing decisions','']
    for k,opts in effects.items():
        selected=next((v for v in opts.values() if v.get('selected')),None)
        if selected:
            fx=selected['fx'][0]
            lines.append(f"- **{k.title()}** · {effect(fx)}. Mean distance reduction {selected['meanImprovement']:.4f}.")
        else:
            lines.append(f"- **{k.title()}** · Dry. No measured alternative cleared the improvement and stability thresholds.")
    cautions=list(cfg['issues'])+list(inventory['warnings'])
    for k,row in parts.items():
        alt=row.get('alternate')
        if alt and abs(alt['loss']-row['loss'])<.005:
            cautions.append(f"{k.title()} · Very close dry match between {row['name']} and {alt['name']} "
                            f"(distance difference {abs(alt['loss']-row['loss']):.4f}).")
    for role,pick in parts.items():
        cautions.extend(role.title()+' · '+w for w in pick.get('warnings',[]))
    for section in cfg['ensemble']:
        for role,why in section['failed'].items():
            cautions.append(role.title()+' · '+why)
        for notes in section['warnings'].values():
            cautions.extend(notes)
    if cautions:
        lines+=['','## Checks and gaps','']+['- '+clean(w) for w in dict.fromkeys(cautions)]
    lines+=['','## Local project files','',
            '[Studio configuration](studio.json) · [Empty Wavelength template](studio-template.json) · '
            '[Audition measurements](auditions.json) · [Pair comparisons](pairs.json) · '
            '[Effect tests](effects.json) · [Reference targets](targets.json) · [Asset lock](studio.lock.json)',
            '', 'The setup is private to this machine. Keep the input copies, instrument paths and generated sample files together.']
    (folder/'Studio.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
