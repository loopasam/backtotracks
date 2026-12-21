"""Compile an orchestrator's incremental native edits over the accepted Wavelength project."""
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from common import digest, load, require
from studio_assets import _members, _sfz_samples, verify_pins
from studio_catalog import AUDIO, _usable


# These are render/session contracts. All other installed musical fields are forwarded.
FIXED_JOB = {'sampleRate', 'leadIn', 'tail', 'length', 'tracks', 'deliver', 'stems',
             'picture', 'parallel', 'retries', 'import'}
FIXED_TRACK = {'name', 'fallback', 'stem'}
INSTRUMENT = {'plugin', 'state', 'preset', 'params', 'synth', 'sampler', 'clips', 'drum',
              'shepard', 'articulations', 'velocityTo'}
BUILTINS = {'builtin:'+name for name in ('synth','sampler','drums','fx','shepard','audio')}
SOURCES = {'sample','sfz','multisample','kit','soundfont','dspreset','exs','patch'}
EDIT_KEYS = {'pass','parent','change','job','tracks','choices','layers','noteEdits','finish'}


def merge(base, patch):
    """Object merge, array replacement, null deletion. Never mutate the winning take."""
    if not isinstance(patch, dict):
        return deepcopy(patch)
    out = deepcopy(base) if isinstance(base, dict) else {}
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = merge(out.get(key), value)
    return out


def header(edit, number, parent):
    require(isinstance(edit, dict) and not edit.keys()-EDIT_KEYS, 'Unknown proposal field')
    for k, value in [('pass',number), ('parent',parent)]:
        require(type(edit.get(k)) is int and edit[k] == value, f'Stale or missing {k}, expected {value}')
    label = edit.get('change')
    require(isinstance(label,str) and label.strip() and len(label)<=180 and label.isprintable(),
            'Give the proposal a short change description')
    require(edit.get('finish','linked') in ('native','linked'), 'Invalid finish mode')
    for k in ('job','tracks','choices','layers','noteEdits'):
        require(isinstance(edit.get(k,{}),dict), f'Expected an object for {k}')
    require(any(edit.get(k) for k in ('job','tracks','choices','layers','noteEdits','finish')),
            'Empty proposal')
    json.dumps(edit, allow_nan=False)


def _fields(obj, valid, location):
    require(isinstance(obj,dict), f'Expected an object for {location}')
    unknown = sorted(obj.keys()-valid)
    require(not unknown, f'Unknown or protected {location} settings: {unknown}')


def _number(value, lo, hi, name):
    require(type(value) in (float,int) and math.isfinite(value) and lo<=value<=hi,
            f'Invalid {name}, expected {lo} to {hi}')


def _replace_sound(track, sound):
    for field in INSTRUMENT:
        track.pop(field, None)
    if isinstance(track.get('automation'),dict):
        for field in ('params','cc','pressure'):
            track['automation'].pop(field,None)
    track.update(deepcopy(sound))


def _notes(track, edits, fields):
    notes = track.get('notes',[])
    require(isinstance(notes,list) and isinstance(edits,dict),'Use a notes array or indexed noteEdits')
    for key, patch in edits.items():
        require(re.fullmatch(r'0|[1-9][0-9]*',key) and int(key)<len(notes)
                and isinstance(patch,dict), 'Invalid note index or edit')
        notes[int(key)] = merge(notes[int(key)],patch)
    for note in notes:
        _fields(note,fields,'note')
        timing=note.keys() & {'beat','dur','time','length'}
        require('key' in note and timing in ({'beat','dur'},{'time','length'}),
                'Use beat and dur, or time and length')
        if not isinstance(note['key'],str):
            _number(note['key'],0,127,'key')
        if 'vel' in note:
            _number(note['vel'],0,127,'velocity')
        for field in ('dur','length'):
            if field in note:
                _number(note[field],1e-9,1e6,field)


def _groove(t):
    groove=t.get('groove',{})
    _fields(groove,{'swing','grid','lay','humanize'},'groove')
    _fields(groove.get('humanize',{}),{'time','vel','seed'},'humanize')


def _track(t, changes, edits, schema):
    _fields(changes, schema['track'].keys()-FIXED_TRACK, 'track')
    if 'plugin' in changes and changes['plugin']!=t['plugin']:
        _replace_sound(t,{})
    t = merge(t,changes)
    _groove(t)
    _fields(t.get('automation',{}),{'gain','rides','pan','params','cc','pitchbend','pressure'},'automation')
    for field in ('sends','params'):
        require(isinstance(t.get(field,{}),dict),f'Invalid {field}')
    require(not ('arp' in t and 'midiFx' in t),'Choose arp or midiFx')
    _number(t.get('pan',0),-1,1,'pan')
    _number(t.get('gain',0),-120,24,'gain')
    if 'warmup' in t:
        _number(t['warmup'],0,60,'warmup')
    plug = t.get('plugin')
    require(isinstance(plug,str) and plug, 'Track needs an instrument')
    for field, native in [('sampler','sampler'),('synth','synth'),('clips','audio'),
                          ('drum','drums'),('shepard','shepard')]:
        require(field not in t or plug=='builtin:'+native, f'{field} cannot control {plug}')
    if plug=='builtin:audio':
        require(isinstance(t.get('clips'),list) and t['clips'] and not edits, 'Expected audio clips')
        for clip in t['clips']:
            _fields(clip,schema['builtin'][plug].keys()|{'beats'},'clip')
        t['notes']=[]
    elif plug=='builtin:sampler':
        require(isinstance(t.get('sampler'),dict) and len(t['sampler'].keys() & SOURCES)==1,
                'A sampler needs one mapped source')
        _fields(t['sampler'],schema['builtin'][plug].keys()|{'patch','exs','effects'},'sampler')
    elif plug in ('builtin:synth','builtin:shepard'):
        field=plug.split(':')[1]
        _fields(t.get(field,{}),schema['builtin'][plug].keys(),field)
    _notes(t,edits,schema['note'].keys())
    return t


def resources(catalog):
    """Only the declared inventory, never an arbitrary path in a proposal."""
    # The scanner lists some banks as raw files too. A failed playback check
    # on the instrument must also disable its otherwise usable file entry.
    disabled = {row.get('path') for k in ('samples','files')
                for row in catalog.get(k,[]) if not _usable(row)}
    for key in ('files','samples','states'):
        for row in catalog.get(key,[]):
            if not _usable(row):
                continue
            path = row.get('path') if key!='states' else row['sound'].get('state')
            if path and path not in disabled:
                yield key, row.get('name') or Path(path).name, path


_FORMATS = {'sample': AUDIO, 'sfz': {'.sfz'}, 'multisample': {'.multisample','.sfz'},
            'soundfont': {'.sf2','.sf3'}, 'exs': {'.exs'},
            'dspreset': {'.dspreset','.dslibrary'}, 'patch': {'.patch'}}


def _local(value):
    require(isinstance(value,str) and not value.startswith(('//','\\\\')) and '\0' not in value,
            'Expected an absolute inventory file')
    path = Path(value)
    require(path.is_absolute() and path != path.parent and '..' not in path.parts
            and path.exists() and path.resolve()==path, 'Missing or linked resource')
    return path


def _names(p):
    return p.get('id'), p['name'], p['format']+':'+p['name']


def _preset(name):
    # Categories in preset names are slash-separated. Do not accept a path
    # to a local bundle, or a relative lookup from the render directory.
    require(isinstance(name,str) and name.strip() and name.isprintable() and not re.search(
            r'(^[/~]|\\|(^|/)\.{1,2}(/|$)|:|\.patch$)',name.strip(),re.I),
            'Use a preset name or registered state')


class Assets:
    def __init__(self, catalog, inputs, frozen):
        self.plugins = catalog.get('plugins',[])
        self.allowed = {p:k for k,_,p in resources(catalog)}
        self.listed = {r.get('path') for k in ('samples','files') for r in catalog.get(k,[])}
        self.banks = {r['path']:r.get('kind') for r in catalog.get('samples',[])
                      if r.get('path') and _usable(r)}
        self.states = {(r['sound']['plugin'],r['sound']['state']) for r in catalog.get('states',[])
                       if _usable(r)}
        self.denied = {r[k] for r in inputs['files'] for k in ('sha256','inputHash') if k in r}
        self.previous = frozen
        self.used = {}

    def pin(self, path):
        filename = str(path)
        if filename not in self.used:
            value = digest(path)
            require(value not in self.denied,'Source and references cannot be studio assets')
            require(value==self.previous.get(filename,value),'Changed native asset')
            self.used[filename] = value

    def file(self, value, kind='sample'):
        # Pinning records identity, not permission to reuse a binary as a
        # sample. The only unlisted resources we create are WAV and SFZ files.
        require(isinstance(value,str) and (
            self.allowed.get(value) in ('files','samples') or
            value in self.previous and value not in self.listed and value not in self.allowed
            and Path(value).suffix.lower() in AUDIO | {'.sfz'}), 'Unregistered studio asset')
        path = _local(value)
        if path.is_dir():
            bank = self.banks.get(value)
            require(kind in ('multisample','kit','patch','dspreset')
                    and (bank==kind or kind=='patch' and bank=='fxpatch'), 'Wrong library type')
            for item in _members(path):
                self.pin(item)
        else:
            require(path.is_file() and path.suffix.lower() in _FORMATS.get(kind,()),
                    f'Wrong file type for {kind}')
            self.pin(path)
            if path.suffix.lower()=='.sfz':
                for sample in _sfz_samples(path):
                    self.file(str(sample))

    def plugin(self, obj, effect=False):
        plug = obj.get('plugin')
        require(isinstance(plug,str) and plug,'Missing plugin name')
        if plug in BUILTINS:
            require(not effect and 'state' not in obj and
                    all(_usable(p) for p in self.plugins if p.get('id')==plug),
                    'Unavailable built-in instrument or unsupported state')
        else:
            matches = [p for p in self.plugins if p.get('format')!='builtin' and plug in _names(p)]
            require(len(matches)==1 and _usable(matches[0]),
                    'Use one unblocked plugin from the run inventory')
            p = matches[0]
            types = set(p.get('features',[])) & {'instrument','audio-effect','effect'}
            if types:
                require(bool(types & {'audio-effect','effect'}) if effect else 'instrument' in types,
                        'Plugin is not suitable for this slot')
            path = _local(p['bundle'])
            for item in _members(path,plugin=True):
                self.pin(item)
            if 'state' in obj:
                state = obj['state']
                if isinstance(state,dict):
                    _fields(state, {'file','format'}, 'state')
                    fmt = state.get('format','auto')
                    require(isinstance(fmt,str) and re.fullmatch(r'[\w-]+',fmt),'Invalid state format')
                    state = state.get('file')
                require(isinstance(state,str) and any((name,state) in self.states for name in _names(p)),
                        'Use a registered state for this plugin')
                path = _local(state)
                require(path.is_file(),'Missing plugin state')
                self.pin(path)
        if 'preset' in obj:
            _preset(obj['preset'])

    def effects(self, chain):
        require(isinstance(chain,list),'Invalid FX chain')
        for fx in chain:
            require(isinstance(fx,dict) and not fx.get('optional') and
                    not fx.keys() & {'fallback','fx','file'},
                    'Invalid or optional effect')
            if 'plugin' in fx:
                self.plugin(fx,effect=True)
            else:
                require('state' not in fx,'An effect state needs a plugin')
            if 'ir' in fx:
                self.file(fx['ir'])
            if 'patch' in fx:
                self.file(fx['patch'],'patch')
            if 'loopFx' in fx:
                self.effects(fx['loopFx'])
            if 'bands' in fx:
                require(isinstance(fx['bands'],list),'Invalid effect bands')
                for band in fx['bands']:
                    require(isinstance(band,dict),'Invalid band')
                    self.effects(band.get('fx',[]))

    def clip(self, clip):
        require(isinstance(clip,dict),'Expected an audio clip object')
        value = clip.get('file')
        if not isinstance(value,dict):
            self.file(value)
            return
        # A rendered clip resamples existing tracks. Its own effects still load assets.
        _fields(value,{'render','tracks','tail','fx'},'clip render')
        span = value.get('render')
        require(isinstance(span,list) and len(span)==2,'Expected beat range in clip render')
        for beat in span:
            _number(beat,0,1e6,'clip beat')
        require(span[0]<span[1],'Invalid clip range')
        _number(value.get('tail',0),0,60,'clip tail')
        names = value.get('tracks',[])
        require(isinstance(names,list) and all(isinstance(n,str) and n for n in names),
                'Invalid clip source tracks')
        self.effects(value.get('fx',[]))

    def channel(self, obj):
        require(isinstance(obj,dict) and 'fallback' not in obj,'Invalid channel')
        self.effects(obj.get('fx',[]))
        if 'plugin' not in obj:
            require('state' not in obj,'An instrument state needs a plugin')
            return
        self.plugin(obj)
        midi = obj.get('midiFx') or []
        require(isinstance(midi,list),'Expected a MIDI effect chain')
        for effect in [*midi,obj.get('arp',{})]:
            if isinstance(effect,str):
                _preset(effect)
            elif isinstance(effect,dict):
                for key in ('preset','patch'):
                    if key in effect:
                        _preset(effect[key])
        for clip in obj.get('clips',[]):
            self.clip(clip)
        sampler = obj.get('sampler',{})
        require(isinstance(sampler,dict),'Invalid sampler')
        for key in (*sorted(SOURCES),'map'):
            if key not in sampler:
                continue
            value = sampler[key]
            if key in ('map','kit') and isinstance(value,dict):
                for midi,item in value.items():
                    require(isinstance(midi,str) and re.fullmatch(r'[0-9]{1,3}',midi)
                            and int(midi)<=127,'Invalid kit key')
                    if isinstance(item,dict):
                        _fields(item,{'file','gain','pan','tune'},'drum map')
                        if key=='map' and 'file' not in item:
                            continue  # A gain/pan/tune override of an existing kit sample.
                        item = item.get('file')
                    self.file(item)
            else:
                self.file(value,key)


def compile_job(folder, wl, parent_path, bank, ids, edit):
    """Regenerate a complete, pinned job. Its parent may predate multiple mix passes."""
    from wavelength_tools import discover
    from studio_loop import assigned
    schema=discover(wl)
    _fields(edit.get('job',{}), schema['job'].keys()-FIXED_JOB, 'job')
    original = load(parent_path/'job.json')
    job = merge(original,edit.get('job',{}))
    _groove(job)
    require('tempo' in job and isinstance(job.get('timeSignature'),list)
            and len(job['timeSignature'])==2 and all(type(n) is int and n>0 for n in job['timeSignature']),
            'Keep tempo and a valid timeSignature')
    if 'warmup' in job:
        _number(job['warmup'],0,60,'warmup')
    if 'blockSize' in job:
        _number(job['blockSize'],1,16384,'blockSize')
    require(isinstance(job.get('master',{}),dict) and isinstance(job.get('buses',[]),list),
            'Expected a master object and a list of buses')
    _fields(job.get('master',{}),{'gain','fx','automation','loudness','loudnessGain'},'master')
    for bus in job.get('buses',[]):
        _fields(bus,{'name','gain','pan','panLaw','output','fx','stem','automation'},'bus')
        require(isinstance(bus.get('name'),str) and bus['name'].strip(),'Missing bus name')
    if 'loudness' in job.get('master',{}):
        job.pop('normalize',None)
    prev = load(parent_path/'choices.json')
    picks = prev['choices']
    tracks = {t['name']:t for t in job['tracks']}
    roles = prev.get('roles',{k:k for k in tracks})
    frozen = {k:v for p in picks.values() for k,v in p['assets'].items()}
    assets = Assets(load(folder/'inventory.json'),load(folder/'inputs.json'),frozen)
    for key, row in assigned(bank,ids).items():
        if row['id']!=picks[key]['id'] or key in edit.get('choices',{}):
            picks[key] = deepcopy(row)
            _replace_sound(tracks[key],row['sound'])
            tracks[key]['gain'] = row['gainDb']
            assets.previous.update(row['assets'])
    for name, source in edit.get('layers',{}).items():
        if source is None:
            require(name in tracks and name not in bank,'Only added layers can be removed')
            for table in (tracks,roles,picks):
                del table[name]
            continue
        require(isinstance(source,str) and source in bank and re.fullmatch('[a-z][a-z0-9-]{0,30}',name)
                and name not in tracks and not name.startswith('bttmonitor'), 'Invalid layer name or role')
        tracks[name] = dict(deepcopy(tracks[source]), name=name)
        roles[name] = roles[source]
        picks[name] = deepcopy(picks[source])
    require(len(tracks)<=64,'Too many layers')
    for section in ('tracks','noteEdits'):
        require(not edit.get(section,{}).keys()-tracks.keys(),f'Unknown track in {section}')
    job['tracks'] = []
    for key,t in tracks.items():
        delta = edit.get('tracks',{}).get(key,{})
        t = _track(t,delta,edit.get('noteEdits',{}).get(key,{}),schema)
        assets.channel(t)
        pick = picks[key]
        if {'plugin','state','preset'} & delta.keys() or SOURCES & (delta.get('sampler') or {}).keys():
            pick.update(name=t.get('preset') or t['plugin'],kind='native')
        pick.update(sound={k:t[k] for k in ('plugin','preset','state','sampler') if k in t},
                    gainDb=t.get('gain',0),fx=t.get('fx',[]))
        job['tracks'].append(t)
    for channel in [*job.get('buses',[]), job.get('master',{})]:
        require(isinstance(channel,dict) and not str(channel.get('name','')).lower().startswith('bttmonitor'),
                'Invalid or reserved bus')
        _fields(channel.get('automation',{}),{'gain','rides'},'bus or master automation')
        assets.channel(channel)
    require(job!=original or edit.get('finish'), 'Proposal would leave the native job unchanged')
    # The project owns the complete pin set, including inserts and shared returns.
    for pick in picks.values():
        pick['assets']={}
    next(iter(picks.values()))['assets']=assets.used
    return job, picks, roles


def verify_project(path):
    picks = load(path/'choices.json')['choices']
    verify_pins({k:v for item in picks.values() for k,v in item['assets'].items()})
