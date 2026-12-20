"""Inventory this machine's studio without reading a song or choosing sounds."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from common import digest, dump, executable, load, require, utc
from studio_catalog import scan, studio_environment


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',type=Path,required=True,help='Private inventory directory')
    p.add_argument('--library',type=Path,action='append',default=[],help='Local sample root. Repeat for extra roots.')
    p.add_argument('--state',action='append',default=[],help='Trusted preset, e.g. vst3:Name=path.vstpreset')
    p.add_argument('--wavelength',type=Path)
    p.add_argument('--check-playback',action='store_true',help='Test supported entries with synthetic MIDI only')
    p.add_argument('--verify',action='store_true',help='Check the saved inventory and recorded paths without rendering')
    a=p.parse_args(argv)
    if a.verify and (a.library or a.state or a.check_playback):
        p.error('Use a fresh scan to change inventory settings')
    return a


def effects(wl,scratch,warnings):
    """Use the local engine's list, labeling these as documented, not playback-tested."""
    try:
        raw=subprocess.run([str(wl),'docs','effects'],env=studio_environment(scratch),
                           cwd=scratch,timeout=15,capture_output=True,check=True)
        body=raw.stdout.decode('utf8','replace').partition('## Built-in effects')[2].split('\n## ')[0]
        names=re.findall(r'^\|\s*\x60([\w-]+)\x60\s*\|',body,re.M)
        if names:
            return list(dict.fromkeys(names))
    except (OSError,subprocess.SubprocessError):
        pass
    warnings.append('Built-in effects could not be listed by this Wavelength build.')
    return []


def kit_maps(catalog,wl,scratch):
    """Capture each kit's real MIDI map without assuming standard drum assignments."""
    for row in catalog['samples']:
        if row['kind']!='kit' or not row.get('available'):
            continue
        try:
            result=subprocess.run([str(wl),'samples','--kit',row['path'],'--json'],
                                  env=studio_environment(scratch),cwd=scratch,
                                  timeout=20,capture_output=True,check=True)
            data=json.loads(result.stdout)
            require(isinstance(data.get('map'),list),'No key map returned')
            row['keyMap']=data['map']
        except (OSError,ValueError,subprocess.SubprocessError) as err:
            catalog['warnings'].append(f"Kit map unavailable for {row['name']}: {err}")


def probe_specs(catalog):
    """A neutral test per supported entry, independent of style, song or ranking."""
    for row in catalog['presets']:
        yield 'preset',row,dict(plugin='builtin:synth',preset=row['name'])
    for row in catalog['states']:
        yield 'state',row,row['sound']
    for row in catalog['samples']:
        kind=row['kind']
        if kind in ('kit','multisample','sfz') and row.get('path') and row.get('available',True):
            yield kind,row,dict(plugin='builtin:sampler',sampler={kind:row['path']})
    for row in catalog['plugins']:
        if row.get('id')=='builtin:drums':
            yield 'drums',row,dict(plugin='builtin:drums')


def check_playback(catalog,wl,scratch):
    """Test whether a short MIDI signal produces any non-silent output."""
    from studio_probe import audition
    specs=list(probe_specs(catalog))
    for start in range(0,len(specs),16):
        tracks=[]
        batch=specs[start:start+16]
        for i,(kind,row,sound) in enumerate(batch):
            keys=(36,38,42,46) if kind in ('kit','drums') else (36,48,60,72)
            notes=[dict(key=k,beat=j*.5,vel=.75,dur=.4) for j,k in enumerate(keys)]
            tracks.append(dict(name=f'check{i}',gain=-24,notes=notes,**sound))
        audio,failures,warnings=audition(wl,scratch,120,1.15,tracks)
        for track,(_,row,_) in zip(tracks,batch):
            k=track['name']
            result=dict(sounded=k in audio,keys=[n['key'] for n in track['notes']],
                        warnings=warnings.get(k,[]))
            if k not in audio:
                result['detail']=failures.get(k,'No audio for test notes')
            row['playback']=result


def safe(value):
    return str(value).replace('\n',' ').replace('\r',' ').replace('|',r'\|').replace('<','&lt;').replace('>','&gt;')


def report(folder,c):
    counts=c['counts']
    rows=[row for group in ('plugins','presets','samples','states') for row in c[group]]
    checks=[row for row in rows if 'playback' in row]
    ok=sum(r['playback']['sounded'] for r in checks)
    lines=['# Studio inventory','',f"**{counts['audio']:,} audio files** · {counts['sampleEntries']} library entries · "
           f"{len(c['presets'])} synth presets · {len(c['builtinEffects'])} documented effects",'',
           'This inventory has no song, instrument assignments, kit choice or mix settings.','']
    if checks:
        lines+=[f'**{ok} of {len(checks)} playback checks produced audio.** A check uses four synthetic MIDI notes. '
                'A silent result can mean the notes were outside the playable range. '
                'The check does not establish full keyboard coverage or sound quality.','']
    else:
        lines+=['Discovery only. Playback was not tested.','']
    lines+=['## Wavelength plug-ins','','| Name | Format | Version | Status |','|---|---|---|---|']
    for p in c['plugins']:
        status='Blocked' if p.get('blocked') else 'Listed'
        lines.append(f"| {safe(p['name'])} | {safe(p['format'])} | {safe(p.get('version',''))} | {status} |")
    lines+=['','## Sample libraries','']
    for root in c['roots']:
        lines.append('- '+safe(root))
    lines+=['','| Entry type | Listed | Produced audio | With warnings |','|---|---:|---:|---:|']
    def count(label,items):
        tested=[i['playback'] for i in items if 'playback' in i]
        worked=sum(i['sounded'] for i in tested)
        results=f"{worked} / {len(tested)}" if tested else 'Untested'
        lines.append(f"| {safe(label)} | {len(items)} | {results} | {sum(bool(i['warnings']) for i in tested) if tested else '—'} |")
    for kind in sorted(set(r['kind'] for r in c['samples'])):
        count(kind,[r for r in c['samples'] if r['kind']==kind])
    count('Synth presets',c['presets'])
    count('Saved plug-in states',c['states'])
    count('Built-in drums',[p for p in c['plugins'] if p.get('id')=='builtin:drums'])
    if any(row.get('keyMap') for row in c['samples']):
        lines+=['','The local catalog includes the filename and MIDI assignment for each mapped kit sample. '
                   'A kit can produce audio while missing individual drum keys.']
    for name,items in [('Kit folders',[r for r in c['samples'] if r['kind']=='kit']),
                       ('Saved plug-in states',c['states']),('Synth presets',c['presets'])]:
        if items:
            lines+=['',f"**{name}** · "+', '.join(safe(r['name']) for r in items)]
    if c['builtinEffects']:
        lines+=['','## Built-in effects','','Reported by the installed engine. Effect processing was not tested.',
                '',', '.join(c['builtinEffects'])]
    issues=list(dict.fromkeys(c['scanErrors']+c['warnings']))
    if issues or any(not r['playback']['sounded'] or r['playback']['warnings'] for r in checks):
        lines+=['','## Limitations and playback details','']
        lines+=['- '+safe(q) for q in issues]
        for r in checks:
            p=r['playback']
            if not p['sounded'] or p['warnings']:
                detail=p.get('detail','Audio with warnings')
                lines.append(f"- {safe(r['name'])} · {safe(detail)}"+" "+safe(' '.join(p['warnings'])[:180]))
    lines+=['','[Full local catalog](catalog.json) · Individual sample files are indexed by path. '
            'Keep this folder private. Rescan after changing plug-ins or libraries.']
    (folder/'Inventory.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def locations(c):
    for row in c['files']:
        yield Path(row['path'])
    for row in c['states']:
        yield Path(row['sound']['state'])
    for row in c['plugins']:
        if row.get('bundle') and row.get('format')!='builtin':
            yield Path(row['bundle'])
    for row in c['samples']:
        if row.get('available',True) and row.get('path'):
            yield Path(row['path'])


def verify(folder,wl=None):
    """Check the saved machine snapshot. A fresh scan is needed to discover additions."""
    folder=Path(folder)
    status=load(folder/'status.json')
    require(status.get('mode')=='inventory' and status['finished'],'Incomplete inventory')
    require(digest(folder/'catalog.json')==status['catalogHash'],'Inventory changed')
    c=load(folder/'catalog.json')
    require(digest(wl or c['engine'])==c['engineHash'],'Wavelength binary changed')
    for path in locations(c):
        require(path.exists(),f'Inventory path missing: {path}')
    print('Verified the catalog, Wavelength binary and listed local paths.')
    return c


def main(a):
    folder=a.out.resolve()
    if a.verify:
        return verify(folder,a.wavelength)
    require(not folder.exists() or not any(folder.iterdir()),'Choose an empty inventory directory')
    wl=executable('wavelength',a.wavelength)
    folder.mkdir(parents=True,exist_ok=True)
    status=dict(mode='inventory',finished=False,ready=False,started=utc(),passes=[])
    dump(folder/'status.json',status)
    try:
        with TemporaryDirectory(dir=folder) as root:
            scratch=Path(root)
            print('Indexing instruments, presets, effects and library files.',flush=True)
            c=scan(wl,a.library,a.state,scratch)
            kit_maps(c,wl,scratch)
            c.update(version=1,mode='inventory',engine=str(wl),engineHash=digest(wl),
                     builtinEffects=effects(wl,scratch,c['warnings']),ready=not c['scanErrors'])
            if a.check_playback:
                print('Checking playback with synthetic MIDI.',flush=True)
                check_playback(c,wl,scratch)
        dump(folder/'catalog.json',c)
        report(folder,c)
        status.update(finished=True,ready=c['ready'],catalogHash=digest(folder/'catalog.json'))
        dump(folder/'status.json',status)
        print(folder/'Inventory.md')
        return c
    except (Exception,KeyboardInterrupt) as exc:
        dump(folder/'status.json',dict(status,finished=False,ready=False,error=str(exc) or 'Interrupted'))
        raise


if __name__=='__main__':
    if not main(options())['ready']:
        raise SystemExit(2)
