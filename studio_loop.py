"""Per-run sound bank, immutable pass lineages and full-performance replacements."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import uuid

from common import (HERE, ROLES, Status, digest, dump, load, pcm, print_stems,
                    require, verified)
from controllers import correct
from mix import master
from session import unstage
from studio_assets import pins
from studio_catalog import studio_environment
from studio_policy import proposals
from studio_plan import targets


PROJECT_FILES=('job.json','Song.mid','choices.json')


def inventory(folder,wl,path):
    """Snapshot explicit machine inventory, or limit discovery to factory sounds."""
    if path is not None:
        from studio import verify
        catalog=verify(path,wl)
        require(catalog.get('ready') and catalog.get('mode')=='inventory','Incomplete studio inventory')
    else:
        with TemporaryDirectory(dir=folder) as tmp:
            result=subprocess.run([str(wl),'presets','builtin:synth','--json'],cwd=tmp,
                                  env=studio_environment(tmp),capture_output=True,timeout=45,check=True)
        data=json.loads(result.stdout)
        require(data['ok'],'Cannot inspect Wavelength presets')
        catalog=dict(mode='factory',presets=data['presets'],plugins=[],states=[],samples=[],files=[])
    dump(folder/'inventory.json',catalog)


def project(folder,index):
    return folder/'passes'/str(index)/'Wavelength'


def hashes(path):
    return {name:digest(path/name) for name in PROJECT_FILES}


def assigned(bank,ids):
    require(ids.keys()==bank.keys(),'Incomplete instrument assignment')
    result={}
    for k,cid in ids.items():
        matches=[r for r in bank[k] if r['id']==cid]
        require(len(matches)==1,'Unknown or ambiguous candidate for '+k)
        result[k]=matches[0]
    return result


def names(picks):
    return {k:v['name'] for k,v in picks.items()}


def verify_assets(picks,catalog):
    expected={key:h for row in picks.values() for key,h in row['assets'].items()}
    require(pins(picks,catalog)==expected,'A sound source has changed since its audition')


def capture(path,wl,source,plan,picks,catalog):
    from studio_render import render
    verify_assets(picks,catalog)
    if path.exists():
        # Preserve an interrupted attempt, never reuse its partial audio.
        path.rename(path.with_name('interrupted-'+uuid.uuid4().hex))
    return render(path,source,plan,wl,picks)


def initialize(folder,wl):
    """Pass one owns the initial choice. Inventory is never mutated."""
    from studio_auditions import propose_sounds
    source,pros,manifest=unstage(folder)
    plan=load(folder/'plan.json')
    require(plan['analyzerHash']==digest(HERE/'analysis.py'),'Transcription code changed')
    require(manifest['inventoryHash']==digest(folder/'inventory.json'),'Inventory changed')
    catalog=load(folder/'inventory.json')
    live=Status(folder)
    live.update('Sound design','Pass 1 · measuring the mix references and auditioning sounds.')
    goals=targets(pros,plan,manifest)
    del pros
    dump(folder/'targets.json',goals)
    sounds=folder/'Sounds'
    if sounds.exists():
        sounds.rename(sounds.with_name('interrupted-'+uuid.uuid4().hex))
    sounds.mkdir()
    with TemporaryDirectory(dir=folder) as tmp:
        initial=propose_sounds(sounds,wl,source,plan,catalog,goals,Path(tmp),live)
    dump(sounds/'initial.json',initial)
    require(initial['ready'],'No safe initial sound assignment. '+' '.join(initial['issues']))
    ids={k:v['id'] for k,v in initial['roles'].items()}
    bank=load(sounds/'options.json')
    picks=assigned(bank,ids)
    live.update('Render','Pass 1 · rendering the first instrument and drum choices.',instruments=names(picks))
    path=project(folder,1)
    x=capture(path,wl,source,plan,picks,catalog)
    print_stems(path.parent,master(x,goals['targetLufs']))
    cfg=dict(kind='initial',parent=None,change='Initial instrument and kit selection',
             ids=ids,project=1,mixes=[],controls={},skipped=[])
    dump(path.parent/'config.json',cfg)
    locked=['inventory.json','inputs.json','targets.json','Sounds/options.json','Sounds/initial.json',
            'Sounds/auditions.json','Sounds/bank.json','Sounds/pairs.json','Sounds/effects.json']
    dump(folder/'native.json',dict(assets=hashes(path),analysis=digest(folder/'plan.json'),
        wav=digest(path.parent/'render.wav'),exe=digest(wl),
        soundBank={f:digest(folder/f) for f in locked},initial=ids))
    live.update('Baseline','Initial take ready for grading.')


def proposal(i,rows,feedback,bank,skipped=()):
    """Pure decision over qualified sounds and training evidence of the accepted parent."""
    from tuning import propose
    parent=next(r for r in reversed(rows) if r['accepted'])
    prior=parent['sound']
    history=[ids for r in rows for ids in [*r['sound']['skipped'],r['sound']['ids']]]
    skipped=list(skipped)
    base=dict(parent=parent['id'],feedback=feedback,skipped=skipped)
    # Alternate sound trials with DSP. Keep the existing correction schedule on its own clock.
    if i%2==0:
        changes=proposals(feedback,prior['ids'],bank,history+skipped)
        if changes and len(skipped)<3:
            delta=changes[0]
            ids={**prior['ids'],**delta}
            before=assigned(bank,prior['ids'])
            after=assigned(bank,ids)
            label='Replace kit' if len(delta)>1 else 'Replace '+next(iter(delta))
            label+=' · '+', '.join(f"{k}: {before[k]['name']} → {after[k]['name']}" for k in delta)
            return dict(**base,kind='replacement',change=label,ids=ids,project=i,
                        mixes=prior['mixes'],controls={})
    corrections=[r for r in rows if r['sound']['kind']=='mix']
    misses=sum(r['id']>parent['id'] for r in corrections)
    change,controls=propose(feedback,len(corrections)+2,misses)
    return dict(**base,kind='mix',change=change,ids=prior['ids'],project=prior['project'],
                mixes=[*prior['mixes'],i],controls=controls)


def rounded(parts):
    """Same intermediate PCM24 and residual arithmetic as common.print_stems."""
    y=pcm(sum(parts.values()))
    stems={k:pcm(parts[k]) for k in ROLES}
    stems['residual']=y-sum(stems.values())
    return stems


def processed(parts,g,goals,controls):
    result=correct(parts,g.source,g.plan,goals,controls,g._parts if controls.get('roles') else None)
    return master(result,goals['targetLufs'])


def rebuild(raw,g,goals,chain):
    """Reapply only the accepted DSP history to the new native performance."""
    out=master(raw,goals['targetLufs'])
    for cfg in chain:
        out=processed(rounded(out),g,goals,cfg)
    return out


def render_pass(folder,wl,i,session,parent,feedback,bank):
    g=session.scorer
    status=session.live
    goals=load(folder/'targets.json')
    f=folder/'passes'/str(i)
    skipped=[]
    while True:
        cfg=proposal(i,status.data['passes'],feedback,bank,skipped)
        require(cfg['parent']==parent,'Wrong studio parent')
        status.update('Replacement' if cfg['kind']=='replacement' else 'Correction',
                      f"Pass {i} from pass {parent} · {cfg['change']}")
        if cfg['kind']=='mix':
            _,x=verified(folder/'passes'/str(parent))
            out=processed(x,g,goals,cfg['controls'])
        else:
            picks=assigned(bank,cfg['ids'])
            try:
                raw=capture(project(folder,i),wl,g.source,g.plan,picks,load(folder/'inventory.json'))
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                # A broken asset cannot become an accepted assignment or consume a scored pass.
                skipped.append(cfg['ids'])
                dump(f/f'unavailable-{len(skipped)}.json',dict(ids=cfg['ids'],error=str(exc)))
                status.update('Unavailable','Sound trial could not render. Keeping the accepted parent.')
                continue
            chain=[load(folder/'passes'/str(j)/'config.json')['controls'] for j in cfg['mixes']]
            out=rebuild(raw,g,goals,chain)
        print_stems(f,out)
        dump(f/'config.json',cfg)
        return cfg['change']


def journal(folder,i):
    cfgpath=folder/'passes'/str(i)/'config.json'
    cfg=load(cfgpath)
    bank=load(folder/'Sounds/options.json')
    return dict(**{k:cfg[k] for k in ('ids','kind','project','mixes','skipped')},
                names=names(assigned(bank,cfg['ids'])),configHash=digest(cfgpath),
                projectHashes=hashes(project(folder,cfg['project'])))


def check_pass(folder,row,previous,bank,native):
    from assessment import prefer,training_feedback
    i=row['id']
    cfg=load(folder/'passes'/str(i)/'config.json')
    require(cfg['parent']==row['parent'] and cfg['change']==row['change'],'Sound pass metadata mismatch')
    if i==1:
        require(cfg['ids']==native['initial'] and cfg['project']==1 and cfg['kind']=='initial'
                and not cfg['mixes'] and not cfg['skipped'] and row['accepted'],'Invalid initial assignment')
    else:
        prior=next(r for r in reversed(previous) if r['accepted'])
        fb=training_feedback(prior['training'])
        skipped=[]
        for ids in cfg['skipped']:
            expected=proposal(i,previous,fb,bank,skipped)
            require(expected['kind']=='replacement' and ids==expected['ids'],'Incorrect skipped assignment')
            skipped.append(ids)
        require(cfg==proposal(i,previous,fb,bank,skipped),'Sound policy mismatch')
        require(prefer(row['training'],prior['training'])==row['accepted'],'Incorrect training decision')
    require(row['sound']==journal(folder,i),'Sound journal or native assets changed')


def finalize(folder,row):
    """Expose the selected editable project, even when the latest proposal was rejected."""
    meta=row['sound']
    picks=assigned(load(folder/'Sounds/options.json'),meta['ids'])
    verify_assets(picks,load(folder/'inventory.json'))
    src=project(folder,meta['project'])
    require(hashes(src)==meta['projectHashes'],'Selected project changed')
    dest=folder/'Wavelength'
    dest.mkdir(exist_ok=True)
    for name in PROJECT_FILES:
        shutil.copyfile(src/name,dest/name)
    require(hashes(dest)==meta['projectHashes'],'Selected project copy mismatch')
    dump(folder/'sounds.json',meta)
