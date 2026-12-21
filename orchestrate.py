"""Inspect a stepped production run or score one proposal against its accepted parent."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from contextlib import contextmanager, redirect_stdout
import json
from pathlib import Path
import subprocess
import sys

from common import Status, TARGETS, digest, executable, load, require
from assessment import training_feedback
from studio_controls import compile_job, resources
from studio_loop import native_config, project
from tuning import stop_reason, tune, verify_history


@contextmanager
def writer(folder):
    """Protect a run across concurrent CLI calls. OS locks release on interruption."""
    with (folder/'.writer.lock').open('a+b') as handle:
        try:
            if os.name=='nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('Another process is updating this run') from exc
        yield


def snapshot(folder):
    state=Status(folder).data
    require(state.get('passes') and (folder/'native.json').is_file(),
            'Start a baseline with reproduce.py --step')
    verify_history(folder,state)
    limit=load(folder/'inputs.json').get('passLimit')
    require(limit and 'soundBank' in load(folder/'native.json'),'Expected an adaptive --step run')
    winner=state['passes'][state['selected']-1]
    current=project(folder,winner['sound']['project'])
    return state,limit,winner,current


def describe(folder):
    """The model gets training evidence only. Validation cannot inform another proposal."""
    state,limit,winner,current=snapshot(folder)
    rows=state['passes']
    locked=state['finished'] or (folder/'selection.json').exists()
    reason='Selection locked' if locked else stop_reason(rows,limit)
    job=load(current/'job.json')
    tracks={t['name']:dict({k:v for k,v in t.items() if k!='notes'},
                          noteCount=len(t.get('notes',[]))) for t in job['tracks']}
    targets=load(folder/'targets.json')
    bank=load(folder/'Sounds/options.json')
    options={k:[{s:r[s] for s in ('id','name','kind','loss') if s in r} for r in opts]
             for k,opts in bank.items()}
    history=[dict(number=r['id'],parent=r['parent'],accepted=r['accepted'],
                  change=r['change'],loss=r['trainingLoss'],kind=r['sound']['kind']) for r in rows]
    selected=load(current/'choices.json')
    capture=selected['capture']
    layout=load(folder/'plan.json').get('orchestration',{}).get('tracks',{})
    routing=selected.get('roles',{k:k for k in tracks})
    result=dict(finished=state['finished'],stop=reason,budget=limit,selected=winner['id'],
                next=None if reason else {'pass':len(rows)+1,'parent':winner['id']},
                history=history,targets=TARGETS,training=training_feedback(winner['training']),
                passages=[dict(start=s['start'],end=s['end'],failed=[g for g in s['gates'] if not g['passed']])
                          for s in winner['training']],
                referenceTargets={k:v for k,v in targets.items() if k not in ('reserved','referenceFiles','scores')},
                job={k:v for k,v in job.items() if k!='tracks'},tracks=tracks,choices=options,
                trackCount=len(tracks),roles=routing,
                orchestration={name:{k:v for k,v in row.items() if k!='indices'}
                               for name,row in layout.items() if name in tracks},
                assigned=winner['sound']['ids'],finish=winner['sound'].get('finish','linked'),
                mixPasses=winner['sound']['mixes'],warnings=capture['warnings'],
                midiOmissions=capture.get('midiOmissions',[]))
    if state['finished']:
        result.update(passed=state['passed'],lockedBecause=load(folder/'selection.json')['stop'])
    return result


def evidence(folder,metric):
    _,_,winner,_=snapshot(folder)
    sections=load(folder/'plan.json')['sections']
    train={s['start'] for s in winner['training']}
    results=[]
    for j,section in enumerate(sections,1):
        if section['start'] not in train or section['holdout']:
            continue
        data=load(folder/'passes'/str(winner['id'])/f'section-{j}.json')
        require(metric in data.get('evidence',{}),'Unknown or unavailable training measure')
        results.append(dict(start=section['start'],end=section['end'],metric=metric,
                            score=data['scores'].get(metric),evidence=data['evidence'][metric]))
    return results


def request(folder,wl,*,edit=None,preview=False,finish=False,workers=2):
    with writer(folder):
        state,limit,winner,current=snapshot(folder)
        require(not state['finished'] and not (folder/'selection.json').exists(),'Selection is locked')
        require(digest(wl)==load(folder/'native.json')['exe'],'Wavelength changed')
        rows=state['passes']
        if not finish:
            reason=stop_reason(rows,limit)
            require(not reason,reason or '')
        if edit is not None:
            bank=load(folder/'Sounds/options.json')
            cfg=native_config(len(rows)+1,rows,training_feedback(winner['training']),bank,edit)
            if preview:
                job,_,roles=compile_job(folder,wl,current,bank,cfg['ids'],edit)
                return dict(rendered=False,job=job,roles=roles,finish=cfg['finish'],mixPasses=cfg['mixes'])
        require(not preview,'Missing proposal')
        try:
            tune(folder,limit,workers,wl,step=True,edit=edit,finish=finish)
        except (Exception,KeyboardInterrupt) as exc:
            Status(folder).update('Paused',str(exc) or 'Interrupted')
            raise
        return describe(folder)


def read_edit(path):
    def unique(pairs):
        require(len(pairs)==len(dict(pairs)),'Duplicate JSON field')
        return dict(pairs)
    data=json.loads(path.read_text('utf-8-sig'),object_pairs_hook=unique)
    require(isinstance(data,dict),'Expected a JSON object')
    return data


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.add_argument('run',type=Path)
    a.add_argument('--wavelength',type=Path)
    a.add_argument('--workers',type=int,choices=range(1,5),default=2)
    opt=a.add_mutually_exclusive_group()
    opt.add_argument('--preview',type=Path,help='Compile proposal JSON without rendering or grading')
    opt.add_argument('--trial',type=Path,help='Commit one scored trial from proposal JSON')
    opt.add_argument('--auto',action='store_true',help='Run one automatic pass')
    opt.add_argument('--finish',action='store_true',help='Freeze the winner, validate and print the master')
    opt.add_argument('--evidence',help='Training evidence for a metric, e.g. bassWeight')
    opt.add_argument('--job',action='store_true',help='Read accepted Wavelength job with all notes')
    opt.add_argument('--find',help='Search the approved inventory for a name')
    args=a.parse_args(argv)
    folder=args.run.resolve(strict=True)
    if args.job:
        return load(snapshot(folder)[3]/'job.json')
    if args.evidence:
        return evidence(folder,args.evidence)
    if args.find is not None:
        snapshot(folder)
        return [dict(kind=k,name=n,path=p) for k,n,p in resources(load(folder/'inventory.json'))
                if args.find.casefold() in n.casefold()]
    if args.trial or args.preview or args.auto or args.finish:
        edit=read_edit(args.trial or args.preview) if args.trial or args.preview else None
        return request(folder,executable('wavelength',args.wavelength),edit=edit,preview=bool(args.preview),
                       finish=args.finish,workers=args.workers)
    return describe(folder)


if __name__=='__main__':
    try:
        with redirect_stdout(sys.stderr):
            response=main()
        print(json.dumps(response,allow_nan=False,indent=2))
    except (OSError,RuntimeError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        raise SystemExit(1)
