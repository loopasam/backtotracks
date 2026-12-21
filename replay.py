"""Independently rebuild the selected audio from the staged inputs and saved decisions."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import argparse,tempfile
from common import *
from session import unstage,transcribe
from mix import native,master
from tuning import verify_history,propose,correct
from assessment import prefer,training_feedback
from grader import Grader

def replay_sounds(folder,wl,tmp,plan,source,pros,inputs,state):
    """Replay the frozen initial assignment and each accepted substitution from MIDI."""
    import studio_loop as loop
    from studio_plan import targets
    proof=load(folder/'selection.json')
    chosen=state['selected']
    winner=state['passes'][chosen-1]['sound']
    require(proof['selected']==chosen and proof['sound']==winner==load(folder/'sounds.json'),
            'Changed instrument winner')
    require(loop.hashes(folder/'Wavelength')==winner['projectHashes'],'Changed winning project')
    require(digest(folder/'master.wav')==proof['sha256'],'Modified master')
    goals=targets(pros,plan,inputs)
    require(goals==load(folder/'targets.json'),'Mix targets differ')
    g=Grader(source,plan,pros)
    catalog=load(folder/'inventory.json')
    bank=load(folder/'Sounds/options.json')
    chain=[]
    for row in state['passes']:
        if not row['accepted']:
            continue
        i=row['id']
        f=tmp/'passes'/str(i)
        original=folder/'passes'/str(i)
        cfg=load(original/'config.json')
        if cfg['kind']=='mix':
            out=loop.processed(x,g,goals,cfg['controls'])
        else:
            if 'finish' in cfg:
                from studio_controls import verify_project
                verify_project(original/'Wavelength')
                prior=state['passes'][cfg['parent']-1]['sound']
                raw=loop.controlled(folder,f/'Wavelength',wl,g,bank,prior,cfg)
            else:
                picks=loop.assigned(bank,cfg['ids'])
                raw=loop.capture(f/'Wavelength',wl,source,plan,picks,catalog)
            for name in ('job.json','Song.mid'):
                require(digest(f/'Wavelength'/name)==row['sound']['projectHashes'][name],
                        f'Pass {i} differs: '+name)
            mixes=[load(folder/'passes'/str(j)/'config.json')['controls'] for j in cfg['mixes']]
            out=loop.rebuild(raw,g,goals,mixes,cfg.get('finish')=='native')
        print_stems(f,out)
        _,x=verified(f)
        verified(original)
        require(digest(f/'Stems/manifest.json')==digest(original/'Stems/manifest.json'),
                f'Pass {i} differs')
        chain.append(i)
        print('Identical rendered audio and stems for pass',i,flush=True)
    require(chain[-1]==chosen and digest(f/'render.wav')==proof['sha256'],'Master differs')
    print('All decisions verified. Bit-identical master',proof['sha256'])
    return chain

def replay(folder,wl):
    folder=Path(folder).resolve()
    status=Status(folder).data
    require(status['finished'],'Selection not final')
    verify_history(folder,status)
    require(digest(wl)==load(folder/'native.json')['exe'],'Use the original Wavelength binary')
    source,pros,inputs=unstage(folder)
    adaptive='soundBank' in load(folder/'native.json')
    parent=None
    rows=None
    chain=[]
    decisions={}
    for r in ([] if adaptive else status['passes']):
        i=r['id']
        if parent:
            label,cfg=propose(training_feedback(rows),i,i-parent-1)
            conf=load(folder/'passes'/str(i)/'config.json')
            require(conf['controls']==cfg and conf['parent']==parent and conf['change']==label,'Policy mismatch')
            decisions[i]=cfg
        require(prefer(r['training'],rows)==r['accepted'],'Training decision mismatch')
        if r['accepted']:
            chain.append(i)
            rows=r['training']
            parent=i
    if not adaptive:
        require(parent==load(folder/'selection.json')['selected']==status['selected'],'Invalid winner')
    require(digest(folder/'master.wav')==load(folder/'selection.json')['sha256'],'Modified master')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for file in inputs['files']:
            dest=tmp/file['file']
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(folder/file['file'],dest)
        dump(tmp/'inputs.json',inputs)
        plan=transcribe(tmp)
        require(plan==load(folder/'plan.json'),'Transcription differs')
        if adaptive:
            return replay_sounds(folder,wl,tmp,plan,source,pros,inputs,status)
        native(tmp,wl)
        require(digest(tmp/'Wavelength/Song.mid')==digest(folder/'Wavelength/Song.mid'),'MIDI differs')
        goal=load(tmp/'targets.json')
        require(goal==load(folder/'targets.json'),'Mix targets differ')
        g=Grader(source,plan,pros)
        for i in chain:
            f=tmp/'passes'/str(i)
            if i!=1:
                cfg=decisions[i]
                x=correct(x,source,plan,goal,cfg,g._parts if cfg.get('roles') else None)
                print_stems(f,master(x,goal['targetLufs']))
            y,x=verified(f)
            original=folder/'passes'/str(i)
            require(digest(f/'Stems/manifest.json')==digest(original/'Stems/manifest.json'),f'Pass {i} differs')
            print('Identical rendered audio and stems for pass',i,flush=True)
        require(digest(f/'render.wav')==digest(folder/'master.wav'),'Master differs')
        print('All decisions verified. Bit-identical master',digest(f/'render.wav'))
        return chain

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    a.add_argument('--wavelength',type=Path)
    options=a.parse_args()
    replay(options.folder,executable('wavelength',options.wavelength))
