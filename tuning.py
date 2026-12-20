"""Feedback policy, pass journal, rollback, selection lock and validation."""
from common import *
from assessment import Session,training_feedback
from controllers import correct
from mix import master

GROUPS={
    'Low end':('bass','bassWeight','bassCharacter','interplay'),
    'Voicing':('harmony','melody','richness','fullness','density'),
    'Percussion':('drums','accents','attack','groove','transients'),
    'Dynamics':('articulation','energy','progression','tension','envelope','depth','stereo'),
    'Tone':('timbre','stemBalance','balance','instruments','bandWidth','arrangement')}
def propose(feedback,attempt,alternate=0):
    """Bounded search around the accepted parent. Rejections try a different axis."""
    errors=feedback['losses']
    def priority(axis):
        v=[errors.get(k,0.) for k in GROUPS[axis]]
        return float(.65*np.mean(v)+.35*max(v))
    order=sorted(GROUPS,key=priority,reverse=True)
    focus=order[alternate%len(order)]
    strict=bool(set(feedback['failed']) & {'toneRange','sustain','gain'})
    color=1.12 if strict else .94
    if attempt==2:
        return 'Instrument levels, room and pulse',dict(roles=.65,room=.9,eq=.94,color=color,
                  shape=.89,feel=.92,width=.90,restraint=1,partials=.80)
    if attempt==3:
        return 'Reconcile bass, harmony and percussion',dict(
                bass=min(1.,.48+priority('Low end')),voices=min(1.4,.62+priority('Voicing')),
                hits=min(.95,.35+priority('Percussion')),eq=.63,color=color,shape=.87,
                feel=.82,width=.66,restraint=1,partials=.55)
    rate=.84**max(0,attempt-4)
    cfg={'Low end':dict(bass=1.,roles=.23,hits=.23),
         'Voicing':dict(voices=1.25,partials=.8),
         'Percussion':dict(hits=.96,roles=.26),
         'Dynamics':dict(room=.53,feel=1.12,width=1.,roles=.18),
         'Tone':dict(partials=1.,eq=.93,roles=.43)}[focus]
    cfg={k:v*rate for k,v in cfg.items()}
    for k,v in dict(eq=.49*rate,shape=1.06,color=color,feel=.72,width=.57,restraint=1).items():
        cfg.setdefault(k,v)
    return focus+' refinement',cfg

def verify_history(folder,state):
    native=load(folder/'native.json')
    require(native['analysis']==digest(folder/'plan.json') and native['wav']==digest(folder/'passes/1/render.wav'),'Baseline changed')
    project=folder/'Wavelength'
    if 'soundBank' in native:
        import studio_loop
        project=studio_loop.project(folder,1)
        for file,h in native['soundBank'].items():
            require(h==digest(folder/file),'Sound bank changed: '+file)
        bank=load(folder/'Sounds/options.json')
    for file,h in native['assets'].items():
        require(h==digest(project/file),'Native project changed')
    winner=None
    for i,row in enumerate(state['passes'],1):
        f=folder/'passes'/str(i)
        require(i==row['id'] and row['parent']==winner and row==load(f/'record.json'),'Invalid pass journal')
        require(row['renderSha256']==digest(f/'render.wav') and row['training']==load(f/'training.json'),'Pass changed')
        if 'soundBank' in native:
            studio_loop.check_pass(folder,row,state['passes'][:i-1],bank,native)
        if row['accepted']:winner=i
    require(winner==state.get('selected'),'Incorrect parent')

def render(folder,i,s,parent,cfg):
    _,x=verified(folder/'passes'/str(parent))
    goals=load(folder/'targets.json')
    g=s.scorer
    out=correct(x,g.source,g.plan,goals,cfg,g._parts if cfg.get('roles') else None)
    print_stems(folder/'passes'/str(i),master(out,goals['targetLufs']))

def tune(folder,max_passes=7,workers=2,wl=None):
    folder=Path(folder).resolve()
    state=Status(folder).data
    require(not state['finished'],'Run already locked')
    verify_history(folder,state)
    native=load(folder/'native.json')
    adaptive='soundBank' in native
    if adaptive:
        import studio_loop
        wl=executable('wavelength',wl)
        require(digest(wl)==native['exe'],'Wavelength changed')
        bank=load(folder/'Sounds/options.json')
    require(max_passes>=max(1,len(state['passes'])),'Pass limit below current count')
    with Session(folder,workers) as s:
        status=s.live
        baseline=load(folder/'passes/1/config.json')['change'] if adaptive else 'New Wavelength take'
        parent=status.data.get('selected') or s.score(1,baseline)
        reason='Pass budget reached'
        for i in range(len(status.data['passes'])+1,max_passes+1):
            rows=load(folder/'passes'/str(parent)/'training.json')
            if all(row['targetsMet'] for row in rows):
                reason='All training targets met'
                break
            misses=i-parent-1
            if misses>=4:
                reason='Four consecutive proposals rejected'
                break
            fb=training_feedback(rows)
            if adaptive:
                name=studio_loop.render_pass(folder,wl,i,s,parent,fb,bank)
            else:
                name,cfg=propose(fb,i,misses)
                status.update('Correction',f'Pass {i} of {max_passes} · {name} from pass {parent}.')
                f=folder/'passes'/str(i)
                dump(f/'config.json',dict(parent=parent,change=name,controls=cfg,feedback=fb))
                render(folder,i,s,parent,cfg)
            parent=s.score(i,name,parent)
        proof=folder/'selection.json'
        selected=folder/'passes'/str(parent)
        h=digest(selected/'render.wav')
        winner=status.data['passes'][parent-1]
        locked=dict(sound=winner['sound']) if adaptive else {}
        if proof.exists():
            saved=load(proof)
            require(saved['sha256']==h and saved['selected']==parent and saved.get('sound')==winner.get('sound'),
                    'The validation choice cannot be changed')
        else:
            dump(proof,dict(selected=parent,sha256=h,stop=reason,locked=utc(),limit=max_passes,**locked))
        if adaptive:
            studio_loop.finalize(folder,winner)
        rows=s.validate(parent)
        verified(selected)
        shutil.copyfile(selected/'render.wav',folder/'master.wav')
        require(digest(folder/'master.wav')==h,'Export mismatch')
        report=load(selected/'score.json')
        status.update('Complete',f'{reason}. Pass {parent} exported. {sum(bool(r["targetsMet"]) for r in rows)} of {len(rows)} passages met all targets and gates.',
                      selected=parent,finished=True,master='master.wav',passed=bool(report['targetsMet'] and all(r['targetsMet'] for r in rows)))
        return parent
