"""Regression fixtures for adaptive track counts. No external recordings."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import arrangement as ar
import common
from common import SR
import native_policy
import session
import studio_plan as studio
import studio_render
from test_adaptive_workflow import recording

WL=os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def note(time,key=69,dur=.25,velocity=.6):
    return dict(start=time,duration=dur,key=key,velocity=velocity)


def score(seconds=6,cut=None,**notes):
    sections=[dict(start=0,end=cut or seconds,holdout=False)]
    if cut:
        sections.append(dict(start=cut,end=seconds,holdout=True))
    return dict(bpm=120,beats_per_bar=4,origin=0.,sections=sections,
                notes={k:notes.get(k,[]) for k in common.ROLES})


def play(x,n,pan=(1.,1.),partial=0.):
    f=440*2**((n['key']-69)/12)
    a=round(SR*n['start'])
    v=x[a:a+round(SR*n['duration'])]
    angle=2*np.pi*f*np.arange(len(v))/SR
    v+=.2*n['velocity']*(np.sin(angle)+partial*np.sin(2*angle))[:,None]*pan


def stereo():
    x=np.zeros((5*SR,2))
    p=score(5)
    for i in range(8):
        for key,pan in [(69,[1.,.12]),(76,[.15,1.])]:
            ev=note(i*.5,key,.35)
            p['notes']['pad'].append(ev)
            play(x,ev,pan)
    ar.attach(x,p)
    return x,p


class Inference(unittest.TestCase):
    def test_unaccompanied_melody_from_stereo_audio(self):
        x=np.zeros((12*SR,2))
        for i in range(12):
            play(x,note(i+.035,67+[0,2,4,0][i%4],.85))
        p=ar.inspect(x,120,4)
        self.assertEqual(studio.roles(p),{'lead':'lead'})
        self.assertEqual(len(studio.parts(p)['lead']),12)

    def test_pitch_and_dynamics_alone_keep_one_part(self):
        x=np.zeros((6*SR,2))
        events=[note(i*.5,60+16*(i%2),velocity=.15 if i%2 else .85) for i in range(12)]
        for e in events:
            play(x,e)
        p=score(lead=events)
        ar.attach(x,p)
        self.assertEqual(studio.parts(p),{'lead':events})
        self.assertEqual(p['orchestration'],ar.arrange(x*.05,p))

    def test_rare_accents_and_block_chords_do_not_inflate_count(self):
        events=[note(i*.5,k,.1 if i<3 else .47) for i in range(11) for k in (57,60,65,69)]
        layout=ar.arrange(np.zeros((6*SR,2)),score(pad=events))
        self.assertEqual(list(layout['tracks']),['pad'])
        self.assertEqual(layout['tracks']['pad']['trainingAttacks'],11)
        self.assertEqual(layout['tracks']['pad']['indices'],list(range(44)))

    def test_dense_arrangement_is_disjoint_and_exhaustive(self):
        x=np.zeros((12*SR,2))
        p=score(12)
        for i in range(16):
            for k,key in [('lead',77),('bass',38),('pad',53)]:
                p['notes'][k].append(note(.72*i,key,.65 if i%2 else .11))
            p['notes']['drums'].extend([note(.72*i,36),note(.72*i+.26,38)])
            p['notes']['hats'].append(note(.72*i,46 if i%2 else 42))
        ar.attach(x,p)
        parts=studio.parts(p)
        self.assertEqual(len(parts),10)
        for role,events in studio.base_parts(p).items():
            owned=[n for k,r in studio.roles(p).items() if r==role for n in parts[k]]
            self.assertCountEqual(owned,events)
        self.assertEqual({e['key'] for e in parts['hats-open']},{46})
        self.assertEqual(ar.arrange(x,p),p['orchestration'])

    def test_three_recurrent_voices_within_one_role(self):
        x=np.zeros((12*SR,2))
        events=[]
        for i in range(18):
            e=note(i*.65,69,.6 if i%3==0 else .125)
            play(x,e,partial=.75 if i%3==1 else 0.)
            events.append(e)
        layout=ar.arrange(x,score(12,lead=events))
        self.assertEqual(len(layout['tracks']),3)
        self.assertCountEqual([r['indices'] for r in layout['tracks'].values()],
                              [list(range(j,18,3)) for j in range(3)])

    def test_same_pitch_different_spectra_and_no_level_dependence(self):
        x=np.zeros((6*SR,2))
        events=[note(i*.5,40,.38) for i in range(12)]
        for i,e in enumerate(events):
            play(x,e,partial=.7*(i%2))
        p=score(bass=events)
        layout=ar.arrange(x,p)
        self.assertEqual(ar.arrange(.08*x,p),layout)
        self.assertEqual({r['character'] for r in layout['tracks'].values()},{'sub','body'})
        self.assertEqual(layout['tracks']['bass-body']['indices'],list(range(1,12,2)))

    def test_open_hat_inferred_from_decay_at_same_key(self):
        x=np.zeros((6*SR,2))
        events=[note(i*.5,42,.14) for i in range(12)]
        t=np.arange(round(.14*SR))/SR
        for i in range(12):
            start=i*SR//2
            x[start:start+len(t)]=(.2*np.sin(2*np.pi*8300*t)*np.exp(-(9 if i%2 else 70)*t))[:,None]
        layout=ar.arrange(x,score(hats=events))
        self.assertEqual(layout['tracks']['hats-open']['indices'],list(range(1,12,2)))
        self.assertEqual(layout['tracks']['hats-open']['evidence'][0]['feature'],'tail')

    def test_simultaneous_spatial_separation_and_shared_mono_chord(self):
        x,p=stereo()
        self.assertEqual(studio.roles(p),{'pad':'pad','pad-right':'pad'})
        rows=p['orchestration']['tracks']
        self.assertLess(rows['pad']['pan'],-.45)
        self.assertGreater(rows['pad-right']['pan'],.45)
        self.assertEqual({e['key'] for e in studio.parts(p)['pad-right']},{76})
        self.assertEqual(len(ar.arrange(x.mean(axis=1,keepdims=True).repeat(2,axis=1),p)['tracks']),1)

    def test_holdout_changes_cannot_create_a_voice_or_move_a_threshold(self):
        x=np.zeros((8*SR,2))
        events=[note(i*.5,60,.1 if i%2 else .46) for i in range(16)]
        for i,e in enumerate(events):
            play(x,e,partial=.9 if i>=8 else 0.)
        p=score(8,4,lead=events)
        before=ar.arrange(x,p)
        self.assertEqual(len(before['tracks']),2)
        x[4*SR:]=0
        for e in events[8:]:
            e['duration']=.38
        after=ar.arrange(x,p)
        for k,v in before['tracks'].items():
            self.assertEqual(v['evidence'],after['tracks'][k]['evidence'])
            self.assertEqual(v['trainingAttacks'],4)
        for e in events[:8]:
            e['duration']=.1
        self.assertEqual(len(ar.arrange(x,p)['tracks']),1)

    def test_no_attack_can_straddle_a_reserved_boundary(self):
        p=score(8,4,lead=[note(3.995,60,.31),note(4.,67,.35)])
        rows=ar._attacks(p['notes']['lead'],'lead',np.zeros((8*SR,2)),p['sections'],120)
        self.assertEqual([(r['training'],r['ids']) for r in rows],[(True,[0]),(False,[1])])
        self.assertTrue(np.isnan(rows[0]['color']))

    def test_corrupt_layout_is_rejected(self):
        _,p=stereo()
        for ids in ([],[-1],[True],[2],[0,0],[8,2],[1,3,5,7,9,11,13,99]):
            bad=deepcopy(p)
            bad['orchestration']['tracks']['pad-right']['indices']=ids
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                studio.parts(bad)
        for name in ('../wrong','pad-../other','lead'):
            bad=deepcopy(p)
            rows=bad['orchestration']['tracks']
            rows[name]=rows.pop('pad-right')
            with self.assertRaises(ValueError):
                studio.parts(bad)

    def test_legacy_performance_keeps_original_map(self):
        p=score(lead=[note(.14)])
        self.assertEqual(studio.roles(p),{k:k for k in studio.ROLES})
        self.assertEqual(studio.base_parts(p),studio.parts(p))
        self.assertEqual(set(studio.parts(p)),set(studio.ROLES))


class Audition(unittest.TestCase):
    def test_two_and_three_overlapping_guides_reconstruct_and_isolate(self):
        x=np.zeros((SR,2))
        tracks={}
        for i,key in enumerate((69,76,80)):
            e=note(0,key,1.)
            play(x,e)
            tracks[str(i)]=studio.excerpt([e],0,1,120)
            if i:
                guides=studio._guides(x,'lead',tracks,120)
                np.testing.assert_allclose(sum(guides.values()),x,atol=1.e-12)
                for k,g in guides.items():
                    spectrum=abs(np.fft.rfft(g[:,0]))
                    powers=spectrum[[440,659,831][:i+1]]
                    self.assertGreater(powers[int(k)],8*max(np.delete(powers,int(k))))

    def test_windows_exclude_reserved_material_and_duplicate_frames(self):
        p=score(130,lead=[note(86)])
        p.update(bpm=124.,origin=.121,orchestration=dict(version=1,tracks=dict(
            lead=dict(role='lead',indices=[0]))))
        p['sections']=session.training_grid(p,130)
        windows=studio.windows(p,np.ones((130*SR,2),dtype='i1'))
        self.assertEqual(len(windows),1)
        self.assertFalse(p['sections'][windows[0]['section']-1]['holdout'])

    def test_generated_files_independent_and_cover_reserved_releases(self):
        x,p=stereo()
        x=np.pad(x,((0,3*SR),(0,0)))
        p['sections']=score(8,5)['sections']
        p['notes']['pad'].append(note(5.2,87,2.2))
        ar.attach(x,p)
        with TemporaryDirectory() as tmp:
            synth=studio.generated(tmp,p,x)
            self.assertEqual(set(synth),{'pad','pad-right'})
            for name,v in synth.items():
                path=Path(v['sound']['sampler']['sfz'])
                self.assertEqual(path.stem,name)
                for line in path.read_text().splitlines():
                    sample=line.split()[1].split('=')[1]
                    self.assertTrue(sample.startswith(name+'-'))
                    if 'pitch_keycenter=87 ' in line:
                        self.assertGreater(len(common.read(path.parent/sample)),2.2*SR)
            self.assertEqual(len(list((Path(tmp)/'generated/media').glob('*-087-*.wav'))),2)

    def test_long_layer_labels_and_extra_sidechain_triggers(self):
        roles={f'pad-hi-overtones-voice-{i}':'pad' for i in range(8)}
        roles.update({'kick':'kick','kick-dark':'kick','bass':'bass'})
        job=dict(tracks=[dict(name=k,notes=[note(0)],plugin='builtin:synth') for k in roles])
        patch=native_policy.suggest(job,dict(losses={'stereo':.9}),0,roles)
        self.assertLessEqual(len(patch['change']),180)
        patch=native_policy.suggest(job,dict(losses={'interplay':.9}),1,roles)
        self.assertEqual(patch['tracks']['bass']['fx'][0]['trigger'],'kick-dark')

    @unittest.skipUnless(WL,'Requires Wavelength')
    def test_opposed_pans_survive_host_render(self):
        x,p=stereo()
        picks={k:dict(sound=dict(plugin='builtin:synth',preset='PD Warm'),name='Warm',gainDb=-18.)
               for k in studio.roles(p)}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            stems=studio_render.render(root,x,p,WL,picks)
            job=common.load(root/'job.json')
            self.assertLess(job['tracks'][0]['pan'],0)
            self.assertGreater(job['tracks'][1]['pan'],0)
            np.testing.assert_allclose(sum(stems.values()),studio_render._wav(
                root/'render/mix.wav',len(x)),atol=1.e-12)
            self.assertLess(common.rms(stems['residual']),1.e-5*common.rms(stems['pad']))

    def test_preview_matches_staging_without_render_or_sound_bank(self):
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/'fixture.wav'
            common.write(src,recording())
            stream=StringIO()
            with redirect_stdout(stream):
                ar.main(['--source',str(src),'--bpm','120','--meter','4'])
            self.assertEqual(list(Path(tmp).iterdir()),[src])
            data=json.loads(stream.getvalue())
            self.assertEqual(data['trackCount'],7)
            folder=Path(tmp)/'run'
            folder.mkdir()
            common.dump(folder/'inventory.json',{})
            common.dump(folder/'inputs.json',dict(files=[dict(file='source.wav',sha256=common.write(
                folder/'source.wav',common.read(src)))]*3,orchestrationVersion=1,bpm=120,beats_per_bar=4))
            common.Status(folder,'synthetic').update('Test','Synthetic fixture')
            plan=session.transcribe(folder)
            self.assertEqual(data['tracks'],ar.summary(plan['orchestration']))
            self.assertFalse((folder/'Sounds').exists())
            self.assertFalse((folder/'passes').exists())
            self.assertEqual(data['tracks'],common.load(folder/'status.json')['plan']['tracks'])


if __name__=='__main__':
    unittest.main()
