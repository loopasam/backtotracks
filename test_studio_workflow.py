"""Tests for a private setup, instrument coverage and the boundary with production."""
import io
import runpy
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

import reproduce
import studio as inventory
import studio_auditions as studio
import studio_plan as plan
from studio_report import observations
from common import SR, TARGETS, Status, digest, dump, load


def event(t, key=60, length=.2):
    return dict(start=t, key=key, duration=length, velocity=.8)


def fixture():
    notes=dict(lead=[event(.2),event(2.2),event(4.2),event(6.2)],
               bass=[event(.1,44),event(2.1,48)],pad=[],hats=[event(6.1,42)],
               drums=[event(.2,36),event(.7,38),event(4.5,38)])
    return dict(notes=notes,bpm=120,beats_per_bar=4,
                sections=[dict(start=2*i,end=2*i+2,holdout=i==2) for i in range(4)])


class Passages(unittest.TestCase):
    def test_reference_flags_require_consistent_difference(self):
        def q(w,b):
            return dict(context=dict(widthDb=w),profile=dict(lowRatioDb=b))
        g=dict(widthDb=[-14,-11],bass=[2,4])
        flags=observations([q(-16,3),q(-15,2)],g)
        self.assertEqual(len(flags),1)
        self.assertIn('below',flags[0])
        self.assertEqual(observations([q(-16,3),q(-13,6)],g),[])
        self.assertIn('above',observations([q(-13,6),q(-13,7)],g)[0])

    def test_reserved_audio_cannot_change_window_choice(self):
        score=fixture()
        x=np.ones((8*SR,2))*.1
        a=plan.windows(score,x)
        x[4*SR:6*SR]=.98
        self.assertEqual(a,plan.windows(score,x))
        self.assertEqual([w['section'] for w in a],[1,4])
        self.assertTrue(all(w['seconds']<=8 for w in a))
        self.assertEqual(a[0]['counts']['snare'],1)
        self.assertEqual(a[0]['counts']['kick'],1)

    def test_reserved_only_and_silent_rejected(self):
        p=fixture()
        with self.assertRaisesRegex(ValueError,'non-reserved'):
            plan.windows(p,np.zeros((8*SR,2)))
        p['sections']=p['sections'][2:3]
        with self.assertRaisesRegex(ValueError,'non-reserved'):
            plan.windows(p,np.ones((8*SR,2)))

    def test_single_sustained_attack(self):
        p=fixture()
        p['sections']=[dict(start=0,end=4,holdout=False)]
        p['notes']={k:[] for k in p['notes']}
        p['notes']['lead']=[event(.02,length=4)]
        w,=plan.windows(p,np.ones((4*SR,2)))
        self.assertEqual(w['start'],0)
        self.assertLess(w['end'],4)
        self.assertEqual(w['counts']['lead'],1)

    def test_excerpts_clip_releases_and_exclude_edges(self):
        events=[event(1,length=2),event(2.5,length=3),event(3),event(2.9999)]
        self.assertEqual(plan.excerpt(events,2,3,120),[dict(beat=1.,dur=1.,key=60,vel=.8)])

    def test_unused_and_unobserved_roles_are_distinct(self):
        p=fixture()
        part=plan.parts(p)
        notes={k:plan.excerpt(v,0,2,120) for k,v in part.items()}
        c=dict(notes=notes,reference={k:np.ones((500,2)) for k in part})
        needs=plan.requirements(p,[c])
        self.assertNotIn('pad',needs)
        self.assertEqual(needs['hats']['auditionEvents'],0)
        self.assertEqual(needs['bass']['requiredKeys'],[44,48])
        self.assertEqual(needs['bass']['auditionRange'],[44,44])

    def test_kit_covers_standard_articulations(self):
        p=fixture()
        p['notes']={k:[] for k in p['notes']}
        p['notes']['hats']=[event(.2,42),event(4.4,44)]
        with TemporaryDirectory() as tmp, patch.object(plan.instruments,'_pick_drum',return_value=({'name':'test'},None,None)), \
                patch.object(plan.instruments,'_drum',return_value=np.ones(480)*.01), \
                patch.object(plan.instruments,'_pcm24'):
            hats=plan.generated(tmp,p,np.ones((8*SR,2)))['hats']
        self.assertEqual(set(hats['sound']['sampler']['kit']),{'42','44','46'})

    def test_real_reference_measurements_respond_to_mix(self):
        t=np.arange(2*SR)/SR
        def mix(low,side):
            x=.04*np.sin(2*np.pi*t*180)+low*np.sin(2*np.pi*t*65)
            y=side*np.sin(2*np.pi*t*440)
            return np.column_stack([x+y,x-y])
        refs=[mix(.01,.001),mix(.04,.01),mix(.08,.04)]
        m=dict(files=[dict(name=n) for n in ('input','a','b','c')])
        g=plan.targets(refs,fixture(),m)
        self.assertEqual(g['reserved'],[3])
        self.assertEqual(g['referenceFiles'],['a','b','c'])
        self.assertEqual(g['scores'],TARGETS)
        self.assertGreater(g['bass'][2]-g['bass'][0],14)
        self.assertGreater(g['widthDb'][2]-g['widthDb'][0],10)


class SetupOnly(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name).resolve()
        self.args=['--out',str(self.folder)]

    def test_cli_exits_after_setup(self):
        for ready in (True,False):
            with patch.object(sys,'argv',['reproduce.py','--setup-only',*self.args]), \
                    patch.object(inventory,'main',return_value=dict(ready=ready)) as run, \
                    patch('mix.native',side_effect=AssertionError('production reached')), \
                    self.assertRaises(SystemExit) as err:
                runpy.run_module('reproduce',run_name='__main__')
            self.assertEqual(err.exception.code,0 if ready else 2)
            self.assertEqual(run.call_count,1)

    def test_rejects_pass_controls_invalid_inputs_and_verify_overrides(self):
        with redirect_stderr(io.StringIO()):
            for args in (self.args+['--max-passes','1'],self.args+['--resume'],
                         self.args+['--verify','--check-playback'], self.args+['--source','a'],
                         self.args+['--references','a','b'], self.args+['--verify','--library','x'],
                         self.args+['--meter','0'],self.args+['--bpm','nan']):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    inventory.options(args)

    def test_setup_never_resumes_as_production(self):
        dump(self.folder/'inputs.json',{})
        for finished in (False,True):
            dump(self.folder/'status.json',dict(mode='setup-only',finished=finished))
            with self.assertRaisesRegex(ValueError,'Setup directories'):
                reproduce.main(reproduce.options(['--out',str(self.folder),'--resume']))

    def test_refuses_to_overwrite(self):
        dump(self.folder/'marker.json',{})
        with self.assertRaisesRegex(ValueError,'empty inventory'):
            inventory.main(inventory.options(self.args))
        self.assertEqual(load(self.folder/'marker.json'),{})

    def test_failure_preserves_setup_status_without_pass(self):
        with patch.object(inventory,'scan',side_effect=ValueError('bad input')), \
                patch.object(inventory,'executable',return_value='placeholder'), \
                self.assertRaisesRegex(ValueError,'bad input'):
            inventory.main(inventory.options(self.args))
        s=Status(self.folder).data
        self.assertEqual((s['mode'],s['error'],s['passes'],s['ready']),
                         ('inventory','bad input',[],False))

    def test_silent_strong_key_is_detected_separately(self):
        def test_keys(wl,path,bpm,duration,tracks):
            audio={t['name']:np.ones((200,2)) for t in tracks}
            audio['lead_67_85']*=0
            return audio,{},{}
        picks=dict(lead=dict(sound=dict(plugin='builtin:synth')))
        with patch.object(studio,'audition',side_effect=test_keys):
            c=studio.key_checks(None,self.folder,picks,dict(lead=dict(requiredKeys=[60,67])))
        self.assertEqual(c['lead']['tested'],4)
        self.assertEqual(set(c['lead']['failed']),{'lead_67_85'})

    def test_duck_routing_requires_trigger_and_keeps_original_settings(self):
        bass=dict(sound=dict(plugin='builtin:synth'),fx=[dict(type='duck',trigger='kick')],gainDb=-8)
        kick=dict(sound=dict(plugin='builtin:drums'),fx=[],gainDb=-5)
        rows=dict(bass=bass,kick=kick)
        t=studio.build_tracks(rows,dict(bass=[event(0)]))
        self.assertEqual(len(t),1)
        self.assertEqual(t[0]['fx'],[])
        t=studio.build_tracks(rows,dict(bass=[event(0)],kick=[event(0,36)]))
        self.assertEqual(t[0]['fx'][0]['trigger'],'kick')
        self.assertEqual(t[0]['gain'],-8)


class SavedSetup(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        f=self.folder=Path(tmp.name).resolve()
        self.bank=f/'bank'
        self.bank.mkdir()
        (self.bank/'note.wav').write_bytes(b'first')
        (f/'engine').write_bytes(b'engine')
        (f/'input.wav').write_bytes(b'input')
        dump(f/'inputs.json',dict(files=[dict(file='input.wav',sha256=digest(f/'input.wav'))]))
        for name in ('catalog','plan','auditions','bank','effects','pairs'):
            dump(f/(name+'.json'),{})
        sound=dict(plugin='builtin:sampler',sampler=dict(multisample=str(self.bank)))
        cfg=self.cfg=dict(mode='setup-only',version=1,ready=True,tempo=126,beatsPerBar=3,
            masterTrimDb=-4,engine=str(f/'engine'),engineHash=digest(f/'engine'),
            roles={'lead':dict(sound=sound,fx=[],gainDb=-6)},targets=dict(scores=TARGETS))
        dump(f/'studio.json',cfg)
        dump(f/'studio-template.json',studio.template(cfg))
        dump(f/'targets.json',cfg['targets'])
        studio.lock(f,cfg,{})

    def test_template_carries_settings_without_performance(self):
        cfg=studio.load_studio(self.folder)
        t=studio.template(cfg)
        self.assertEqual((t['timeSignature'],t['master']['gain']),([3,4],-4))
        self.assertEqual(t['tracks'][0]['notes'],[])
        self.assertEqual(t['tracks'][0]['gain'],-6)

    def test_handoff_creates_data_only_and_rejects_unknown_parts(self):
        n=dict(beat=0,dur=.25,vel=.85,key=60)
        job=studio.make_job(self.folder,dict(lead=[n]))
        self.assertEqual(job['tracks'][0]['notes'],[n])
        self.assertEqual(job['master'],dict(gain=-4))
        self.assertEqual(load(self.folder/'studio-template.json')['tracks'][0]['notes'],[])
        for notes in (dict(lead=[]),dict(unknown=[n])):
            with self.assertRaises(ValueError):
                studio.make_job(self.folder,notes)
        (self.bank/'note.wav').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'assets changed'):
            studio.make_job(self.folder,dict(lead=[n]))

    def test_bank_additions_and_edits(self):
        file=self.bank/'extra.wav'
        file.write_bytes(b'new')
        with self.assertRaisesRegex(ValueError,'assets changed'):
            studio.load_studio(self.folder)
        file.unlink()
        (self.bank/'note.wav').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'assets changed'):
            studio.load_studio(self.folder)

    def test_truncated_lock(self):
        path=self.folder/'studio.lock.json'
        lock=load(path)
        dump(path,dict(lock,assets={}))
        with self.assertRaisesRegex(ValueError,'assets changed'):
            studio.load_studio(self.folder)
        del lock['files']['studio-template.json']
        dump(path,lock)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            studio.load_studio(self.folder)

    def test_changed_engine_inputs_and_settings(self):
        for file in ('engine','input.wav','studio-template.json','targets.json','pairs.json','plan.json'):
            p=self.folder/file
            value=p.read_bytes()
            p.write_bytes(b'changed')
            with self.subTest(file=file), self.assertRaises(ValueError):
                studio.load_studio(self.folder)
            p.write_bytes(value)

    def test_modified_template_with_refreshed_checksum(self):
        f=self.folder
        dump(f/'studio-template.json',{})
        studio.lock(f,self.cfg,{})
        with self.assertRaisesRegex(ValueError,'Changed template'):
            studio.load_studio(f)


if __name__=='__main__':
    unittest.main()
