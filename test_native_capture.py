"""Native control tests use synthetic notes and locally generated clips."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from common import ALL, SR, digest, dump, load, write
from instruments import _wav
import studio_render as native
from test_studio_render import Fixture, WL, note, sound


def effect_cases(ir):
    """One audible configuration of each processor independent of Apple patches."""
    return [
        dict(type='gain', db=-4),
        dict(type='eq', bands=[dict(type='highpass',freq=420)]),
        dict(type='filter', cutoff=380, automate=dict(cutoff=[[0,220],[1,840]])),
        dict(type='delay', time=.19, mix=.3, loopFx=[dict(type='filter',cutoff=1700)]),
        dict(type='reverb', decay=.6, mix=.35),
        dict(type='compressor', threshold=-42, ratio=5, sidechain='kick'),
        dict(type='limiter', ceiling=-24),
        dict(type='clip', ceiling=-27, drive=8),
        dict(type='saturate', drive=7),
        dict(type='chorus', depth=5),
        dict(type='convolve', ir=str(ir), mix=.6),
        dict(type='width', amount=.1),
        dict(type='duck', trigger='kick', depth=5),
        dict(type='tremolo', depth=.6),
        dict(type='pan', position=.5),
        dict(type='gate', pattern='x--x'),
        dict(type='phaser', feedback=.5),
        dict(type='rotary', speed=.75),
        dict(type='autowah', sensitivity=5),
        dict(type='bitcrush', bits=7, downsample=2),
        dict(type='vibrato', rate=6, depth=40),
        dict(type='pitch', semitones=3),
        dict(type='tune', scale='D major', tolerance=0, response=10),
        dict(type='ringmod', freq=145),
        dict(type='tapestop', automate=dict(speed=[[0,1],[1,.5],[2,1]])),
        dict(type='repeat', size=.125, automate=dict(on=[[0,0],[.4,1,'step']])),
        dict(type='multiband', crossovers=[350], bands=[dict(gain=-8),
                                                    dict(fx=[dict(type='clip')])]),
    ]


class Contracts(Fixture):
    def test_monitor_copy_is_separate_preserves_routing_and_groups_drums(self):
        job = dict(tracks=[dict(name='kick', sends={'verb':-18}, output='verb'),
                           dict(name='snap'), dict(name='other', mute=True)],
                   buses=[dict(name='verb')])
        original = deepcopy(job)
        monitored, taps = native._monitored(job, dict(kick='kick',snap='snare',other='lead'))
        self.assertEqual(original,job)
        self.assertEqual(len(taps),1)
        self.assertEqual(monitored['tracks'][0]['sends'], {taps['drums']:0,'verb':-18})
        self.assertEqual(monitored['tracks'][0]['output'], 'verb')
        self.assertEqual(monitored['tracks'][1]['sends'], {taps['drums']:0})
        self.assertEqual(monitored['tracks'][2]['sends'], {})
        self.assertEqual(monitored['buses'][0], job['buses'][0])
        self.assertEqual(10.**(monitored['buses'][1]['gain']/20), 0.)

    def test_rejects_invalid_assignments_and_colliding_monitors(self):
        job = native.base_job(self.source,self.plan,self.picks)
        t = job['tracks'][0]
        for change,roles in [({},{}),({},dict(bass='unknown')),
                             (dict(tracks=[t,t]),dict(bass='bass')),
                             (dict(tracks=[dict(t,mute=True)]),dict(bass='bass')),
                             (dict(tracks=[dict(t,output='bttmonitorbass')]),dict(bass='bass')),
                             (dict(buses=[dict(name='BTTmonitorbass')]),dict(bass='bass'))]:
            with self.subTest(change=change,roles=roles), self.assertRaises(ValueError):
                native._monitored(dict(job,**change),roles)

    def test_rejects_other_frame_counts_and_shadow_edits(self):
        job = native.base_job(self.source,self.plan,self.picks)
        for delta in [dict(sampleRate=44100),dict(leadIn=1),dict(length=1)]:
            with self.subTest(change=delta), self.assertRaisesRegex(ValueError,'alignment'):
                native.render_job(self.target, self.source,self.plan,self.dummy,
                                  self.picks,dict(job,**delta),dict(bass='bass'))
        self.assertFalse(self.target.exists())
        self.target.mkdir()
        (self.target/'edits.json').touch()
        with self.assertRaises(FileExistsError):
            native.render_job(self.target, self.source,self.plan,self.dummy,
                              self.picks,job,dict(bass='bass'))

    def test_rejects_partial_captures_or_fallback(self):
        job = native.base_job(self.source,self.plan,self.picks)
        file = 'render/stems/01-bass.wav'
        (self.target/file).parent.mkdir(parents=True)
        (self.target/file).touch()
        t = dict(name='bass', plugin='builtin:synth', notes=1, file=file, levels=dict(silent=False))
        report = dict(sampleRate=SR,tracks=[t])
        native._check_report(self.target,job['tracks'],report)
        for delta in [dict(sampleRate=44100),dict(failedTracks=['bass']),dict(dropouts=[1]),
                      dict(tracks=[]),dict(warnings=['not mapped']),dict(tracks=[dict(t,notes=0)]),
                      dict(tracks=[dict(t,file='../other.wav')]),dict(tracks=[dict(t,plugin='builtin:fx')])]:
            with self.subTest(delta=delta),self.assertRaises(RuntimeError):
                native._check_report(self.target,job['tracks'],dict(report,**delta))
        with patch.object(native,'_wav',return_value=np.ones((10,2))),self.assertRaisesRegex(
                RuntimeError,'Missing post-fader'):
            native._post_fader(self.target,10,job,dict(bass='bttmonitorbass'),report)
        plug = dict(job['tracks'][0],plugin='vst3:Mock',params=dict(Mix=1))
        for item in [t,dict(t,plugin='Mock',paramsApplied=0)]:
            with self.assertRaisesRegex(RuntimeError,'did not apply'):
                native._check_report(self.target,[plug],dict(report,tracks=[item]))


@unittest.skipUnless(WL,'Set WAVELENGTH_EXE for Wavelength render tests')
class Native(Fixture):
    def setUp(self):
        super().setUp()
        self.source = np.zeros((SR*2+11,2))
        self.roles = dict(bass='bass')

    def print_job(self, job, folder='controlled'):
        out = self.root/folder
        snapshot = deepcopy((self.plan,self.picks,job,self.roles))
        stems = native.render_job(out,self.source,self.plan,WL,self.picks,job,self.roles)
        self.assertEqual(snapshot,(self.plan,self.picks,job,self.roles))
        self.assertEqual(job,load(out/'job.json'))
        self.assertEqual(self.roles,load(out/'choices.json')['roles'])
        self.assertEqual(tuple(stems),ALL)
        self.assertEqual((out/'Song.mid').read_bytes()[:4],b'MThd')
        np.testing.assert_allclose(sum(stems.values()),_wav(out/'render/mix.wav',len(self.source)),
                                   rtol=0,atol=1.e-12)
        return stems

    def test_automation_pan_midi_effects_and_layered_instrument(self):
        self.plan['notes']['bass'] = [note(40,duration=1.6)]
        job = native.base_job(self.source,self.plan,self.picks)
        job['tempo'] = [dict(beat=0,bpm=120),dict(beat=2,bpm=107,ramp=True)]
        t = job['tracks'][0]
        t.update(arp=dict(order='up',rate='1/16',octaves=2),
                 groove=dict(swing=.53,humanize=dict(time=.004,vel=.02,seed=4)),
                 synth=dict(amp=dict(attack=.005,release=.06)),
                 automation=dict(gain=[[0,-3],[2,0]],pan=[[0,-1],[1,1],[3,1]],
                                 params=dict(cutoff=[[0,450],[2,1900]])))
        layer = dict(t,name='air',preset='BA Pluck',gain=-13)
        del layer['arp']
        layer['midiFx'] = [dict(type='chord',intervals=[0,7])]
        job['tracks'].append(layer)
        self.picks['air'] = sound('Air','builtin:synth',preset='BA Pluck')
        self.roles['air'] = 'bass'
        stems = self.print_job(job)
        meta = load(self.root/'controlled/choices.json')['capture']
        self.assertGreater(meta['noteCount'],3)
        self.assertLess(meta['relativeResidualRms'],1.e-5)
        self.assertGreater(np.linalg.norm(stems['bass'][:9500,0]),
                           np.linalg.norm(stems['bass'][:9500,1]))
        self.assertGreater(np.linalg.norm(stems['bass'][SR:,1]),
                           np.linalg.norm(stems['bass'][SR:,0]))
        self.assertFalse(stems['pad'].any())
        repeat = self.print_job(job,'repeat')
        for k in stems:
            np.testing.assert_array_equal(stems[k],repeat[k])

    def test_native_bus_master_and_sends_match_an_unmodified_render(self):
        self.plan['notes'].update(drums=[note(36,.1),note(38,.3)])
        self.picks.update(kick=sound('Kick'),snare=sound('Snare'))
        self.roles.update(kick='kick',snare='snare')
        job = native.base_job(self.source,self.plan,self.picks)
        tracks = {t['name']:t for t in job['tracks']}
        tracks['bass'].update(fx=[dict(type='compressor',sidechain='kick',threshold=-28)],
                              sends={'Room':[[0,-14],[1,-8]]},pan=.36)
        tracks['kick']['output'] = 'Group'
        tracks['snare']['sends'] = {'Room':-12}
        job['buses'] = [dict(name='Room',fx=[dict(type='reverb',decay=.7,mix=1)],output='Group'),
                        dict(name='Group',gain=-2,pan=.2)]
        del job['normalize']
        job['master'] = dict(loudness=-20,fx=[dict(type='width',amount=.85),
                                               dict(type='limiter',ceiling=-1)])
        stems = self.print_job(job)
        self.assertTrue(stems['drums'].any() and stems['residual'].any())
        # Print the clean job with Wavelength and compare its float master bit for bit.
        out = self.root/'plain'
        out.mkdir()
        native._json(out/'job.json',job)
        native._native(WL,out,job['tracks'])
        self.assertEqual(digest(out/'render/mix.wav'),digest(self.root/'controlled/render/mix.wav'))

    def test_muted_midi_with_audio_clip_layer(self):
        tone = .2*np.sin(np.arange(12000)*.05)
        file = self.root/'tone.wav'
        write(file,np.column_stack([tone,tone]))
        job = native.base_job(self.source,self.plan,self.picks)
        job['tracks'][0]['mute'] = True
        job['tracks'].append(dict(name='air',plugin='builtin:audio',notes=[],
                                  clips=[dict(file=str(file),beat=.5,reverse=True)]))
        self.picks['air'] = sound('Audio','builtin:audio')
        self.roles['air'] = 'lead'
        stems = self.print_job(job)
        self.assertFalse(stems['bass'].any())
        self.assertFalse(stems['lead'][:9000].any())
        self.assertTrue(stems['lead'][9000:].any())
        capture = load(self.root/'controlled/choices.json')['capture']
        self.assertEqual(capture['noteCount'],1)
        self.assertTrue(any('air' in message for message in capture['midiOmissions']))

    def test_sampler_expression_fx_and_shepard_sweep(self):
        sample = self.root/'tone.wav'
        tone = .25*np.sin(np.arange(SR)*.05)
        write(sample,np.column_stack([tone,tone]))
        self.plan['notes'].update(lead=[note(48,.4)],pad=[note(65,.16)])
        self.picks.update(lead=sound('Impact','builtin:fx'),
                          pad=sound('Sweep','builtin:shepard'),
                          bass=sound('Tone','builtin:sampler',sampler=dict(sample=str(sample),root=40)))
        self.roles.update(lead='lead',pad='pad')
        job = native.base_job(self.source,self.plan,self.picks)
        tracks = {t['name']:t for t in job['tracks']}
        dry = self.print_job(job,'plain')
        tracks['bass']['notes'][0].update(bend=[[0,0],[.4,-2]],vibrato=.3)
        tracks['pad']['shepard'] = dict(rate=[[0,.1],[1,.5]],direction='down',centre='A4')
        wet = self.print_job(job)
        for key in ('pad','bass'):
            self.assertGreater(np.max(abs(dry[key]-wet[key])),1.e-4)
        self.assertTrue(wet['lead'].any())
        self.assertTrue(load(self.root/'controlled/choices.json')['capture']['midiOmissions'])

    def test_native_inserts_each_change_their_own_synthetic_layer(self):
        from studio_controls import compile_job
        impulse = self.root/'ir.wav'
        ir = np.zeros((1024,2))
        ir[[50,400,570]] = [[.9,.9],[.2,-.25],[-.4,.22]]
        write(impulse,ir)
        dump(self.root/'inventory.json', dict(files=[dict(path=str(impulse))]))
        dump(self.root/'inputs.json', dict(files=[]))
        self.source = np.zeros((72000,2))
        self.plan.update(bpm=120,notes=dict(lead=[note(60,0,.9)],drums=[note(36,.25,.125)]))
        self.picks = dict(lead=sound('Lead','builtin:synth',level=-36,preset='LD Supersaw'),
                          kick=sound('Kick'))
        for k,v in self.picks.items():
            v.update(id=k,assets={},kind='factory')
        self.roles = dict(lead='lead',kick='kick')
        self.print_job(native.base_job(self.source,self.plan,self.picks),'baseline')
        effects = {fx['type']:dict(fx=[fx]) for fx in effect_cases(impulse)}
        self.assertEqual(len(effects),27)
        edit = dict(layers=dict.fromkeys([*effects,'dry'],'lead'), tracks=effects)
        job,self.picks,self.roles = compile_job(self.root,WL,self.root/'baseline',
            {k:[v] for k,v in self.picks.items()},self.roles,edit)
        self.print_job(job)
        target = self.root/'controlled'
        files = {t['name']:target/t['file'] for t in load(target/'render/report.json')['tracks']}
        dry = _wav(files['dry'],len(self.source))
        np.testing.assert_array_equal(dry,_wav(files['lead'],len(self.source)))
        for name in effects:
            with self.subTest(effect=name):
                wet = _wav(files[name],len(self.source))
                self.assertGreater(np.max(abs(wet-dry)),1e-5)

    def test_ignored_controls_and_partially_unmapped_notes_fail_closed(self):
        for i,changes in enumerate([dict(synth={'typo':2}), dict(fx=[dict(type='delay',oops=1)]),
                                    dict(automation=dict(cc={'7':[[0,40]]})),
                                    dict(plugin='builtin:drums',preset='',params=dict(cutoff=.5)),
                                    dict(plugin='builtin:drums',preset='',notes=[
                                        dict(key=36,vel=.7,dur=.1,beat=0.),
                                        dict(key=106,vel=.7,dur=.1,beat=.5)])]):
            job = native.base_job(self.source,self.plan,self.picks)
            job['tracks'][0].update(changes)
            with self.subTest(changes=changes),self.assertRaisesRegex(RuntimeError,'Unapplied'):
                self.print_job(job,str(i))
            self.assertFalse((self.root/str(i)/'choices.json').exists())


if __name__ == '__main__':
    unittest.main()
