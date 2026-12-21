"""Exercise the native asset boundary without loading plug-ins or rendering."""
from pathlib import Path
import tempfile
import unittest

from common import digest
from studio_controls import Assets


def sampler(**fields):
    return dict(plugin='builtin:sampler',sampler=fields)


def return_fx(effect):
    return dict(fx=[dict(type='multiband',bands=[
        dict(fx=[dict(type='delay',loopFx=[effect])]), {}])])


class NativeAssets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.keys = self.make('Keys.vst3')
        self.tone = self.make('Tone.clap')
        self.patch = self.make('Keys.vstpreset')
        self.impulse = self.make('room.wav')
        self.loop = self.make('loop.aiff')
        self.kick = self.make('Kit/Kick.wav')
        self.kit = str(self.root/'Kit')
        self.zone = self.make('Bank/F3.wav')
        self.bank = str(self.root/'Bank')
        self.map = self.make('lead.sfz','<region> sample=Bank/F3.wav key=53')
        self.other = self.make('outside.wav')
        self.catalog = dict(
            plugins=[
                dict(name='Keys',id='123',format='vst3',bundle=self.keys,features=['instrument']),
                dict(name='Tone',id='124',format='clap',bundle=self.tone,features=['audio-effect'])],
            states=[dict(sound=dict(plugin='vst3:Keys',state=self.patch))],
            samples=[dict(kind='kit',path=self.kit),dict(kind='multisample',path=self.bank),
                     dict(kind='sfz',path=self.map)],
            files=[dict(path=f) for f in (self.impulse,self.loop,self.kick,self.zone,self.map)])

    def make(self, name, body=None):
        f = self.root/name
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(body or name,encoding='utf8')
        return str(f)

    def assets(self, frozen=(), inputs=()):
        return Assets(self.catalog,dict(files=inputs),{f:digest(f) for f in frozen})

    def test_nested_inserts_and_rendered_clips_pin_all_resources(self):
        a = self.assets()
        a.channel(return_fx(dict(plugin='clap:Tone',params={'Mix': .8})))
        clip = dict(render=[0,4],tracks=['lead'],tail=1,
                    **return_fx(dict(type='convolve',ir=self.impulse)))
        a.channel(dict(plugin='builtin:audio',clips=[dict(file=clip,beat=8),dict(file=self.loop)]))
        self.assertEqual(a.used,{f:digest(f) for f in [self.tone,self.impulse,self.loop]})

    def test_reject_hidden_nested_assets_including_overrides(self):
        for effect in [dict(plugin='Outside'),dict(type='patch',patch=self.other),
                       dict(plugin='Tone',state=self.patch),dict(plugin='Tone',optional=True),
                       dict(type='convolve',ir=self.other),dict(type='gain',state=self.patch),
                       dict(type='saturate',fx=[dict(plugin='Outside')])]:
            with self.subTest(effect=effect):
                chain = return_fx(effect)
                with self.assertRaises(ValueError):
                    self.assets().channel(chain)
                with self.assertRaises(ValueError):
                    self.assets().channel(dict(plugin='builtin:audio',
                        clips=[dict(file=dict(render=[2,3],**chain))]))

    def test_reject_malformed_clip_sources(self):
        for value in [self.other, 'lib:Other/Loop.wav',dict(file=self.loop),dict(render=[4,1]),
                      dict(render=[0,2],tail=65),dict(render=[0,2],tracks=[dict(file=self.other)]),
                      dict(render=[0,1],file=self.loop),self.map,self.bank]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.assets().channel(dict(plugin='builtin:audio',clips=[dict(file=value)]))

    def test_plugin_aliases_accept_only_corresponding_registered_state(self):
        for alias in ('Keys','vst3:Keys','123'):
            for state in (self.patch,dict(file=self.patch,format='vstpreset')):
                with self.subTest(alias=alias,state=state):
                    a = self.assets()
                    a.channel(dict(plugin=alias,state=state))
                    self.assertEqual(set(a.used),{self.keys,self.patch})
        a = self.assets()
        a.channel(dict(plugin='Keys',preset='Keys/Soft'))
        self.assertEqual(set(a.used),{self.keys})
        self.catalog['plugins'].append(dict(name='Other',format='vst3',bundle=self.keys))
        for spec in [dict(plugin='Other',state=self.patch),dict(plugin='builtin:synth',state=self.patch),
                     dict(plugin='Keys',state=dict(file=self.loop)),dict(plugin='Keys',state=self.other),
                     dict(plugin='Keys',state=dict(file=self.patch,path=self.other)),
                     dict(plugin='Keys',state=dict(file=self.patch,format=self.other)),
                     dict(plugin='Tone'),return_fx(dict(plugin='Keys'))]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self.assets(frozen=[self.loop,self.patch,self.other]).channel(spec)

    def test_unlisted_blocked_and_ambiguous_plugins(self):
        self.catalog['plugins'].extend([
            dict(name='Keys',format='clap',bundle=self.tone,id='x'),
            dict(name='Z',format='vst2',bundle=self.keys,blocked=True,id='y'),
            dict(id='builtin:drums',format='builtin',blocked=True)])
        for plug in ['Keys','Z','y','vst2:Z','vst3:Other',self.keys,'builtin:drums','builtin:bad']:
            with self.subTest(plug=plug), self.assertRaises(ValueError):
                self.assets().channel(dict(plugin=plug))
        self.assets().channel(dict(plugin='vst3:Keys'))

    def test_preset_and_midi_patch_traversal(self):
        for value in ['../../hidden','~/Keys','A/../B','file:Other',self.other,'P/Other.patch']:
            for spec in [dict(preset=value),dict(arp=dict(patch=value)),dict(midiFx=[dict(preset=value)])]:
                with self.subTest(spec=spec), self.assertRaises(ValueError):
                    self.assets().channel(dict(plugin='builtin:synth',**spec))

    def test_sampler_sources_maps_overrides_and_previous_generated_sounds(self):
        a = self.assets()
        a.channel(sampler(kit=self.kit,map={'36':dict(gain=-1.2)}))
        a.channel(sampler(kit={'36':dict(file=self.kick,pan=.1)},map={'37':self.loop}))
        a.channel(sampler(multisample=self.bank))
        a.channel(sampler(sfz=self.map))
        self.assertEqual(set(a.used),{self.kick,self.loop,self.zone,self.map})
        generated = self.make('fresh.sfz','<region> sample=outside.wav key=60')
        a = self.assets([self.other,generated])
        a.channel(sampler(sfz=generated))
        a.channel(sampler(kit={'42':self.other}))
        self.assertEqual(set(a.used),{self.other,generated})

    def test_asset_hashes_do_not_authorize_type_swaps(self):
        for source in [dict(sample=self.keys),dict(sample=self.patch),dict(sample=self.map),
                       dict(sample=self.bank),dict(sample=self.other),dict(sfz=self.loop),
                       dict(kit=self.bank),dict(multisample=self.kit),dict(multisample=self.kick),
                       dict(kit={'36':dict(file=self.keys)}),dict(kit={'36':self.kick},map={'42':self.other}),
                       dict(kit={'36':self.kick},map={'42':dict(file=self.patch)}),
                       dict(kit={'36':dict(file=self.kick,path=self.other)}),
                       dict(kit={'128':self.kick})]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.assets(frozen=[self.keys,self.patch,self.map,self.loop]).channel(sampler(**source))

    def test_failed_playback_cannot_fall_back_to_raw_file_or_previous_hash(self):
        self.catalog['samples'][-1]['playback'] = dict(sounded=False)
        with self.assertRaises(ValueError):
            self.assets([self.map]).channel(sampler(sfz=self.map))

    def test_registered_sfz_does_not_authorize_an_unlisted_sample(self):
        Path(self.map).write_text('<region> sample=outside.wav key=60',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Unregistered'):
            self.assets().channel(sampler(sfz=self.map))

    def test_input_hashes_and_modified_dependencies_fail_before_render(self):
        for field in ('sha256','inputHash'):
            for source in (sampler(multisample=self.bank),sampler(sfz=self.map)):
                with self.subTest(field=field,source=source), self.assertRaisesRegex(ValueError,'Source'):
                    self.assets(inputs=[{field:digest(self.zone)}]).channel(source)
        a = self.assets([self.zone])
        Path(self.zone).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Changed'):
            a.channel(sampler(sfz=self.map))


if __name__ == '__main__':
    unittest.main()
