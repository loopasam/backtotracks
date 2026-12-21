"""Controlled projects use generated samples and disposable external placeholders only."""
import json
import shutil
import unittest
import zipfile

if __package__:
    from . import test_export
    from .common import digest, dump, load
    from .export import package
else:
    import test_export
    from common import digest, dump, load
    from export import package


class NativeExport(unittest.TestCase):
    def setUp(self):
        fixture = test_export.ExportTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.media, self.private = fixture.studio()
        self.root = fixture.root
        self.wl = self.root/'Wavelength'
        self.job = load(self.wl/'job.json')
        self.choices = load(self.wl/'choices.json')
        picks = self.choices['choices']
        self.ids = {k:p['id'] for k,p in picks.items()}
        self.choices['roles'] = {k:k for k in picks}
        self.pins = {str(f): digest(f) for f in (
            self.media/'lead.sfz', self.media/'lead-060-soft.wav', self.media/'kick-036.wav')}
        option = self.root/'Sounds/options.json'
        dump(option, dict(lead=[dict(kind='generated', assets=self.pins)]))
        native = load(self.root/'native.json')
        native['soundBank']['Sounds/options.json'] = digest(option)
        dump(self.root/'native.json', native)
        self.pins.update({str(p):digest(p) for p in self.private.iterdir()})
        self.job['tempo'] = [dict(beat=0, bpm=123), dict(beat=16, bpm=125)]
        tracks = {t['name']:t for t in self.job['tracks']}
        hit = str(self.private/'snare.wav')
        state = dict(file=str(self.private/'lead.state'), format='vstpreset')
        tracks['bass']['state'] = state
        tracks['lead']['fx'] = [dict(type='delay', loopFx=[dict(type='convolve', ir=hit)])]
        tracks['snare']['sampler']['map'] = {'39':dict(file=hit, gain=1), '40':dict(pan=.25)}
        self.job['buses'] = [dict(name='Room', fx=[dict(type='convolve', ir=hit)])]
        self.job['master'] = dict(fx=[dict(type='multiband', bands=[{},
            dict(fx=[dict(plugin='vst3:FX', state=state)])])])
        self.job['tracks'].extend([dict(tracks['lead'], name='double'),
                                   dict(name='pulse', plugin='builtin:audio', clips=[dict(file=hit, beat=2)]),
                                   dict(name='texture', plugin='builtin:sampler',
                                        sampler=dict(multisample=str(self.private)))])
        self.choices['roles'].update(double='lead', pulse='kick', texture='pad')
        self.job['tracks'][-2]['clips'].append(dict(beat=1, file=dict(
            render=[0, 1], tracks=['lead'], fx=[dict(type='convolve', ir=hit)])))
        for track in self.job['tracks']:
            name = track['name']
            pick = picks.setdefault(name, dict(id='independent', kind='native'))
            pick['sound'] = {k:track[k] for k in ('plugin','state','sampler') if k in track}
            pick['assets'] = {}
        picks['bass']['assets'] = self.pins

    def lock(self, finish='native', mixes=None):
        dump(self.wl/'job.json', self.job)
        dump(self.wl/'choices.json', self.choices)
        state = load(self.root/'status.json')
        lock = load(self.root/'selection.json')
        for row in state['passes'][2:]:
            row['sound'].update(finish=finish, ids=self.ids, mixes=mixes or [],
                                projectHashes={k:digest(self.wl/k) for k in row['sound']['projectHashes']})
            dump(self.root/'passes'/str(row['id'])/'record.json',row)
        dump(self.root/'status.json', state)
        dump(self.root/'sounds.json', row['sound'])
        dump(self.root/'selection.json', dict(lock, sound=row['sound']))

    def test_layers_nested_effects_and_relink_without_external_files(self):
        self.lock()
        shutil.rmtree(self.private)
        original = digest(self.wl/'job.json')
        with zipfile.ZipFile(package(self.root)) as archive:
            job = json.loads(archive.read('Wavelength/job.json'))
            tracks = {t['name']:t for t in job['tracks']}
            choices = json.loads(archive.read('Wavelength/choices.json'))
            self.assertEqual(choices['roles'], self.choices['roles'])
            self.assertEqual(choices['choices']['double']['id'], 'independent')
            self.assertEqual(choices['choices']['double']['fx'], tracks['double']['fx'])
            self.assertEqual(tracks['double']['sampler'], tracks['lead']['sampler'])
            self.assertEqual(tracks['lead']['sampler']['sfz'], 'media/lead.sfz')
            self.assertEqual(sorted(k for k in archive.namelist() if k.startswith('Wavelength/media/')),
                             ['Wavelength/media/'+p for p in ('kick-036.wav','lead-060-soft.wav','lead.sfz')])
            self.assertEqual(tracks['bass']['state'], job['master']['fx'][0]['bands'][1]['fx'][0]['state'])
            self.assertEqual(tracks['bass']['state']['format'], 'vstpreset')
            self.assertTrue(tracks['bass']['state']['file'].startswith('external/'))
            hit = tracks['pulse']['clips'][0]['file']
            self.assertEqual(hit, tracks['pulse']['clips'][1]['file']['fx'][0]['ir'])
            self.assertEqual(hit, job['buses'][0]['fx'][0]['ir'])
            self.assertEqual(hit, tracks['lead']['fx'][0]['loopFx'][0]['ir'])
            self.assertEqual(hit, tracks['snare']['sampler']['map']['39']['file'])
            self.assertEqual(tracks['snare']['sampler']['map']['40'], dict(pan=.25))
            self.assertEqual(hit, tracks['snare']['sampler']['kit']['38'])
            self.assertTrue(tracks['texture']['sampler']['multisample'].startswith('external/'))
            notes = archive.read('Read me.txt')
            self.assertEqual(notes.count(hit.encode()), 1)
            self.assertIn(b'Wavelength job includes the final mix', notes)
            self.assertIn(b'Tempo map', notes)
            for name in archive.namelist():
                for token in (self.root.name.encode(), b'private-session', b'PRIVATE-', b'snare.wav'):
                    self.assertNotIn(token, archive.read(name))
        self.assertEqual(digest(self.wl/'job.json'), original)

    def test_linked_and_later_mix_corrections(self):
        for finish, mixes in [('linked', []), ('native', [4])]:
            self.lock(finish, mixes)
            with self.subTest(finish=finish), zipfile.ZipFile(package(self.root)) as archive:
                self.assertIn(b'precedes offline mix processing', archive.read('Read me.txt'))

    def test_rejects_unpinned_assets_and_changed_generated_files(self):
        for file in (self.private/'snare.wav', self.media/'lead-060-soft.wav'):
            sha = self.pins.pop(str(file))
            self.lock()
            with self.subTest(file=file.name), self.assertRaisesRegex(ValueError, 'Unpinned'):
                package(self.root)
            self.pins[str(file)] = sha
        self.lock()
        (self.media/'lead-060-soft.wav').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed file'):
            package(self.root)

    def test_non_generator_assets_are_never_embedded(self):
        other = self.media/'foreign.wav'
        shutil.copyfile(self.private/'snare.wav', other)
        self.pins[str(other)] = digest(other)
        self.job['buses'][0]['fx'][0]['ir'] = str(other)
        self.lock()
        other.unlink()
        with zipfile.ZipFile(package(self.root)) as archive:
            self.assertNotIn('Wavelength/media/foreign.wav', archive.namelist())
            job = json.loads(archive.read('Wavelength/job.json'))
            self.assertTrue(job['buses'][0]['fx'][0]['ir'].startswith('external/'))

    def test_rejects_unknown_paths_and_mismatched_role(self):
        self.job['master']['mystery'] = str(self.private/'snare.wav')
        self.lock()
        with self.assertRaisesRegex(ValueError, 'Unrecognized'):
            package(self.root)
        del self.job['master']['mystery']
        self.choices['roles']['double'] = 'unknown'
        self.lock()
        with self.assertRaisesRegex(ValueError, 'Wrong studio choices'):
            package(self.root)


if __name__ == '__main__':
    unittest.main()
