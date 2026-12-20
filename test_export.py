"""Use only generated samples and disposable export directories."""
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile

import numpy as np

if __package__:
    from .common import ALL, digest, dump, load, print_stems, write
    from .export import package
else:
    from common import ALL, digest, dump, load, print_stems, write
    from export import package


class ExportTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = self.root = Path(scratch.name).resolve()
        wl = root / 'Wavelength'
        samples = wl / 'media'
        samples.mkdir(parents=True)
        jobs = [dict(sampler=dict(sfz='media/lead.sfz')),
                dict(sampler=dict(kit={'36': 'media/kick-036.wav'}))]
        dump(wl / 'job.json', dict(tempo=134, tracks=jobs))
        dump(wl / 'choices.json', {})
        (wl / 'Song.mid').write_bytes(bytes.fromhex('4d546864000000060000000101e04d54726b0000000400ff2f00'))
        (samples / 'lead.sfz').write_text('<region> sample=lead-060-soft.wav pitch_keycenter=60 '
                                        'lokey=1 hikey=72 ampeg_release=0.22 note_polyphony=1\n', 'ascii')
        rng = np.random.default_rng(47)
        source = rng.normal(size=(48021,2))*.02
        write(samples/'lead-060-soft.wav', source[:3422])
        write(samples/'kick-036.wav', source[:1221])
        h = write(root/'source.wav', source)
        dump(root/'inputs.json', dict(files=[dict(file='source.wav', sha256=h)]))
        dump(root/'plan.json', dict(bpm=134))
        dump(root/'targets.json', {})
        dump(root/'Comparison'/'results.json', dict(value=1))
        dump(root/'validation.json', [])
        shutil.copyfile(root/'source.wav',root/'Comparison'/'original.wav')
        shutil.copyfile(root/'source.wav',samples/'unused.wav')
        records = []
        for n, parent, accepted in [(1,None,True),(2,1,False),(3,1,True),(4,3,False)]:
            f = root / 'passes' / str(n)
            print_stems(f,{k:rng.normal(size=source.shape)*.01 for k in ALL})
            row = dict(id=n, parent=parent, accepted=accepted, training=[],
                       renderSha256=digest(f/'render.wav'))
            records.append(row)
            dump(f/'record.json',row)
            dump(f/'score.json',{})
            dump(f/'section-1.json',{})
            dump(f/'training.json',[])
            if parent:dump(f/'config.json',dict(parent=parent))
        dump(root/'native.json', dict(assets={k:digest(wl/k) for k in ('job.json','choices.json','Song.mid')},
             wav=records[0]['renderSha256'],analysis=digest(root/'plan.json')))
        dump(root/'selection.json',dict(selected=3,sha256=records[2]['renderSha256']))
        dump(root/'status.json',dict(selected=3,passes=records,finished=True))
        shutil.copyfile(root/'passes/3/render.wav',root/'master.wav')

    def studio(self, factory=False):
        """An accepted replacement at 3, then a winning mix reusing project 3."""
        root = self.root
        wl = root/'Wavelength'
        media = root/'Sounds/generated/media'
        shutil.copytree(wl/'media', media)
        private = root/'private-session'
        private.mkdir()
        (private/'lead.state').write_bytes(b'PRIVATE-STATE')
        write(private/'snare.wav', np.ones((2205, 2))*.04)
        (private/'pad.sfz').write_text('PRIVATE-SFZ')
        dump(root/'inventory.json', {'private':str(private)})
        dump(root/'Comparison'/'private.json', {'other':'PRIVATE-REPORT'})
        dump(root/'summary.json', {'message':'missing '+str(private/'lead.state')})
        sound = {
            'lead': ('generated', dict(plugin='builtin:sampler', sampler=dict(sfz=str(media/'lead.sfz')))),
            'kick': ('generated', dict(plugin='builtin:sampler',
                          sampler=dict(kit={'36':str(media/'kick-036.wav')}))),
            'pad': ('sfz', dict(plugin='builtin:sampler', sampler=dict(sfz=str(private/'pad.sfz')))),
            'bass': ('state', dict(plugin='vst3:Example', state=str(private/'lead.state'))),
            'snare': ('kit', dict(plugin='builtin:sampler', sampler=dict(
                      kit={'38':str(private/'snare.wav'), '40':dict(file=str(private/'snare.wav'), gain=-3)}))),
            'hats': ('drums', dict(plugin='builtin:drums'))}
        if factory:
            sound = {'lead': ('preset',dict(plugin='builtin:synth',preset='Brass')),
                     'kick': ('drums',dict(plugin='builtin:drums'))}
        tracks, picks = [], {}
        for k,(kind,spec) in sound.items():
            tracks.append(dict(name=k, **spec, notes=[dict(key=60, dur=.3)], fx=[]))
            pins = {str(f):digest(f) for f in (media if kind=='generated' else private).iterdir()}
            picks[k] = dict(id=k+'03', name='Winning '+k, kind=kind, sound=spec, assets=pins,
                            warnings=[str(private)], fx=[], gainDb=-4.)
        dump(wl/'job.json', dict(tempo=131, tracks=tracks))
        dump(wl/'choices.json', dict(choices=picks, capture=dict(
            warnings=[r'File C:\Users\PrivateName\test.state', 'File /Users/PrivateName/test.state'])))
        self.old_midi = (wl/'Song.mid').read_bytes()
        (wl/'Song.mid').write_bytes(self.old_midi.replace(b'\x01\xe0',b'\x03\xc0'))
        self.lock_project()
        return media, private

    def lock_project(self):
        root = self.root
        wl = root/'Wavelength'
        state = load(root/'status.json')
        native = load(root/'native.json')
        native['soundBank'] = {name:digest(root/name) for name in ('inputs.json','targets.json','inventory.json')}
        dump(root/'native.json', native)
        ids = {k:p['id'] for k,p in load(wl/'choices.json')['choices'].items()}
        winner = {k:digest(wl/k) for k in native['assets']}
        for row in state['passes']:
            n = row['id']
            if n == 4:
                row.update(parent=3,accepted=True)
            path = root/'passes'/str(n)
            dump(path/'config.json',dict(parent=row['parent']))
            row['sound'] = dict(ids=ids, project=1 if n<3 else 3, configHash=digest(path/'config.json'),
                                projectHashes=native['assets'] if n<3 else winner)
            dump(path/'record.json', row)
        state['selected'] = 4
        dump(root/'status.json',state)
        dump(root/'sounds.json',row['sound'])
        dump(root/'selection.json',dict(selected=4,sha256=row['renderSha256'],sound=row['sound']))
        shutil.copyfile(root/'passes/4/render.wav',root/'master.wav')

    def test_winning_project_pinned_media_and_private_assets(self):
        media, private = self.studio()
        wl = self.root/'Wavelength'
        original = {k:digest(wl/k) for k in ('Song.mid','job.json','choices.json')}
        with zipfile.ZipFile(package(self.root)) as z:
            self.assertEqual(z.read('Wavelength/Song.mid'), (wl/'Song.mid').read_bytes())
            self.assertNotEqual(z.read('Wavelength/Song.mid'), self.old_midi)
            self.assertEqual(json.loads(z.read('sounds.json'))['project'], 3)
            self.assertEqual(json.loads(z.read('selection.json'))['selected'], 4)
            self.assertNotIn('inventory.json', z.namelist())
            assets = [p for p in z.namelist() if p.startswith('Wavelength/media/')]
            self.assertEqual(set(assets), {f'Wavelength/media/{p}' for p in (
                'lead.sfz','lead-060-soft.wav','kick-036.wav')})
            for name in assets:
                self.assertEqual(z.read(name), (media/Path(name).name).read_bytes())
            job = json.loads(z.read('Wavelength/job.json'))
            tracks = {t['name']:t for t in job['tracks']}
            self.assertEqual(job['tempo'], 131)
            self.assertEqual(tracks['lead']['sampler']['sfz'], 'media/lead.sfz')
            self.assertEqual(tracks['kick']['sampler']['kit']['36'], 'media/kick-036.wav')
            self.assertEqual(tracks['bass']['state'], 'external/bass-state.state')
            self.assertEqual(tracks['pad']['sampler']['sfz'], 'external/pad-sfz.sfz')
            self.assertEqual(tracks['snare']['sampler']['kit']['40'],
                             dict(file='external/snare-key-38.wav', gain=-3))
            self.assertEqual(tracks['snare']['sampler']['kit']['38'], 'external/snare-key-38.wav')
            readme = z.read('Read me.txt').decode()
            self.assertIn('relink', readme)
            self.assertIn('external/snare-key-38.wav', readme)
            self.assertIn('external/bass-state.state', readme)
            public = json.loads(z.read('Wavelength/choices.json'))['choices']
            for k, pick in public.items():
                self.assertNotIn('assets', pick)
                for slot, value in pick['sound'].items():
                    self.assertEqual(tracks[k][slot],value)
            for name in z.namelist():
                payload = z.read(name)
                for secret in [self.root.name.encode(), b'PrivateName', b'private-session',
                               b'PRIVATE-', (private/'snare.wav').read_bytes()]:
                    self.assertNotIn(secret, payload)
            for line in z.read('SHA256SUMS.txt').decode().splitlines():
                expected,path=line.split('  ',1)
                self.assertEqual(hashlib.sha256(z.read(path)).hexdigest(),expected)
        self.assertEqual({k:digest(wl/k) for k in original}, original)
        shutil.rmtree(private)
        with zipfile.ZipFile(package(self.root)) as z:
            self.assertEqual(json.loads(z.read('Wavelength/job.json')), job)

    def test_factory_project_has_no_media_dependencies(self):
        self.studio(factory=True)
        with zipfile.ZipFile(package(self.root)) as z:
            self.assertFalse(any('media/' in k for k in z.namelist()))
            self.assertNotIn(b'external/', z.read('Read me.txt'))
            self.assertEqual(json.loads(z.read('Wavelength/job.json'))['tracks'][0]['preset'], 'Brass')

    def test_rejects_changed_project_files_media_and_sound_lock(self):
        media, _ = self.studio()
        wl = self.root/'Wavelength'
        for path in [wl/'Song.mid', wl/'choices.json', wl/'job.json', media/'lead.sfz',
                     media/'lead-060-soft.wav',media/'kick-036.wav', self.root/'passes/3/config.json']:
            with self.subTest(name=path.name):
                raw = path.read_bytes()
                path.write_bytes(raw+b' ')
                with self.assertRaisesRegex(ValueError, 'Changed file'):
                    package(self.root)
                path.write_bytes(raw)
        lock = self.root/'sounds.json'
        dump(lock, dict(load(lock),project=1))
        with self.assertRaisesRegex(ValueError, 'sound lock'):
            package(self.root)

    def test_generated_label_cannot_smuggle_an_external_file(self):
        media, private = self.studio()
        wl = self.root/'Wavelength'
        job, choices = load(wl/'job.json'), load(wl/'choices.json')
        path = str(media/'..'/'..'/'..'/private.name/'snare.wav')
        choices['choices']['kick']['assets'][path] = digest(private/'snare.wav')
        choices['choices']['kick']['sound']['sampler']['kit']['36'] = path
        job['tracks'][1]['sampler']['kit']['36'] = path
        dump(wl/'job.json', job)
        dump(wl/'choices.json', choices)
        self.lock_project()
        with self.assertRaisesRegex(ValueError, 'Unsafe generated'):
            package(self.root)

    def test_generated_sfz_rejects_traversal_even_with_matching_hash(self):
        media, _ = self.studio()
        bank = media/'lead.sfz'
        bank.write_text('<region> sample=../../../private-session/snare.wav')
        path = self.root/'Wavelength/choices.json'
        doc = load(path)
        doc['choices']['lead']['assets'][str(bank)] = digest(bank)
        dump(path,doc)
        self.lock_project()
        with self.assertRaisesRegex(ValueError, 'SFZ'):
            package(self.root)

    def test_external_sample_inside_generated_directory_remains_external(self):
        media, private = self.studio()
        wl = self.root/'Wavelength'
        job, choices = load(wl/'job.json'), load(wl/'choices.json')
        donor = media/'outside.wav'
        shutil.copyfile(private/'snare.wav', donor)
        pick = choices['choices']['snare']
        pick['assets'] = {str(donor): digest(donor)}
        pick['sound']['sampler'] = job['tracks'][4]['sampler'] = dict(sample=str(donor))
        dump(wl/'job.json', job)
        dump(wl/'choices.json', choices)
        self.lock_project()
        with zipfile.ZipFile(package(self.root)) as z:
            self.assertNotIn('Wavelength/media/outside.wav', z.namelist())
            self.assertIn(b'external/snare-sample.wav', z.read('Wavelength/job.json'))
            self.assertNotIn(digest(donor).encode(), z.read('SHA256SUMS.txt'))

    def test_refuses_unpinned_sample_or_missing_input_manifest(self):
        media, _ = self.studio()
        path = self.root/'Wavelength/choices.json'
        original = load(path)
        doc = load(path)
        del doc['choices']['lead']['assets'][str(media/'lead-060-soft.wav')]
        dump(path, doc)
        self.lock_project()
        with self.assertRaisesRegex(ValueError, 'Unpinned'):
            package(self.root)
        dump(path, original)
        self.lock_project()
        (self.root/'inputs.json').unlink()
        with self.assertRaisesRegex(ValueError, 'inputs.json'):
            package(self.root)

    def test_verified_archive_excludes_other_audio_and_rollbacks(self):
        result = package(self.root)
        with zipfile.ZipFile(result) as z:
            self.assertIsNone(z.testzip())
            self.assertIn('passes/3/config.json',z.namelist())
            self.assertIn('passes/3/section-1.json',z.namelist())
            self.assertIn('passes/1/record.json',z.namelist())
            self.assertIn('Comparison/results.json',z.namelist())
            self.assertFalse(any(f.startswith(('passes/2/','passes/4/')) for f in z.namelist()))
            self.assertEqual({f for f in z.namelist() if f.endswith('.wav')},
                {'master.wav','Wavelength/media/kick-036.wav','Wavelength/media/lead-060-soft.wav'}
                | {f'Stems/{k}.wav' for k in ALL})
            hashes=z.read('SHA256SUMS.txt').decode().splitlines()
            self.assertEqual(len(hashes),len(z.namelist())-1)
            for line in hashes:
                expected,path=line.split('  ',1)
                self.assertEqual(hashlib.sha256(z.read(path)).hexdigest(),expected)

    def test_rejects_unfinished_run_and_wrong_lineage(self):
        path=self.root/'status.json'
        state=load(path)
        dump(path,dict(state,finished=False))
        with self.assertRaises(ValueError):package(self.root)
        dump(path,state)
        dump(self.root/'passes/3/config.json',dict(parent=2))
        with self.assertRaises(ValueError):package(self.root)
        self.assertFalse((self.root/'Studio.zip').exists())

    def test_rejects_tampered_stems_even_with_new_manifest(self):
        file=self.root/'passes/3/Stems/lead.wav'
        m=file.parent/'manifest.json'
        old=load(m)
        write(file,np.zeros((48021,2)))
        old['parts']['lead']['sha256']=digest(file)
        dump(m,old)
        with self.assertRaisesRegex(ValueError,'sum'):package(self.root)

    def test_disallows_unsafe_path_and_disguised_input(self):
        path=self.root/'Wavelength/media/lead.sfz'
        real=path.read_text()
        path.write_text('<region> sample=../../source.wav')
        with self.assertRaisesRegex(ValueError,'SFZ'):package(self.root)
        path.write_text(real)
        shutil.copyfile(self.root/'source.wav',path.parent/'kick-036.wav')
        with self.assertRaisesRegex(ValueError,'input recording'):package(self.root)

    def test_previous_archive_survives_bad_input(self):
        path=package(self.root)
        expected=digest(path)
        (self.root/'master.wav').write_bytes(b'bad')
        with self.assertRaises(ValueError):package(self.root)
        self.assertEqual(digest(path),expected)
        self.assertFalse(list(self.root.glob('*.partial')))


if __name__=='__main__':unittest.main()
