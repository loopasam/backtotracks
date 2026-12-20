"""Use only generated samples and disposable export directories."""
from pathlib import Path
import hashlib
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
