"""Inventory does not require a recording or make musical decisions."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import reproduce
import studio
from common import load


class Inventory(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name).resolve()
        self.out=self.base/'inventory'
        self.engine=self.base/'engine'
        self.engine.write_bytes(b'engine')
        self.sample=self.base/'one.wav'
        self.sample.touch()
        self.args=['--out',str(self.out),'--wavelength',str(self.engine)]
        self.catalog=dict(files=[dict(path=str(self.sample))],
            counts=dict(audio=1,sampleEntries=1),plugins=[],presets=[dict(name='Reed')],
            states=[],samples=[dict(kind='loops',name='Folder',available=True,path=str(self.base))],
            roots=[str(self.base)],warnings=[],scanErrors=[])

    def run_scan(self,*args):
        with patch.object(studio,'scan',return_value=self.catalog), \
                patch.object(studio,'effects',return_value=['chorus']), \
                patch('studio_catalog.shortlist',side_effect=AssertionError('shortlisting in setup')), \
                patch('studio_auditions.propose_sounds',side_effect=AssertionError('selecting in setup')), \
                patch('session.stage',side_effect=AssertionError('reading recordings in setup')):
            return studio.main(studio.options([*self.args,*args]))

    def test_default_is_inventory_only(self):
        with patch('studio_probe.audition',side_effect=AssertionError('playing in discovery')):
            self.run_scan()
            c=studio.main(studio.options([*self.args,'--verify']))
        self.assertEqual(c['mode'],'inventory')
        self.assertEqual({p.name for p in self.out.iterdir()},{'Inventory.md','status.json','catalog.json'})
        self.assertEqual(load(self.out/'status.json')['passes'],[])
        self.assertTrue(c['ready'])
        self.assertFalse({'roles','candidates','masterTrimDb','targets','windows','notes'} & set(c))
        with self.assertRaisesRegex(ValueError,'Setup directories'):
            reproduce.main(reproduce.options(['--resume','--out',str(self.out)]))

    def test_detect_removed_file(self):
        self.run_scan()
        self.sample.unlink()
        with self.assertRaisesRegex(ValueError,'path missing'):
            studio.verify(self.out)

    def test_reject_changed_catalog(self):
        self.run_scan()
        (self.out/'catalog.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Inventory changed'):
            studio.verify(self.out)

    def test_report_incomplete_scan(self):
        self.catalog['scanErrors']=['Sample query unavailable']
        self.assertFalse(self.run_scan()['ready'])
        self.assertIn('Sample query unavailable',(self.out/'Inventory.md').read_text(encoding='utf8'))

    def test_optional_probes_preserve_failures_without_ranking(self):
        self.catalog['samples'].append(dict(name='Bank',kind='sfz',path=str(self.sample),available=True))
        with patch('studio_probe.audition',return_value=(
                {'check0':object()},{'check1':'Missing file'},{'check0':['one zone missing']})) as probe:
            c=self.run_scan('--check-playback')
        self.assertEqual(probe.call_count,1)
        self.assertTrue(c['presets'][0]['playback']['sounded'])
        self.assertEqual(c['samples'][1]['playback']['detail'],'Missing file')
        self.assertNotIn('playback',c['samples'][0])
        for row in c['presets']+c['samples']:
            self.assertFalse({'loss','selected','gainDb','rank'} & set(row))

    def test_reads_kit_mappings_and_engine_effects(self):
        kit=dict(name='New kit',kind='kit',path=str(self.base),available=True)
        self.catalog['samples'].append(kit)
        keys=[dict(file='metal.wav',key=63)]
        out=subprocess.CompletedProcess([],0,stdout=json.dumps({'map':keys}).encode())
        with patch('studio.subprocess.run',return_value=out):
            studio.kit_maps(self.catalog,self.engine,self.base)
        self.assertEqual(kit['keyMap'],keys)
        out.stdout=b"## Built-in effects\n| "+bytes([96])+b"width"+bytes([96])+b" | description |\n## Other\n"
        with patch('studio.subprocess.run',return_value=out):
            self.assertEqual(studio.effects(self.engine,self.base,[]),['width'])
