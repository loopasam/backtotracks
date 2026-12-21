"""Read-only discovery tests. No audio input, plug-in scans or renders."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from common import digest, dump
import wavelength_tools as tools


WL = os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')

JOB = """# Job
## Top level
| Field | Default | Meaning |
|---|---|---|
| `tempo` | 120 | BPM |
| `groove` | none | A track's `groove` overrides it |
| (defaults) | | Setting |
## Tracks
| Field | Meaning |
|---|---|
| `plugin` | A synth |
| `notes` | Events |
| `fx` | Chain |
| `midiChannel`, `midiProgram` | Values |
| `newOption` | New in this release |

### builtin:synth
| Setting | Meaning |
|---|---|
| `filter` | `lowpass` |

| `type` | What it does |
|---|---|
| `peak` | Parametric |

## Buses, master, markers
| Field | Meaning |
|---|---|
| `master` | Settings |
## Notes
| Field | Meaning |
|---|---|
| `beat`, `dur` | Time |
"""
FX = """# Effects and automation
## Automation
Curves.
## Built-in effects
| type | settings |
|---|---|
| `glue` | `gain` in dB |
## Built-in instruments
- `builtin:drums`, the `drum` override.
"""


class Discovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.wl = self.root/'engine'
        self.wl.touch()
        self.bundle = self.root/'Example.vst3'
        self.bundle.touch()
        self.plugin = dict(id='abc', name='Example', format='vst3', bundle=str(self.bundle))
        self.catalog = dict(plugins=[self.plugin], states=[
            dict(name='Bell', sound=dict(plugin='vst3:Example', state='private.state'))])
        self.schema = tools._parse(JOB, FX)

    def test_grouped_keys_nested_table_and_future_fields(self):
        with patch.object(tools, '_query', side_effect=[JOB, FX]) as query:
            job, track = tools.job_fields(self.wl)
            self.assertEqual(job, {'tempo', 'groove', 'master', 'tracks'})
            self.assertEqual(track, {'plugin', 'notes', 'fx', 'groove', 'drum', 'synth',
                                     'midiChannel', 'midiProgram', 'newOption'})
            job.add('unknown')
            self.assertNotIn('unknown', tools.job_fields(self.wl)[0])
            self.assertEqual(query.call_count, 2)
        self.assertEqual(set(self.schema['note']), {'beat', 'dur'})
        self.assertEqual(set(self.schema['effects']), {'glue'})
        self.assertEqual(set(self.schema['builtin']['builtin:synth']), {'filter'})

    def test_section_precedence_and_unsupported_layout(self):
        self.assertEqual(tools._section(FX, 'automation'), '## Automation\nCurves.')
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            tools._section(FX, 'built-in')
        with self.assertRaises(ValueError):
            tools._parse(JOB.replace('## Tracks', '## Unsupported'), FX)
        with self.assertRaises(ValueError):
            tools._parse(JOB.replace('`notes`', '`other`'), FX)

    def test_unchanged_run_or_setup_inventory(self):
        for name in ('catalog', 'inventory'):
            file = self.root/(name+'.json')
            dump(file, self.catalog)
            if name == 'catalog':
                dump(self.root/'status.json', dict(mode='inventory', finished=True, catalogHash=digest(file)))
            else:
                dump(self.root/'inputs.json', dict(inventoryHash=digest(file)))
            self.assertEqual(tools._catalog(self.root, self.wl), self.catalog)
            dump(file, dict(plugins=[]))
            with self.assertRaisesRegex(ValueError, 'Inventory changed'):
                tools._catalog(self.root, self.wl)

    def test_plugin_filter_preserves_bounds_states_and_mismatch_errors(self):
        cutoff = dict(name='Cutoff', id=5, min=20, max=20000, unit='Hz')
        params = dict(plugin='abc', params=[cutoff, dict(name='Gain')])
        empty = ValueError('Example has no presets Wavelength can find')
        with patch.object(tools, 'discover', return_value=self.schema), \
             patch.object(tools, '_query', side_effect=[params, empty, dict(plugin='wrong')]) as q:
            data = tools.inspect_plugin(self.wl, 'VST3:Example', self.catalog, 'cutOFF')
            self.assertEqual(data['params'], [cutoff])
            self.assertEqual(data['states'], ['Bell'])
            self.assertNotIn(str(self.root), json.dumps(data))
            self.assertTrue(data['warnings'])
            self.assertEqual(q.call_args_list[0].args, (self.wl, 'params', str(self.bundle)))
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                tools.inspect_plugin(self.wl, 'abc', self.catalog)

    def test_disallowed_or_missing_plugins_do_not_load(self):
        with patch.object(tools, 'discover', return_value=self.schema), patch.object(tools, '_query') as q:
            for plugin, rows in [('Example', []), ('Example', [self.plugin, self.plugin]),
                                 ('Example', [dict(self.plugin, blocked=True)]),
                                 ('Example', [dict(self.plugin, bundle='bogus.vst3')]),
                                 (str(self.bundle), [self.plugin]), ('--rescan', [self.plugin])]:
                with self.subTest(plugin=plugin, rows=rows), self.assertRaises(ValueError):
                    tools.inspect_plugin(self.wl, plugin, dict(plugins=rows))
            drums = tools.inspect_plugin(self.wl, 'builtin:drums', dict(plugins=[]))
            self.assertIn('description', drums['settings'])
            q.assert_not_called()

    def test_summary_uses_cached_registry_without_loading_plugins(self):
        with patch.object(tools, 'discover', return_value=self.schema), \
             patch.object(tools, '_cached', return_value=[self.plugin]), patch.object(tools, '_query') as q:
            summary = tools.main(['--wavelength', str(self.wl)])
            self.assertIn('newOption', summary['track'])
            self.assertIn('abc', [item['id'] for item in summary['plugins']])
            self.assertNotIn('bundle', json.dumps(summary))
            self.assertEqual(summary['registry'], 'cache')
            q.assert_not_called()

    def test_timeout_and_malformed_data_propagate(self):
        with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, b'{}', b'')):
            with self.assertRaisesRegex(ValueError, 'Invalid Wavelength response'):
                tools._query(self.wl, 'params', 'builtin:synth')
        with patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('params', 60)):
            with self.assertRaises(subprocess.TimeoutExpired):
                tools._query(self.wl, 'params', 'builtin:synth')


@unittest.skipUnless(WL, 'Set WAVELENGTH_EXE to check the installed engine')
class NativeDiscovery(unittest.TestCase):
    def test_native_schema_and_effects_section(self):
        schema = tools.discover(WL)
        top, track = tools.job_fields(WL)
        self.assertTrue({'buses', 'tempo', 'tracks', 'master'} <= top)
        self.assertTrue({'sampler', 'synth', 'automation', 'groove', 'midiFx', 'notes'} <= track)
        self.assertTrue({'dur', 'vel', 'bend', 'vibrato'} <= schema['note'].keys())
        self.assertIn('limiter', schema['effects'])
        self.assertIn('attack', schema['builtin']['builtin:sampler'])
        doc = tools.main(['--wavelength', WL, '--docs', 'effects', '--section', 'Automation'])
        self.assertTrue(doc['text'].startswith('## Automation'))

    def test_native_synth_has_presets_and_real_parameter_ranges(self):
        data = tools.inspect_plugin(WL, 'builtin:synth', dict(plugins=[]))
        self.assertTrue(data['presets'])
        cutoff = next(r for r in data['params'] if r['name'] == 'cutoff')
        self.assertLessEqual(cutoff['min'], cutoff['default'])
        self.assertLessEqual(cutoff['default'], cutoff['max'])
        self.assertIn('osc', data['settings'])


if __name__ == '__main__':
    unittest.main()
