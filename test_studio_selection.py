"""Studio selection decisions on isolated synthetic signals, without a DAW."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import studio_selection as sel


def tone(frequency, duration=.55):
    t = np.arange(round(sel.SR*duration))/sel.SR
    return np.column_stack([np.sin(t*frequency*2*np.pi),
                            np.sin(t*frequency*2*np.pi+.4)])*.12


def goals(x):
    bands = sel.tonal(x)
    bass = bands[0]-bands[1]
    width = sel.width_db(x)
    return dict(bands=[bands-.1, bands+.1], bass=[bass-.1, bass+.1],
                widthDb=[width-.1, width+.1])


def clip(reference, section=1):
    return dict(reference=reference, source=sum(reference.values()), bpm=120,
                notes={k:[dict(beat=0, dur=1, key=57, vel=.8)] for k in reference},
                info=dict(section=section, seconds=len(next(iter(reference.values())))/sel.SR))


def spec(name):
    return dict(name=name, kind='synth', sound=dict(plugin='builtin:synth'))


class Selection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_outside_uses_full_reference_interval_per_dimension(self):
        refs = [[-15., 0., -2.], [-10., 2., -5.], [-19., 1., -3.]]
        value = np.array([-17., 4., -8.])
        np.testing.assert_array_equal(sel.outside(value, refs), [0., 2., 3.])
        self.assertEqual(sel.outside(2., [1., 3.]), 0.)
        self.assertEqual(sel.outside(-3., [1., 2.]), 4.)

    def test_tonal_bands_and_stereo_power(self):
        for i, f in enumerate([66, 178, 350, 810, 1580, 3500, 10100]):
            x = tone(f)
            bands = sel.tonal(x)
            self.assertEqual(len(bands), 7)
            self.assertEqual(int(np.argmax(bands)), i)
            self.assertAlmostEqual(float(sum(10**(bands/10))), 1., places=8)
            np.testing.assert_allclose(sel.tonal(x[:, ::-1]*-3), bands, atol=1e-6)

    def test_context_uses_reference_range_and_source_contour(self):
        x = tone(60)+tone(145)+tone(510)
        source = sel._metrics([clip({'bass': x})])[0]
        ref = goals(x)
        exact = sel.context(x, source, ref)
        self.assertEqual(exact['cost'], 0.)
        self.assertEqual(sel.context(.45*x, source, ref)['cost'], 0.)
        self.assertGreater(sel.context(x, source, goals(tone(1040)))['cost'], .15)
        moving = x.copy()
        moving[:len(x)//2] *= .05
        self.assertGreater(sel.context(moving, source, ref)['lowMotionErrorDb'], 5.)
        mono = np.repeat(x.mean(axis=1)[:, None], 2, axis=1)
        self.assertGreater(sel.context(mono, source, ref)['cost'], .12)

    def test_joint_shortlist_can_overrule_the_solo_winner(self):
        choices = {'bass':[tone(f) for f in (166, 50, 240, 70)],
                   'kick':[tone(f) for f in (320, 90, 210, 200)], 'pad':[tone(800)]}
        bank, results = {}, {}
        for role, sounds in choices.items():
            bank[role], results[role] = [], []
            for i, audio in enumerate(sounds):
                name = sel.identity(role, i)
                bank[role].append(spec(name))
                results[role].append(dict(id=name, gainDb=0., loss=.01*i, warnings=[]))
                np.save(self.folder/f'{name}-0.npy', audio)
        c = clip(dict(kick=tone(90), bass=tone(50), pad=tone(800)))
        picks, pairs = sel.choose(bank, results, [c], self.folder, goals(c['source']))
        self.assertEqual(len(pairs), 9)
        for k in ('kick', 'bass'):
            self.assertEqual(picks[k]['id'], k+'01')
            self.assertEqual(picks[k]['alternate']['name'], k+'00')
            self.assertNotIn(k+'03', [p[k] for p in pairs])
        self.assertEqual(pairs[0]['contexts'][0]['cost'], 0.)
        self.assertEqual(picks['pad']['name'], 'pad00')
        self.assertIsNone(picks['pad']['alternate'])

    def test_unavailable_role_cannot_win(self):
        c = clip({'lead': tone(220)})
        bank = {'lead':[spec('Quiet'), spec('Absent')]}
        response = ({'lead00':1.e-4*c['source']}, {'lead01':'Missing instrument'}, {})
        with patch.object(sel, 'audition', return_value=response):
            rows = sel.listen(self.folder, None, self.folder, bank, [c], lambda _:None)
        self.assertTrue(all(row['errors'] and 'loss' not in row for row in rows['lead']))
        self.assertEqual(sel.choose(bank, rows, [c], self.folder, goals(c['source'])), ({}, []))

    def test_partial_coverage_excluded(self):
        c = clip({'lead':tone(220)})
        bank = {'lead':[spec('Partial')]}
        audio = ({'lead00': c['source']}, {}, {})
        failure = ({}, {'lead00':'Silent audition'}, {})
        with patch.object(sel, 'audition', side_effect=[audio, failure]):
            rows = sel.listen(self.folder, None, self.folder, bank, [c, c], lambda _:None)
        self.assertEqual(len(rows['lead'][0]['trials']), 1)
        self.assertNotIn('loss', rows['lead'][0])

    def evaluate(self, dry, wet):
        c = clip({'lead':tone(220)})
        picks = {'lead':dict(**spec('Solo'), id='lead00', gainDb=0., fx=[])}
        np.save(self.folder/'lead00-0.npy', dry)
        output = {'leadfx0': dry*3., 'leadfx1': wet, 'leadfx2': tone(110.)}
        with patch.object(sel, 'audition', return_value=(output, {'leadfx3':'Failed'}, {})):
            results = sel.evaluate_fx(None, self.folder, [c], picks, goals(c['source']), lambda _:None)
        return picks['lead'], results['lead']

    def test_dry_beats_noop_worse_and_broken_effects(self):
        pick, rows = self.evaluate(tone(220), tone(440))
        self.assertTrue(rows['leadfx0']['errors'])
        self.assertLess(rows['leadfx1']['meanImprovement'], 0.)
        self.assertTrue(rows['leadfx3']['errors'])
        self.assertEqual(pick['fx'], [])
        self.assertEqual(pick['gainDb'], 0.)

    def test_wet_selection_is_level_matched(self):
        pick, rows = self.evaluate(tone(440), tone(220)*.5)
        self.assertTrue(rows['leadfx1']['selected'])
        self.assertEqual(pick['fx'], rows['leadfx1']['fx'])
        self.assertAlmostEqual(pick['gainDb'], 20*np.log10(2), places=4)

    def test_unsafe_effect_trim_excluded_even_if_tone_matches(self):
        for volume in (.01, 1000.):
            _, rows = self.evaluate(tone(440), tone(220)*volume)
            self.assertEqual(rows['leadfx1']['errors'], ['Unsafe effect trim'])
            self.assertNotIn('selected', rows['leadfx1'])

    def test_duck_measured_only_where_kick_exists_in_both_orders(self):
        backing = tone(75)
        full = clip({'kick':backing, 'bass':tone(220)}, section=4)
        solo = clip({'bass':tone(220)}, section=9)
        def probe(wl, folder, bpm, seconds, tracks):
            names = {row['name'] for row in tracks}
            self.assertEqual('kick' in names, 'bassfx1' in names)
            wet = {k:(tone(220) if k == 'bassfx1' else
                      tone(440) if k.startswith('bass') else backing) for k in names}
            return wet, {}, {}
        for index, clips in enumerate(([full, solo], [solo, full])):
            picks = {k:dict(**spec(k), id=k+'00', gainDb=0., fx=[]) for k in ('bass', 'kick')}
            d = self.folder/str(index)
            d.mkdir()
            np.save(d/f'kick00-{index}.npy', backing)
            for j in range(2):
                np.save(d/f'bass00-{j}.npy', tone(440))
            with patch.object(sel, 'audition', side_effect=probe):
                rows = sel.evaluate_fx(None, d, clips, picks, goals(full['source']), lambda _:None)
            row = rows['bass']['bassfx1']
            self.assertEqual(row['errors'], [])
            self.assertEqual([c['section'] for c in row['checks']], [4])
            self.assertEqual(picks['bass']['fx'][0]['type'], 'duck')


if __name__ == '__main__':
    unittest.main()
