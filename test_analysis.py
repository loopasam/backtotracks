"""Unseen synthetic arrangements. No dependency on any example project."""
import json
import unittest

import numpy as np

from analysis import analyze, SR


def fixture(bpm=119., meter=4, root=38, bars=4, intro=.33):
    rng=np.random.default_rng(13)
    period=60/bpm
    x=np.zeros(round((intro+period*meter*bars)*SR))
    def add(at,length,signal):
        i=round(at*SR)
        view=x[i:i+round(length*SR)]
        t=np.arange(len(view))/SR
        view+=signal(t)
    def note(at,length,key,amp):
        hz=440*2**((key-69)/12)
        add(at,length,lambda t: amp*np.sin(2*np.pi*hz*t)*np.minimum(
            1,np.minimum(t,length-t)*100))
    if intro>.24:note(.035,.17,root+38,.24)
    for j in range(meter*bars):
        at=intro+j*period
        b=j%meter
        key=root+[0,5,2,7][(j//meter)%4]
        if b==0:
            note(at+.024,period*meter-.09,key,.19)
            for d in (12,16,19):note(at+.02,period*meter-.11,key+d,.105)
        note(at+.01,period*.45,key+34,.29)
        if b==0 or (meter==4 and b==2):
            add(at,.15,lambda t:1.3*np.exp(-t*26)*np.sin(2*np.pi*(52*t+1.25*(1-np.exp(-t*58)))))
        else:
            add(at,.15,lambda t:np.exp(-t*30)*(.63*np.sin(2*np.pi*185*t)+.4*rng.normal(size=len(t))))
        add(at+period/2,.1,lambda t:.19*np.exp(-t*55)*np.diff(rng.normal(size=len(t)+1)))
    return np.column_stack((x,.68*x))


class AnalyzerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=fixture()
        cls.z=analyze(cls.x)

    def test_clock(self):
        for tempo,meter,key in [(78,4,33),(143,3,40),(119,4,38)]:
            with self.subTest(bpm=tempo):
                r=analyze(fixture(tempo,meter,key))
                self.assertAlmostEqual(r['bpm'],tempo,delta=.35)
                self.assertEqual(r['beats_per_bar'],meter)
                self.assertAlmostEqual(r['origin'],.33,delta=.04)
                self.assertGreater(r['diagnostics']['confidence'],.45)
                self.assertEqual(r['notes']['bass'][0]['key'],key)
                self.assertIn(key+34,[v['key'] for v in r['notes']['lead']])

    def test_pickup_harmony_and_drums(self):
        notes=self.z['notes']
        self.assertLess(notes['lead'][0]['start'],.1)
        self.assertEqual(notes['lead'][0]['key'],76)
        self.assertTrue({50,54,57}.issubset({n['key'] for n in notes['pad'] if n['start']<1.}))
        self.assertEqual([n['key'] for n in notes['drums'][:4]],[36,38,36,38])
        self.assertGreaterEqual(len(notes['hats']),13)
        self.assertTrue({n['key'] for n in notes['hats']}<={42,44})

    def test_contract(self):
        json.dumps(self.z,allow_nan=False)
        end=len(self.x)/SR
        prev=0.
        for v in self.z['sections']:
            self.assertEqual(v['start'],prev)
            self.assertGreater(v['end'],prev)
            prev=v['end']
        self.assertAlmostEqual(prev,end,places=5)
        for role,seq in self.z['notes'].items():
            self.assertTrue(seq,role)
            for n in seq:
                self.assertTrue(0<=n['start']<end)
                self.assertTrue(0<n['duration']<=end-n['start']+.000002)
                self.assertTrue(0<=n['key']<=127)
                self.assertTrue(.2<=n['velocity']<=.95)

    def test_gain_and_channel_invariance(self):
        r=analyze(-.04*self.x[:,::-1])
        for k in ('notes','bpm','origin','beats_per_bar'):
            self.assertEqual(self.z[k],r[k])

    def test_hints(self):
        r=analyze(self.x,117.4,5)
        self.assertEqual((r['bpm'],r['beats_per_bar']),(117.4,5))
        self.assertTrue(r['diagnostics']['meterSupplied'])
        self.assertTrue(r['diagnostics']['tempoSupplied'])

    def test_sparse_tone(self):
        t=np.arange(SR//2)/SR
        y=np.column_stack([np.sin(2*np.pi*440*t)]*2)
        r=analyze(y)
        self.assertLess(r['diagnostics']['confidence'],.2)
        self.assertTrue(r['diagnostics']['warnings'])
        self.assertFalse(r['notes']['drums'])
        self.assertFalse(r['notes']['pad'])

    def test_invalid(self):
        for seq in (self.x[:12],self.x[:,0],np.zeros((SR,2)),np.ones((SR,2)),self.x[:SR]*np.nan):
            with self.assertRaises(ValueError):analyze(seq)
        for bpm,m in ((True,None),(299.1,1),(float('nan'),4),(0,4),(None,True)):
            with self.assertRaises(ValueError):analyze(self.x,bpm,m)


if __name__=='__main__':
    unittest.main()
