"""Synthetic, transposed note substitutions with arbitrary timing."""
from copy import deepcopy
import unittest
import numpy as np

if __package__:
    from . import voicing as v
else:
    import voicing as v


def event(key, start=.123, duration=.87):
    return dict(start=start, duration=duration, velocity=.76, key=key)


def wave(note, phase=0., n=58119):
    t = np.arange(n)/v.SR-note["start"]
    envelope = np.clip(95*np.minimum(t, note["duration"]-t),0.,1.)
    angle = t*(2*np.pi*440*2**((note["key"]-69)/12))
    return (envelope*np.sin(angle+phase))[:,None]*np.array([1.,.89])


def fixture(shift=0):
    plan = dict(notes=dict(lead=[event(72+shift,.31,.48)],
                           pad=[event(k+shift) for k in (54,58,61)]))
    x = {k:np.zeros((58119,2)) for k in v.common.ALL}
    x["bass"] += .13*wave(event(36+shift,0.,1.2))
    x["pad"] += .11*wave(event(54+shift))+.10*wave(event(61+shift))
    x["pad"] += .09*wave(event(57+shift))
    y = (x["bass"]+.11*wave(event(54+shift))+.10*wave(event(61+shift))
         +.09*wave(event(58+shift))+.21*wave(plan["notes"]["lead"][0],1.19))
    return x,y,plan


def strength(x,key):
    t = np.arange(len(x))/v.SR
    w = np.hanning(len(x))
    p = np.exp(2j*np.pi*t*440*2**((key-69)/12))
    return 2*abs(np.sum(x[:,0]*w*p))/w.sum()


class Voicing(unittest.TestCase):
    def test_missing_and_excess(self):
        for shift in (0,5,-4):
            x,y,plan = fixture(shift)
            out = v.process(x,y,plan)
            self.assertGreater(strength(out["lead"],72+shift),.023)
            self.assertGreater(strength(out["pad"],58+shift),.016)
            self.assertLess(strength(out["pad"],57+shift),.08)
            self.assertAlmostEqual(strength(out["pad"],54+shift),
                                   strength(x["pad"],54+shift),delta=.002)
            self.assertLess(np.abs(out["lead"]).max(),.15)

    def test_event_edges_and_untouched_stems(self):
        x,y,plan = fixture()
        orig = deepcopy(x)
        out = v.process(x,y,plan)
        for k in out:
            self.assertFalse(np.shares_memory(out[k],x[k]))
            np.testing.assert_array_equal(orig[k],x[k])
            if k not in ("lead","pad"):
                np.testing.assert_array_equal(orig[k],out[k])
        self.assertFalse(out["lead"][:round(.31*v.SR)].any())
        self.assertFalse(out["lead"][round(.79*v.SR):].any())

    def test_bypass_correct_and_silent(self):
        x,y,plan = fixture()
        for output in [v.process(x,y,plan,0.), v.process(x,3.1*sum(x.values()),plan),
                       v.process(x,y*0.,plan),v.process(x,y,dict(notes={}))]:
            for k in x:
                np.testing.assert_array_equal(x[k],output[k])

    def test_linear_amount_and_holdout_independence(self):
        x,y,plan = fixture()
        a = v.process(x,y,plan)
        plan["sections"] = [dict(start=.2,end=1.,holdout=True)]
        b = v.process(x,y,plan,.5)
        for k in ("lead","pad"):
            np.testing.assert_allclose(.5*(a[k]+x[k]), b[k], atol=1.e-12)

    def test_source_polarity_and_channel_order(self):
        x,y,plan = fixture()
        a = v.process(x,y,plan)
        b = v.process(x,-.24*y[:,::-1],plan)
        for k in ("lead","pad"):
            np.testing.assert_allclose(a[k],b[k],atol=1.e-12)

    def test_unplanned_notes_are_not_created(self):
        x,y,plan = fixture()
        plan["notes"]["lead"] = [event(85,.2,.42)]
        out = v.process(x,y,plan)
        self.assertFalse(out["lead"].any())

    def test_input_checks(self):
        x,y,plan = fixture()
        for amount in (-.1, np.nan, 2.1):
            with self.assertRaises(ValueError):
                v.process(x,y,plan,amount)
        with self.assertRaises(ValueError):
            v.process(x,y[:-10],plan)
        plan["notes"]["lead"][0]["start"] = -2
        with self.assertRaises(ValueError):
            v.process(x,y,plan)


if __name__ == "__main__":
    unittest.main()
