"""End-to-end contracts on disposable recordings. No dependency on an existing project."""
from common import *
from assessment import decision,prefer,training_feedback
from tuning import propose,verify_history
from reproduce import options,main
from session import stage,training_grid,unstage
from mix import master,meters
from tempfile import TemporaryDirectory
from contextlib import redirect_stderr
import io,unittest

def result(n,goal=False):
    return dict(start=0.,holdout=False,totals=dict.fromkeys(TARGETS,n),scores={'bass':n*.15},
                gates=[{'passed':goal,'id':'sustain'}],targetsMet=goal,status='graded')

class Policy(unittest.TestCase):
    def test_rollback(self):
        a,b=result(50.),result(69.)
        self.assertTrue(prefer([b],[a]))
        self.assertFalse(prefer([a],[b]))
        self.assertFalse(prefer([b],[b]))
        self.assertFalse(prefer([dict(b,status='preview')],[a]))
        self.assertFalse(prefer([b],[result(99.,True)]))
        self.assertTrue(prefer([result(99.,True)],[b]))
    def test_validation_banned(self):
        r=result(77.)
        test=dict(r,holdout=True)
        for fn in (training_feedback,decision):
            with self.assertRaises(ValueError):fn([r,test])
        with self.assertRaises(ValueError):prefer([dict(r,start=1.)],[r])
    def test_policy_uses_losses_and_native_numbers(self):
        f=training_feedback([result(35.)])
        self.assertIn('sustain',f['failed'])
        seen=set()
        for n in range(2,10):
            name,cfg=propose(f,n,max(0,n-4))
            self.assertTrue(all(type(z) in (int,float) and 0<=z<=1.5 for z in cfg.values()))
            self.assertLessEqual(cfg.get('bass',0),1.)
            self.assertGreater(cfg['color'],1.)
            seen.add(name)
        self.assertEqual(len(seen),7)
        g=dict(f,losses={'drums':.97,'attack':.9})
        self.assertIn('Percussion',propose(g,4)[0])
        self.assertIn('Low end',propose(f,4)[0])
    def test_contiguous_holdout(self):
        for duration in (4.,8.,27.,104.,282.3):
            p=dict(bpm=143.,origin=.22,beats_per_bar=5,sections=[])
            w=training_grid(p,duration)
            self.assertEqual(w[0]['start'],0)
            self.assertEqual(w[-1]['end'],duration)
            self.assertTrue(all(i['end']==j['start'] for i,j in zip(w,w[1:])))
            self.assertTrue(any(not s['holdout'] for s in w))
            self.assertEqual(any(s['holdout'] for s in w),duration>=8)
    def test_bad_command(self):
        for args in [[],['--resume','--bpm','105'],['--resume','--max-passes','0'],
                     ['--source','clip','--references','only'],['--resume','--port','-1']]:
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                options(['--out','run',*args])

class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.folder=self.path/'take'
        self.audio=[]
        t=np.arange(4*SR)/SR
        for freq in [211,305,441,502]:
            f=self.path/(str(freq)+'.wav')
            write(f,.1*np.column_stack((np.sin(2*np.pi*freq*t),np.cos(2*np.pi*freq*t))))
            self.audio.append(f)
    def test_snapshot_and_changes(self):
        src,*r=self.audio
        stage(self.folder,src,r)
        x,ref,m=unstage(self.folder)
        np.testing.assert_array_equal(read(src),x)
        self.assertEqual(len(ref),3)
        with self.assertRaises(ValueError):stage(self.folder,src,r)
        shutil.copyfile(src,self.folder/'inputs/reference-1.wav')
        with self.assertRaises(ValueError):unstage(self.folder)
    def test_duplicates_and_silence(self):
        a,b,c,_=self.audio
        with self.assertRaises(ValueError):stage(self.folder,a,[a,b])
        with self.assertRaises(ValueError):stage(self.folder,a,[b])
        write(c,np.zeros((4*SR,2)))
        with self.assertRaises(ValueError):stage(self.folder,a,[b,c])
    def test_locked_resume_and_overwrite(self):
        src,*r=self.audio
        stage(self.folder,src,r)
        Status(self.folder).update('Complete','Frozen',finished=True)
        before=digest(self.folder/'status.json')
        for opts in (['--resume'],['--source',str(src),'--references',*map(str,r)]):
            with self.assertRaises(ValueError):main(options(['--out',str(self.folder),*opts]))
        self.assertEqual(digest(self.folder/'status.json'),before)
    def test_reject_invalid_journal(self):
        folder=self.folder
        dump(folder/'plan.json',{})
        h=write(folder/'passes/1/render.wav',read(self.audio[0]))
        dump(folder/'native.json',dict(analysis=digest(folder/'plan.json'),wav=h,assets={}))
        s=dict(passes=[])
        verify_history(folder,s)
        with self.assertRaises(ValueError):verify_history(folder,dict(s,selected=8))
        dump(folder/'plan.json',dict(bpm=120))
        with self.assertRaises(ValueError):verify_history(folder,s)
    def test_integer_reconstruction_and_tamper(self):
        stems={k:read(self.audio[i%4])*.3 for i,k in enumerate(ALL)}
        print_stems(self.folder,stems)
        y,x=verified(self.folder)
        np.testing.assert_array_equal(y,sum(x.values()))
        shutil.copyfile(self.audio[0],self.folder/'Stems/bass.wav')
        with self.assertRaises(ValueError):verified(self.folder)
    def test_broadcast_and_true_peak(self):
        parts={k:np.zeros((SR,2)) for k in ALL}
        parts['lead'][10000:10300]=np.tile([[1.,1.],[1.,1.],[-1.,-1.],[-1.,-1.]],(75,1))
        for fn in (lambda v:print_stems(self.folder,v),lambda v:master(v,-14.)):
            with self.assertRaises(ValueError):fn(dict(parts,bass=parts['bass'][:1]))
        self.assertLess(meters(sum(master(parts,-12.).values()))['truePeakDb'],-1.)

if __name__=='__main__':unittest.main()
