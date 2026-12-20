"""Audio I/O and atomic run records for the headless production pipeline."""
import datetime,hashlib,json,os,shutil,sys,subprocess,wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'metrics'))
SR=48000
ROLES=('lead','pad','bass','drums','hats')
ALL=(*ROLES,'residual')
TARGETS={'music':95,'feel':90,'sound':90,'production':90}

def require(b,msg):
    if not b: raise ValueError(msg)
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def dump(path,doc):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,ensure_ascii=True,allow_nan=False,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n',encoding='utf8')
    os.replace(tmp,path)
def executable(name,option=None):
    value=option or os.environ.get(name.upper()+'_EXE') or shutil.which(name)
    if not value or not Path(value).is_file():raise FileNotFoundError(f'Provide --{name}, {name.upper()}_EXE or install {name} on PATH.')
    return Path(value).resolve()
def rms(x):return float(np.sqrt(np.mean(x*x)))
def db(x):return 20*np.log10(np.maximum(x,1.e-10))
def gain(x):return 10**(np.asarray(x)/20.)
def check(x,minimum=1):
    require(isinstance(x,np.ndarray) and x.ndim==2 and x.shape[1]==2 and len(x)>=minimum and np.isfinite(x).all(),'Expected finite stereo at 48 kHz')
    return x
def read(path,ffmpeg=None):
    path=Path(path).resolve()
    require(path.is_file(),'Missing audio '+str(path))
    try:
        with wave.open(str(path),'rb') as q:
            if q.getframerate()!=SR or q.getnchannels() not in (1,2) or q.getsampwidth() not in (2,3,4):raise wave.Error()
            raw=q.readframes(q.getnframes())
            n=q.getsampwidth()
            if len(raw)!=q.getnframes()*q.getnchannels()*n:raise ValueError('Truncated WAV')
            if n==3:
                z=np.frombuffer(raw,'u1').reshape(-1,3).astype('i4')
                x=((z[:,0]<<8)|(z[:,1]<<16)|(z[:,2]<<24))/2147483648.
            else:x=np.frombuffer(raw,'<i'+str(n))/float(2**(8*n-1))
            x=x.reshape(-1,q.getnchannels())
            if x.shape[1]==1:x=np.repeat(x,2,axis=1)
    except (wave.Error,EOFError):
        command=[str(executable('ffmpeg',ffmpeg)),'-nostdin','-v','error','-protocol_whitelist','file,pipe','-i',str(path),'-map','0:a:0','-ac','2','-ar',str(SR),'-f','f32le','pipe:1']
        out=subprocess.run(command,capture_output=True,timeout=300)
        require(out.returncode==0,'Audio decode failed for '+path.name+' '+out.stderr.decode(errors='replace')[:160])
        x=np.frombuffer(out.stdout,'<f4').astype(float).reshape(-1,2)
    return check(x)
def pcm(x):return np.rint(x*8388608.)/8388608.
def write(path,x):
    check(x)
    require(np.min(x)>=-1 and np.max(x)<1.-.5/8388608,'24-bit overflow in '+Path(path).name)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    with wave.open(str(tmp),'wb') as o:
        o.setparams((2,3,SR,len(x),'NONE','PCM'))
        for j in range(0,len(x),SR*5):
            o.writeframesraw((x[j:j+SR*5]*8388608).round().astype('<i4').view('u1').reshape(-1,4)[:,:3].tobytes())
    os.replace(tmp,path)
    return digest(path)
def print_stems(folder,stems):
    require(set(stems)==set(ALL),'Expected five roles and a return')
    require(len({check(v).shape for v in stems.values()})==1,'Mismatched stem lengths')
    y=pcm(sum(stems.values()))
    x={k:pcm(stems[k]) for k in ROLES}
    x['residual']=y-sum(x.values())
    require(np.array_equal(y,sum(x.values())) and rms(y)>1.e-6,'Bad stem reconstruction')
    h=write(folder/'render.wav',y)
    hashes={k:write(folder/'Stems'/(k+'.wav'),v) for k,v in x.items()}
    dump(folder/'Stems/manifest.json',dict(renderSha256=h,parts={k:dict(sha256=hashes[k]) for k in ROLES},residualSha256=hashes['residual'],method='Wavelength instrument capture with linked mix processing'))
    return y,x
def verified(folder):
    meta=load(folder/'Stems/manifest.json')
    file=folder/'render.wav'
    require(digest(file)==meta['renderSha256'],'Changed render')
    y=read(file)
    x={}
    for k in ALL:
        f=folder/'Stems'/(k+'.wav')
        want=meta['residualSha256'] if k=='residual' else meta['parts'][k]['sha256']
        require(digest(f)==want,'Changed stem '+k)
        x[k]=read(f)
    require(np.array_equal(y,sum(x.values())),'Inconsistent mix')
    return y,x
def spectrum(x):
    size=8192
    ids=np.arange(0,len(x)-size+1,max(size//2,len(x)//240))
    w=np.hanning(size)
    p=np.zeros(size//2+1)
    for k in ids:p+=np.mean(np.abs(np.fft.rfft(x[k:k+size]*w[:,None],axis=0))**2,axis=1)
    p/=max(len(ids),1)*size*np.sum(w*w)/2
    f=np.fft.rfftfreq(size,1/SR)
    return np.round([10*np.log10(1.e-12+np.mean(p[np.abs(f-fc)<max(4.,.052*fc)])) for fc in np.geomspace(30,16000,96)],2).tolist()

class Status:
    def __init__(self,folder,title=None):
        self.folder=Path(folder)
        self.path=self.folder/'status.json'
        self.data=load(self.path) if self.path.exists() else dict(title=title or self.folder.name,started=utc(),events=[],passes=[],targets=TARGETS,finished=False)
    def update(self,phase,detail,**kwargs):
        now=utc()
        self.data.update(kwargs,phase=phase,detail=detail,updated=now)
        self.data['events'].append(dict(time=now,phase=phase,detail=detail))
        dump(self.path,self.data)
        print(now[11:19],phase,detail,flush=True)
