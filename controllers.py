"""Source-conditioned controls. Audio operators act only on locally played stems.

The source is reduced to levels, discrete notes, coarse timing, width and
band envelopes. Professional excerpts determine the long-term spectral
bounds. The same transformation is applied on every phrase during inference.
"""
from common import *
import engine,separate4,pitched,lead_expression as le

def cuts(n,origin,seconds):
    edges=np.arange(origin%seconds,n/SR,seconds)*SR
    return np.unique(np.r_[0,np.rint(edges).astype(int),n].clip(0,n))

def powers(x,idx):
    z=np.mean(x**2,axis=1) if x.ndim==2 else x*x
    return np.add.reduceat(z,idx[:-1])/np.diff(idx)
def ld(p):return 10*np.log10(np.maximum(p,1e-12))
def centres(edges):return (edges[:-1]+edges[1:])*.5
def envelope(n,marks,v):
    return np.interp(np.arange(n),marks,v)
def interp_frames(z,src,t):
    return np.array([np.interp(t,src,col) for col in z.T]).T
def mean_power(z,marks):
    return np.add.reduceat(z,marks[:-1],axis=0)/np.diff(marks)[:,None]

def profile(x,marks):
    """Mean power per cell from both channels. Independent of source phase."""
    n=2400;hop=480;win=np.hanning(n)
    cells=np.lib.stride_tricks.sliding_window_view(np.pad(x,((n//2,n//2),(0,0))),n,axis=0)[::hop]
    f=np.fft.rfftfreq(n,1/SR)
    bins=np.searchsorted(f,[20,120,250,500,1200,2000,6000,16000])
    ps=np.zeros((len(cells),7))
    for j in range(0,len(cells),80):
        spec=np.mean(np.abs(np.fft.rfft(cells[j:j+80]*win,axis=-1))**2,1)
        ps[j:j+80]=np.add.reduceat(spec,bins,axis=1)[:,:7]
    edges=np.rint(marks/hop).astype(int).clip(0,len(ps)-1)
    edges[-1]=len(ps)
    table=np.vstack((np.zeros((1,7)),np.cumsum(ps,axis=0)))
    rows=table[np.maximum(edges[1:],edges[:-1]+1)]-table[edges[:-1]]
    return rows/np.maximum(np.diff(edges),1)[:,None]
def eq(x,marks,levels,edges=(120,250,500,1200,2000,6000),width=.14):
    """Complementary smooth crossovers, overlap-add with preserved DC at unity."""
    n=4800;h=n//2
    f=np.fft.rfftfreq(n,1/SR)
    shape=[];prev=0.
    for edge in [*edges,None]:
        l=1. if edge is None else .5-.5*np.sin(.5*np.pi*np.clip((f-edge)/(width*edge),-1,1))
        shape.append(l-prev);prev=l
    win=np.hanning(n+1)[:-1]
    padded=np.pad(x,((h,n),(0,0)),mode='reflect')
    center=np.arange(0,len(x)+h,h)
    channels=gain(interp_frames(levels,marks,center))
    y=np.zeros_like(padded)
    for j in range(0,len(center),32):
        ix=center[j:j+32,None]+np.arange(n)
        fft=np.fft.rfft(padded[ix]*win[None,:,None],axis=1)
        block=np.fft.irfft(fft*(channels[j:j+32]@shape)[:,:,None],axis=1)
        y[ix[::2]]+=block[::2]
        y[ix[1::2]]+=block[1::2]
    return y[h:h+len(x)]
def pan(y):
    return db(rms((y[:,0]-y[:,1])*.5)/max(1.e-10,rms(y)))
def space(parts,source,period,strength):
    mix=sum(parts.values())
    need=float(np.clip(pan(source)-pan(mix),-10.,15.))
    z=dict(parts)
    if need>1:
        # A band-limited stereo delay return derived entirely from the instruments.
        src=parts['lead']+.58*parts['pad']+.18*parts['drums']+.12*parts['hats']
        lr=np.mean(src,1)
        send=np.zeros_like(src)
        for d,l,r in [(.081,.25,-.08),(.147,-.12,.30),(.356,.15,-.16),(.75,.34,.035),(1.5,.04,.21),(2.25,.12,.02)]:
            off=round(period*d*SR)
            if 0<off<len(lr):send[off:]+=(lr[:-off,None]*[l,r])
        send=eq(send,[0],np.array([[-22,-4,-12.]]),(280,4600),.45)
        r=min(.185,float(gain(pan(source)))*1.16)*(1.-np.exp(-need/4))
        send*=r*rms(mix)/max(1.e-7,rms(send))
        z['residual']=parts['residual']+strength*send
    return z

def band_goal(a,ref,amount):
    # Aim just inside the local professional envelope, retaining source color.
    samples=np.array(ref['bands'])
    low,high=np.min(samples,0),np.max(samples,0)
    tolerance=np.array([1.8,1.35,2.5,2.5,2.35,2.6,3.5])
    desired=np.clip(a,low-tolerance,high+tolerance)
    delta=np.clip(desired[0]-desired[1],min(ref['bass'])-.65,max(ref['bass'])+.65)-(desired[0]-desired[1])
    desired[:2]+=delta*np.array([.49,-.51])
    return a+np.clip(desired-a,-17,17)*amount

def local_colors(a,b,idx,ref,cfg):
    p=profile(a,idx); q=profile(b,idx)
    ra=ld(p.mean(0)/p.sum(1).mean());rb=ld(q.mean(0)/q.sum(1).mean())
    overall=band_goal(ra,ref,cfg.get('color',1.))
    # Compare short sections to the professional envelope only where active.
    span=max(2,round(ref['span']*SR/np.median(np.diff(idx))))
    centres0=[];changes=[]
    for j in range(0,len(p),max(1,span//3)):
        sl=slice(max(j-span//2,0),j+span//2)
        c=p[sl].mean(0)
        if c.sum()<p.sum(1).mean()*.025: continue
        col=ld(c/c.sum())
        centres0.append(j)
        changes.append(band_goal(col,ref,cfg.get('color',1.))-col)
    residual=np.zeros_like(q)
    if changes:
        residual=interp_frames(np.array(changes),centres0,np.arange(len(q)))-(overall-ra)
    move=ld(p/p.mean(0).clip(1.e-8))-ld(q/q.mean(0).clip(1.e-8))
    movement=np.clip(move,-16,10)*cfg.get('shape',1.)
    overall=np.clip(overall-rb,-19.,14.)
    return np.clip(overall[None,:]+movement+.78*residual,-25.,17.)
def expression(x,t,idx,cfg):
    mix=sum(x.values())
    def desc(y):
        h=powers(y,idx)
        energy=ld(h/h.mean())
        side=ld(powers(.5*(y[:,0]-y[:,1]),idx)/h.mean())
        return energy,side
    a,w=desc(t);b,v=desc(mix)
    change=np.clip(a-b,-19,7.5)*cfg['feel']
    width=np.clip(w-v-change,-8,8)*cfg['width']
    side_gain=envelope(len(t),centres(idx),gain(width)-1)
    g=envelope(len(t),centres(idx),gain(change))
    # Cap local side energy in bass and focus ambience on melodic buses.
    out={}
    for k,y in x.items():
        m=np.mean(y,axis=1)
        r={'lead':1,'pad':1,'bass':.14,'hats':.6,'drums':.22,'residual':1}.get(k,1)
        out[k]=(y+(y-m[:,None])*(r*side_gain[:,None]))*g[:,None]
    return out

def role_mix(x,t,grid,idx,amount,parts):
    """Combine native vs estimated role levels with local relative accents."""
    y=sum(x.values())
    z={}
    for k in ROLES:
        a,b=parts[k],x[k]
        if min(rms(a),rms(b))<1.e-8:
            z[k]=b;continue
        adjustment=float(db(rms(a)/rms(t))-db(rms(b)/rms(y)))
        span=powers(a,idx);played=powers(b,idx)
        local=ld(span/span.mean())-ld(played/played.mean())
        active=np.clip(played/played.mean()*2.,0,1)
        level=np.clip(adjustment,-12,6.)+.54*np.clip(local,-7.,6.)*active
        z[k]=b*envelope(len(y),centres(idx),gain(np.round(level*4)/4*amount))[:,None]
    return dict(z,residual=x['residual'])

def harmonics(x,t,grid,strength):
    """Event-wise, narrow, rounded harmonic EQ on the played notes only."""
    y=sum(x.values())
    src,can=engine.extract(t,grid),engine.extract(y,grid)
    left=pitched.extract(t/src.rms,bpm=grid.bpm,origin=grid.origin)['melody']
    right=pitched.extract(y/can.rms,bpm=grid.bpm,origin=grid.origin)['melody']
    n=1920;hop=480
    w=np.sqrt(np.hanning(n+1)[:-1])
    f=np.fft.rfftfreq(n,1/SR)
    curves={}
    for i,j in pitched.pairs(left,right):
        aa=le._measure(src,left,i,4);bb=le._measure(can,right,j,4)
        if aa is None or bb is None:continue
        diff=np.clip(np.round((aa[0]-bb[0])*2)/2,-14,5)*strength
        hz=440*2**((right[j,2]-69)/12)
        s=right[j,0]
        response=sum(d*np.exp(-.5*((f-h*hz)/(35+4*h))**4) for h,d in enumerate(diff,2))
        for k in range(max(0,round(s*SR/hop)-4),min((len(y)-1)//hop+1,round(s*SR/hop)+19)):
            u=k*hop/SR-s
            a=np.sin(.5*np.pi*np.clip(min((u+.035)/.033,(.175-u)/.048),0.,1.))**2
            curves[k]=curves.get(k,0.)+a*response
    out=dict(x)
    for role in ['lead','pad','drums','residual']:
        v=np.pad(x[role],((n//2,n//2),(0,0)),mode='reflect')
        q=v.copy()
        for k,delta in curves.items():
            sl=slice(k*hop,k*hop+n)
            m=np.fft.rfft(v[sl]*w[:,None],axis=0)
            q[sl]+=.5*np.fft.irfft(m*(gain(delta)-1)[:,None],axis=0)*w[:,None]
        out[role]=q[n//2:-n//2]
    return out

def punctuation(x,t,grid,amount):
    """Broad attack and decay differences control the played percussion."""
    y=sum(x.values())
    a=engine.spectro(t/rms(t),grid)[2];b=engine.spectro(y/rms(y),grid)[2]
    env=np.zeros((len(y)//480+1,3))
    for j,((at,aa,_),(bt,ba,_)) in enumerate(zip(a,b)):
        pairs={v:u for u,v in engine.match(at,bt,10)}
        for i,on in enumerate(bt):
            delta=np.clip(aa[pairs[i]]-ba[i],-4.,4.) if i in pairs else -5.
            k=round(on*.005*SR/480)
            if 2<=k<=len(env)-8:env[k-2:k+8,j]+=np.round(delta*2)/2*np.array([.05,.45,1,1,1,.95,.7,.42,.15,.05])
    z=dict(x)
    for role,band in [('drums',1),('hats',2),('bass',0)]:
        adjust=env[:,band]
        if role=='drums':adjust=.67*adjust+.33*env[:,0]
        z[role]=x[role]*envelope(len(t),np.arange(len(env))*480,gain(np.clip(adjust,-6,5)*amount))[:,None]
    return z

def correct(x,t,plan,pros,cfg,parts=None):
    """One bounded feedback step. Each controller may be bypassed independently."""
    check(t)
    require(set(x)==set(ALL) and all(check(v).shape==t.shape for v in x.values()),'Mismatched parts')
    require(set(cfg)<=set('bass roles voices eq color shape hits feel width room partials restraint'.split()),'Unknown control')
    require(all(type(v) in (int,float) and 0<=v<=1.5 for v in cfg.values()),'Control outside safe range')
    require(np.isfinite(plan['bpm']) and plan['bpm']>0 and np.isfinite(plan['origin']) and
            type(plan['beats_per_bar']) is int and 2<=plan['beats_per_bar']<=12,'Invalid beat grid')
    require(rms(t)>1.e-7 and rms(sum(x.values()))>1.e-7,'Empty mix or reference')
    grid=engine.Grid(plan['bpm'],plan['origin'],plan['beats_per_bar'])
    idx=cuts(len(t),grid.origin,grid.beat/4)
    z=dict(x)
    if cfg.get('roles',0):
        if parts is None:parts=separate4.separate(t,bpm=grid.bpm,origin=grid.origin)
        z=role_mix(z,t,grid,idx,cfg['roles'],parts)
    if cfg.get('bass',0):
        import lowend
        z=lowend.process(z,t,plan,cfg['bass'])
    if cfg.get('room',0):z=space(z,t,grid.beat,cfg['room'])
    if cfg.get('voices',0):
        import voicing
        z=voicing.process(z,t,plan,cfg['voices'])
    if cfg.get('hits',0):z=punctuation(z,t,grid,cfg['hits'])
    if cfg.get('eq',0):
        levels=local_colors(t,sum(z.values()),idx,pros,cfg)*cfg['eq']
        z={k:eq(v,centres(idx),levels) for k,v in z.items()}
    if cfg.get('partials',0):z=harmonics(z,t,grid,cfg['partials'])
    if cfg.get('feel',0) or cfg.get('width',0):
        z=expression(z,t,idx,{'feel':cfg.get('feel',0.),'width':cfg.get('width',0.)})
    if cfg.get('restraint',0):
        # Return bus never dominates the direct five instruments.
        room=z['residual'];size=rms(room)/max(1.e-7,rms(sum(z[k] for k in ROLES)))
        z['residual']=room*min(1.,.225/max(size,1.e-7))
    return z
