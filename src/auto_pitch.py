"""Song-wide pitch choice and local octave tracking. All contours use 10 ms frames."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d


def repair(raw):
    f=np.array(raw,dtype=np.float32,copy=True)
    if f.ndim!=1 or not np.isfinite(f).all() or (f<0).any():
        raise ValueError('Invalid pitch track')
    m=median_filter(f,size=3)
    bad=(f>0)&(m>0)&((f>m*1.65)|(m>f*1.65))
    f[bad]=m[bad]
    edges=np.diff(np.r_[1,f>0,1].astype(int))
    for a,b in zip(np.where(edges<0)[0],np.where(edges>0)[0]):
        if a and b<len(f) and b-a<=2 and abs(np.log2(f[a-1]/f[b]))<.09:
            f[a:b]=np.geomspace(f[a-1],f[b],b-a+2)[1:-1]
    idx=np.flatnonzero(f>0)
    if len(idx)<12:
        return f
    notes=12*np.log2(f[idx]/440.)
    center=np.median(notes)
    jumps=np.zeros(len(f))
    transitions=(np.abs(np.abs(np.diff(notes))-12)<2.6)&(np.diff(idx)<=6)
    jumps[idx[1:][transitions]]=1
    # A single large vocal leap is legitimate. Look for rapid repetitive toggles.
    activity=uniform_filter1d(jumps,size=500,mode='constant')*500
    hot=idx[activity[idx]>=1.9]
    for part in np.split(hot,np.flatnonzero(np.diff(hot)>16)+1):
        if len(part)<3:
            continue
        n=12*np.log2(f[part]/440.)
        paths=n[:,None]+np.array([0,12,-12])
        # Preserve vibrato and glides by changing only the octave.
        prior=.002*(paths-center)**2+np.array([0,.145,.145])
        prior[:,1:]+=np.where(np.abs(paths[:,1:]-center)>9,10,0)
        cost=prior[0]
        trace=[]
        for i in range(1,len(n)):
            delta=np.abs(paths[i,:,None]-paths[i-1])
            trans=cost+np.minimum(delta,12)**1.45*(.17 if part[i]-part[i-1]<=3 else .048)
            cost=prior[i]+trans.min(1)
            trace.append(trans.argmin(1))
        state=int(cost.argmin())
        for i in range(len(n)-1,-1,-1):
            f[part[i]]*=(1,2,.5)[state]
            if i:
                state=trace[i-1][state]
    return f


def key_plan(f):
    # Keep the backing within five semitones and enforce harmonic alignment.
    v=f[(f>=70)&(f<=1000)]
    if len(v)<100:
        return [{'voice':0,'backing':0,'score':0.0}]
    scores=[]
    for octave in (-12,0,12):
        for back in range(-5,6):
            step=octave+back
            p=v*2**(step/12)
            low=np.maximum(0,12*np.log2(246/p))
            high=np.maximum(0,12*np.log2(p/610))
            score=(1.5*np.sqrt(np.mean(low**2))+1.6*np.sqrt(np.mean(high**2))+
                   .12*abs(12*np.log2(np.median(p)/385))+.13*abs(back)+.012*abs(octave))
            scores.append(dict(voice=step,backing=back,score=round(float(score),4),
                               below200=round(float(np.mean(p<200)),4),above650=round(float(np.mean(p>650)),4)))
    return sorted(scores,key=lambda r:r['score'])


def stats(raw,f):
    def flips(x):
        v=(x[1:]>0)&(x[:-1]>0)
        return int(np.sum(np.abs(np.abs(12*np.log2(x[1:][v]/x[:-1][v]))-12)<2.6))
    return dict(octave_changes=int(np.sum((raw>0)&(f>0)&((f>raw*1.7)|(raw>f*1.7)))),
                gap_frames=int(np.sum((raw==0)&(f>0))),raw_jumps=flips(raw),remaining_jumps=flips(f))


def track(vocals, version):
    """Extract RMVPE in overlapping blocks aligned to the source timeline."""
    from engine import converter, checked, RATE
    import soundfile as sf
    from scipy.signal import resample_poly, butter, sosfiltfilt
    vc,_,_=converter('mambo',version)
    pipe=vc.pipeline
    if not hasattr(pipe,'model_rmvpe'):
        from infer.rmvpe import RMVPE
        pipe.model_rmvpe=RMVPE(str(checked('pitch/rmvpe.pt')),pipe.is_half,pipe.device)
    x,sr=sf.read(vocals,dtype='float32',always_2d=True)
    if sr!=RATE:
        raise ValueError(sr)
    frames=(len(x)+440)//441
    y=resample_poly(x.mean(1),160,441)
    y=sosfiltfilt(butter(5,48,fs=16000,btype='highpass',output='sos'),y).astype('float32')
    raw=np.zeros(frames,dtype='float32')
    for i in range(0,frames,3000):
        a,b=max(0,i-120),min(frames,i+3120)
        end=min(i+3000,frames)
        f=pipe.model_rmvpe.infer_from_audio(y[a*160:b*160],thred=.03)
        raw[i:end]=f[i-a:end-a]
    return raw


def choose(scores, preset):
    """Keep the voice and accompaniment in the same key, including octave options."""
    if preset.get('original_key'):
        return next(c for c in scores if c['voice']==0)
    for field, option in [('voice','vocal_shift'),('backing','key')]:
        if option in preset:
            choice=next((c for c in scores if c[field]==preset[option]),None)
            if choice is None:
                raise ValueError('无法匹配指定调性，请检查音源中是否有足够的人声')
            return choice
    return scores[0]


def auto_convert(stems,project,preset,raw=None):
    from mambo_take import render_voice
    from studio import save
    if raw is None:
        raw=track(stems/'vocals.wav',preset['version'])
    f=repair(raw)
    scores=key_plan(f)
    choice=choose(scores,preset)
    np.save(project/'f0_raw.npy',raw)
    np.save(project/'pitch_hz.npy',f)
    report=dict(selected=choice,candidates=scores,**stats(raw,f))
    save(project/'pitch.json',report)
    print('人声与伴奏移调（半音）',choice['voice'],choice['backing'],flush=True)
    info,cuts=render_voice(stems,project,f,preset,choice['voice'],choice['backing'])
    return dict(info,cuts_10ms=cuts,auto_pitch=report)
