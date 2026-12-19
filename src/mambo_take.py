"""Render a full-length, pitch-guided vocal in overlapping RVC chunks."""
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from engine import CACHE, RATE, converter, rms, ffmpeg


def contour_hook(f, start, pad, steps):
    def get_f0(x, frames, semitones, method):
        t=np.arange(frames)+start-pad
        idx=np.where(t<0,-t,t)
        idx=np.where(idx>=len(f),len(f)*2-idx-2,idx)
        freq=f[np.clip(idx,0,len(f)-1)]*2**(steps/12)
        lo,hi = 1127*np.log1p(np.array([50,1100])/700)
        m=1127*np.log1p(freq/700)
        return np.rint(np.clip((m-lo)*254/(hi-lo)+1,1,255)).astype(np.int32),freq.astype('float32')
    return get_f0


def render_voice(stems,base,pitch,cfg,steps,back_steps):
    src,sr=sf.read(stems/"vocals.wav",dtype="float32")
    assert sr==RATE and abs(len(pitch)-len(src)/441)<2
    mono=src.mean(1)
    result=np.zeros(len(src),dtype="float32")
    window=np.zeros_like(result)
    energy=uniform_filter1d(np.mean(mono[:len(mono)//441*441].reshape(-1,441)**2,1),13)
    cuts=[0]
    while len(energy)-cuts[-1]>5200:
        t=cuts[-1]+3650
        cuts.append(t+int(energy[t:t+950].argmin()))
    cuts.append(int(np.ceil(len(src)/441)))
    import torch
    torch.manual_seed(9237)
    vc,idx,details=converter('mambo',cfg['version'])
    # Render at fixed positions. Overlap handles RVC tail trimming without
    # accumulating offsets in later refrains.
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        for i,(begin,end) in enumerate(zip(cuts,cuts[1:])):
            a=max(0,begin-125)
            b=min(cuts[-1],end+125)
            x=src[a*441:b*441]
            p=Path(tmp)/'clip.wav'
            sf.write(p,x,RATE,subtype='FLOAT')
            if np.max(abs(x))<.002:
                y=np.zeros(len(x),dtype='float32')
            else:
                saved=vc.pipeline.get_f0
                try:
                    vc.pipeline.get_f0=contour_hook(pitch,a,vc.pipeline.x_pad*100,steps)
                    status,data=vc.vc_single(0,str(p),0,"rmvpe",str(idx),cfg["index_rate"],RATE,
                                             cfg["rms_mix_rate"],cfg["protect"])
                finally:
                    vc.pipeline.get_f0=saved
                if not data or data[0]!=RATE: raise RuntimeError(status)
                y=data[1].astype('float32')/32768
                if abs(len(y)-len(x))>RATE*0.07: raise RuntimeError("unexpected duration")
                y=np.pad(y[:len(x)],(0,max(0,len(x)-len(y))))
                if rms(y)<1e-7: raise RuntimeError("silent voice")
                y*=rms(x)/rms(y)
            w=np.ones_like(y)
            rad=10*441
            if a>0:
                pos=(begin-a)*441
                w[:pos-rad]=0
                w[pos-rad:pos+rad]=np.linspace(0,1,2*rad)
            if b<cuts[-1]:
                pos=(end-a)*441
                w[pos+rad:]=0
                w[pos-rad:pos+rad]=np.linspace(1,0,2*rad)
            sel=slice(a*441,b*441)
            result[sel]+=w*y
            window[sel]+=w
            print('  chunk',i,begin/100,end/100,flush=True)
    assert np.isfinite(result).all() and np.min(window)>.99
    sf.write(base/'converted.wav',result,RATE,subtype="FLOAT")
    if back_steps:
        ffmpeg('-i',stems/'instrumental.wav','-af',
               f'rubberband=pitch={2**(back_steps/12)}:pitchq=quality:channels=together,apad=whole_len={len(src)},atrim=end_sample={len(src)}',
               '-c:a','pcm_f32le',base/'backing.wav')
    return details,cuts
