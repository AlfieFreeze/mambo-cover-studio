"""Stereo vocal mix and linked peak limiting for local cover projects."""
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, lfilter, oaconvolve
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from engine import RATE, rms


def gain(db):
    return 10**(db/20)


def band(x,hz,kind):
    return sosfilt(butter(2,hz,fs=RATE,btype=kind,output='sos').astype('float32'),x)


def eq(x,hz,q,db):
    ang=2*np.pi*hz/RATE
    amp=10**(db/40)
    alpha=np.sin(ang)/(2*q)
    b=np.array([1+alpha*amp,-2*np.cos(ang),1-alpha*amp],dtype='float32')
    a=np.array([1+alpha/amp,-2*np.cos(ang),1-alpha/amp],dtype='float32')
    return lfilter(b,a,x)


def envelope(x,millis):
    return np.sqrt(np.maximum(1e-11,uniform_filter1d(x*x,int(RATE*millis/1000))))


def space(x,left,room_s,early,tail):
    # Decorrelated early reflections and a dark, diffuse late field.
    n=int(RATE*room_s)
    noise=np.random.default_rng(61+int(left)).standard_normal(n).astype('float32')
    impulse=noise*np.exp(-6.91*np.arange(n)/n)
    impulse[:int(RATE*.032)]=0
    impulse=band(impulse.astype('float32'),[290,6450],'bandpass')
    impulse/=np.linalg.norm(impulse)
    y=oaconvolve(x,impulse)[:len(x)]
    y*=tail*rms(x)/max(1e-8,rms(y))
    tap=band(x,[270,7000],'bandpass')
    for delay,amount in ([(.019,.8),(.038,.57),(.092,.45)] if left else
                         [(.025,.72),(.047,.60),(.103,.43)]):
        d=int(RATE*delay)
        y[d:]+=tap[:-d]*(early*amount)
    return y


def measure(path):
    import subprocess,json
    from engine import BIN
    proc=subprocess.run([str(BIN/'ffmpeg.exe'),'-hide_banner','-nostdin','-nostats','-i',str(path),
                         '-af','loudnorm=I=-14:TP=-1.5:LRA=10:print_format=json','-f','null','-'],
                         capture_output=True,encoding="utf-8",errors="replace",check=True)
    raw=proc.stderr
    data=json.loads(raw[raw.rfind('{'):raw.rfind('}')+1])
    return {k:float(data['input_'+k]) for k in ('i','tp','lra')}


def process_vocal(source, voice, preset):
    tuning=preset["mix"]
    gain_db=preset["vocal_gain_db"]
    mid_db=tuning["high_mid_db"]
    detail=tuning["consonants"]
    early,tail,decay=tuning["early"],tuning["tail"],tuning["decay"]
    ref=source.mean(1)
    if len(voice)!=len(source) or rms(voice)<1e-7 or rms(source)<1e-7:
        raise ValueError("换声长度不符或人声静音")
    # Detect energy in the original singing to avoid amplifying stem bleed
    # and to restore syllables attenuated by the conversion.
    er=envelope(ref,117)
    ev=envelope(voice,117)
    gate=np.clip((20*np.log10(er+1e-8)+60)/18,0,1)
    gate=uniform_filter1d(gate,int(RATE*.052))
    follow=uniform_filter1d(np.clip((er+.002)/(ev+.002),.48,1.85)**.76,int(RATE*.055))
    voice=band(voice*follow,99,'highpass')
    voice=eq(eq(voice,2850,1.04,mid_db),615,.92,0.75)
    voice=eq(voice,7600,1.0,1.15)
    # Return only high-frequency unvoiced articulation, never a full dry vocal.
    h=band(ref,5100,'highpass')
    h=band(h,5500,'highpass')
    eh=envelope(h,18)
    mask=np.clip((eh/(envelope(ref,18)+.001)-.04)*3.4,0,1)
    mask=uniform_filter1d(mask,int(.009*RATE))
    voice=voice+detail*mask*h
    # Gentle de-essing and soft compression of unusually loud syllables.
    hs=band(voice,5600,'highpass')
    voice-=hs*uniform_filter1d(np.clip((envelope(hs,24)-.035)*3,0,.38),800)
    voice*=np.minimum(1,(.174/(.0001+envelope(voice,65)))**.34)
    voice*=gate
    if rms(voice)<1e-7:
        raise ValueError("未检测到可用的人声")
    voice*=gain(gain_db)*rms(source)/rms(voice)
    room=np.stack([space(voice,left,decay,early,tail) for left in (True,False)],axis=1)
    return voice[:,None]+room


def limit(mix, peak_db):
    peak=np.max(abs(mix),axis=1)
    worst=maximum_filter1d(peak,int(RATE*.028))
    gr=uniform_filter1d(np.minimum(1,gain(peak_db)/np.maximum(1e-7,worst)),int(RATE*.022))
    mix*=gr[:,None]
    if not np.isfinite(mix).all() or np.max(abs(mix))>=1:
        raise ValueError("invalid peak")
    return round(float(-20*np.log10(gr.min())),3)


def mix(stems, base, preset, peak_db):
    if (base/'quality.json').exists():
        raise FileExistsError("已归档的版本不再修改")
    source,sr=sf.read(stems/'vocals.wav',dtype='float32')
    voice,rate=sf.read(base/'converted.wav',dtype='float32')
    if sr!=RATE or rate!=RATE:
        raise ValueError("采样率不符")
    x=process_vocal(source,voice,preset)
    target=preset["mix"]["target_lufs"]
    sf.write(base/"processed.wav",x,RATE,subtype="FLOAT")
    music=base/'backing.wav' if (base/'backing.wav').exists() else stems/'instrumental.wav'
    backing,_=sf.read(music,dtype='float32')
    assert len(backing)==len(voice)
    mix=x+backing
    assert np.isfinite(mix).all()
    premix=base/'premix.wav'
    sf.write(premix,mix,RATE,subtype="FLOAT")
    try:
        before=measure(premix)
    finally:
        premix.unlink()
    adjust=min(target-before['i'], peak_db+.10-before['tp']+2.8)
    mix*=gain(adjust)
    # Control isolated transients with a linked stereo look-ahead envelope.
    reduction=limit(mix,peak_db)
    sf.write(base/"mix.wav",mix,RATE,subtype="PCM_24")
    info=dict(preset["mix"],vocal_db=preset["vocal_gain_db"],gain_db=adjust,pre=before,
              frames=len(voice),sample_rate=RATE,reduction_db=reduction)
    return dict(info, duration_sec=len(voice)/RATE,
                peak_dbfs=round(20*float(np.log10(np.max(abs(mix)))),3))
