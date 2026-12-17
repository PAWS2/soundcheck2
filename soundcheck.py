#!/usr/bin/env python3
"""Sound Check: spectrum, EQ advice, feedback detection, meters, room check and saved sounds,
to run beside X Air Edit. Keep stagehand_mixer.py in the same folder.
Usage: python soundcheck.py MIXER_IP XR18  (or: demo XR18)"""
import json, math, re, struct, threading, time
from pathlib import Path
import numpy as np
import stagehand_mixer as m

m.STRIPS.update({f"fx{i}": (f"/rtn/{i}", 4) for i in range(1, 5)})
m.READONLY = True          # switched off only by the "Allow changes" box, and only to load a saved sound
MICS = {"XR12": 4, "MR12": 4, "XR16": 8}.get(m.MODEL, 16)
SAVES = Path.home() / "SoundCheck"
XS = np.geomspace(20, 20000, 200)          # the 200 frequencies every graph line uses
ROOM_SECS = 30
TYPE_NAMES = {0: "Low cut", 1: "Low shelf", 2: "Peak", 3: "VEQ", 4: "High shelf", 5: "High cut"}
RATIOS = [1.1, 1.3, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 20, 100]

def r1(a): return [round(float(x), 1) for x in a]

# ---------- demo mode: pretend settings so every screen has something to show ----------
if m.DEMO:
    for i, nm in enumerate(["Lead Vox", "Kick", "Snare", "Bass", "Guitar", "Keys", "Backing", "Overhead"], 1):
        m.state[f"/ch/{i:02}/config/name"] = nm
    m.state.update({"/ch/01/eq/on": 1, "/ch/01/eq/1/type": 0, "/ch/01/eq/1/f": m.f_to_x(100),
                    "/ch/01/eq/2/type": 2, "/ch/01/eq/2/f": m.f_to_x(250), "/ch/01/eq/2/g": (-4 + 15) / 30,
                    "/ch/01/eq/2/q": m.q_to_x(2)})

# ---------- gain ----------
def gain_check(d):
    """Watch a channel's input meter for 8 s and suggest a preamp gain for -12 dBFS peaks."""
    ch = int(d["strip"][2:]) if d["strip"].startswith("ch") else 99
    if ch > MICS: raise ValueError("Auto gain works on mic preamp channels only.")
    addr = f"/headamp/{ch:02}/gain"
    if m.DEMO: peak = -24.0; m.state.setdefault(addr, 32/72)
    else:
        m.send(addr); m.state.pop("/meters/1", None); peak = -128.0
        for i in range(160):
            if i % 100 == 0: m.send_raw("/meters", "/meters/1")
            time.sleep(0.05)
            blob = m.state.get("/meters/1", b"")
            if len(blob) >= 4 + 2*ch: peak = max(peak, struct.unpack_from("<h", blob, 4 + 2*(ch-1))[0] / 256)
    if addr not in m.state or peak <= -127: raise ValueError("No meter or gain reading from the mixer.")
    if peak < -50: raise ValueError("Too quiet. Check the source, cable and input, then try again.")
    now = m.state[addr]*72 - 12
    new = max(-12, min(60, now + max(-12, min(6, -12 - peak))))
    return {"peak": round(peak), "now": round(now, 1), "new": round(new, 1)}

# ---------- EQ maths (used to draw curves and previews) ----------
def biquad(kind, f, g, q, w):
    """Response in dB of one EQ band (kind as on the mixer: 0 low cut, 1 low shelf, 2 peak,
    3 VEQ, 4 high shelf, 5 high cut) at the frequencies in w."""
    fs = m.RATE
    A = 10 ** (g / 40)
    w0 = 2 * math.pi * min(f, fs * 0.45) / fs
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * max(q, 0.1))
    if kind in (2, 3):
        b = (1 + alpha*A, -2*cw, 1 - alpha*A); a = (1 + alpha/A, -2*cw, 1 - alpha/A)
    elif kind in (1, 4):
        sq = 2 * math.sqrt(A) * alpha
        if kind == 1:
            b = (A*((A+1) - (A-1)*cw + sq), 2*A*((A-1) - (A+1)*cw), A*((A+1) - (A-1)*cw - sq))
            a = ((A+1) + (A-1)*cw + sq, -2*((A-1) + (A+1)*cw), (A+1) + (A-1)*cw - sq)
        else:
            b = (A*((A+1) + (A-1)*cw + sq), -2*A*((A-1) + (A+1)*cw), A*((A+1) + (A-1)*cw - sq))
            a = ((A+1) - (A-1)*cw + sq, 2*((A-1) - (A+1)*cw), (A+1) - (A-1)*cw - sq)
    else:                                     # low cut (high pass) or high cut (low pass)
        alpha = sw / (2 * 0.707)
        if kind == 0: b = ((1 + cw)/2, -(1 + cw), (1 + cw)/2)
        else: b = ((1 - cw)/2, 1 - cw, (1 - cw)/2)
        a = (1 + alpha, -2*cw, 1 - alpha)
    z = np.exp(-1j * 2 * np.pi * np.asarray(w, float) / fs)
    h = (b[0] + b[1]*z + b[2]*z**2) / (a[0] + a[1]*z + a[2]*z**2)
    return 20 * np.log10(np.abs(h) + 1e-9)

def eq_curve(strip, get=lambda a, d: m.state.get(a, d)):
    """The channel's combined EQ response, read from the mixer's current settings."""
    base, bands = m.STRIPS[strip]
    total = np.zeros(len(XS))
    if not get(f"{base}/eq/on", 1): return total
    for i in range(1, bands + 1):
        p = f"{base}/eq/{i}"
        kind = int(get(p + "/type", 2))
        f = m.x_to_f(get(p + "/f", 0.5)); g = get(p + "/g", 0.5) * 30 - 15
        q = 10 * (0.3 / 10) ** get(p + "/q", 0.5)
        if kind in (0, 5):
            if (kind == 0 and f > 25) or (kind == 5 and f < 18000): total += biquad(kind, f, 0, 0.707, XS)
        elif abs(g) >= 0.1: total += biquad(kind, f, g, q, XS)
    return total

def preview(d):
    """The combined effect of the suggested changes, so the graph can show before and after."""
    tot = np.zeros(len(XS))
    for c in d.get("cuts", [])[:8]:
        if c.get("kind") == "hpf": tot += biquad(0, float(c["f"]), 0, 0.707, XS)
        else: tot += biquad(2, float(c["f"]), float(c["g"]), float(c["q"]), XS)
    return {"curve": r1(tot)}

def third_octave(avg):
    out = []
    for c in 1000 * 2 ** (np.arange(-14, 13) / 3):          # 40 Hz to 16 kHz
        sel = (m.freqs >= c / 2 ** (1/6)) & (m.freqs < c * 2 ** (1/6))
        if not sel.any():
            sel = np.zeros(len(m.freqs), bool); sel[int(np.argmin(abs(m.freqs - c)))] = True
        out.append({"f": round(float(c)), "db": round(float(10 * np.log10((10 ** (avg[sel] / 10)).mean())), 1)})
    return out

# ---------- tone advice ----------
m.TARGETS.update({
    "backing": [(100, -12), (300, -3), (1000, 0), (3000, -1), (10000, -9)],
    "snare":  [(100, -3), (200, 4), (600, -4), (5000, 1), (10000, -8)],
    "toms":   [(100, 6), (500, -5), (4000, -2), (10000, -14)],
    "overheads": [(100, -18), (500, -6), (2000, -1), (10000, 0)],
    "keys":   [(100, -1), (500, 0), (2000, 0), (10000, -8)],
    "acoustic": [(100, -8), (250, -2), (1000, 0), (5000, 0), (10000, -7)],
    "fx":     [(100, -12), (400, -2), (1000, 0), (4000, -3), (10000, -14)],
    "kick":   [(100, 8), (400, -6), (1000, -4), (3500, 0), (10000, -12)],
    "bass":   [(100, 8), (400, 0), (1000, -4), (3000, -8), (10000, -20)],
    "guitar": [(100, -8), (250, 0), (1000, 0), (3000, 1), (10000, -10)],
    "hihat":  [(100, -24), (500, -12), (3000, -2), (8000, 2), (12000, 0)],
    "percussion": [(100, -8), (400, 0), (1000, 0), (4000, 0), (10000, -8)],
    "strings": [(100, -6), (300, 0), (1000, 0), (3000, 0), (8000, -6), (12000, -12)],
    "brass":  [(100, -8), (300, 0), (1000, 1), (3000, 0), (8000, -8), (12000, -14)],
})
# Starting points for a high-pass filter. Kick, bass and full mix are left alone on purpose.
HPF = {"vocal": 100, "backing": 120, "speech": 100, "snare": 80, "toms": 60, "overheads": 200, "hihat": 300,
       "percussion": 100, "strings": 80, "brass": 80, "keys": 50, "acoustic": 80, "guitar": 80, "fx": 150}
TOO_MUCH = [(60, "sub-bass rumble"), (120, "boom"), (250, "boominess"), (500, "mud"), (1000, "boxiness"),
            (2000, "a nasal honk"), (4000, "harshness"), (8000, "edge and sibilance"), (1e9, "fizz")]
TOO_LITTLE = [(120, "thin, without weight"), (250, "cold, without warmth"), (500, "lacking body"), (1000, "hollow"),
              (2000, "unclear"), (4000, "lacking presence"), (8000, "dull, without air"), (1e9, "dull")]

def zone(table, f): return next(t for lim, t in table if f < lim)

def advise(target):
    """Compare the averaged spectrum with a target shape: up to 3 cuts, 2 boosts and a high-pass tip."""
    if m.DEMO and m.spectrum_avg is None: m.analyse()
    if m.spectrum_avg is None or (not m.audio["on"] and not m.DEMO):
        raise ValueError("Start listening first, then play or speak for 10 seconds.")
    centres = 100 * 2 ** (np.arange(0, 41) / 6)                    # 100 Hz to 10 kHz
    power = 10 ** (m.spectrum_avg / 10)
    level = np.array([10 * np.log10(power[(m.freqs >= c/1.12) & (m.freqs < c*1.12)].mean()) for c in centres])
    if level.max() < -75: raise ValueError("The signal is too quiet to judge.")
    pts = m.TARGETS[target]
    want = np.interp(np.log(centres), np.log([p[0] for p in pts]), [p[1] for p in pts])
    excess = level + 3 * np.log2(centres / 1000) - want            # pink-noise corrected
    excess -= np.median(excess)
    out, ex = [], excess.copy()
    for _ in range(3):
        i = int(np.argmax(ex))
        if ex[i] < 3: break
        f = round(float(centres[i])); depth = -round(float(min(6, ex[i] * 0.6)), 1)
        out.append({"f": f, "g": depth, "q": 2, "kind": "cut",
                    "why": f"About {ex[i]:.0f} dB more energy than expected around {f} Hz. That usually sounds like {zone(TOO_MUCH, f)}."})
        ex[max(0, i - 5):i + 6] = 0
    lack = -excess
    lack[(centres < 120) | (centres > 8000)] = 0
    for _ in range(2):
        i = int(np.argmax(lack))
        if lack[i] < 4: break
        f = round(float(centres[i])); lift = round(float(min(4, lack[i] * 0.4)), 1)
        out.append({"f": f, "g": lift, "q": 1.5, "kind": "boost",
                    "why": f"About {lack[i]:.0f} dB less energy than expected around {f} Hz. The sound may feel {zone(TOO_LITTLE, f)}."})
        lack[max(0, i - 5):i + 6] = 0
    hp = HPF.get(target)
    if hp:
        low = power[(m.freqs >= 25) & (m.freqs < hp * 0.7)].sum(); mid = power[(m.freqs >= 250) & (m.freqs < 1000)].sum()
        ratio = 10 * np.log10(low / max(mid, 1e-12) + 1e-12)
        if ratio > -25:
            out.append({"f": hp, "g": 0, "q": 0.7, "kind": "hpf",
                        "why": f"There is a lot of energy below {hp} Hz ({ratio:.0f} dB compared with the mids). That is usually rumble or handling noise."})
    return out
m.auto_eq = advise

_start_audio = m.start_audio
def start_audio(device, channel):
    """In demo mode a missing sound card is fine: the demo makes its own signal."""
    try: _start_audio(device, channel)
    except Exception:
        if not m.DEMO: raise
m.start_audio = start_audio

# ---------- live graph data ----------
ringlog, rlock, session = {}, threading.Lock(), [time.time()]

def log_ring(ring):
    now = time.time()
    with rlock:
        for r in ring:
            e = ringlog.setdefault(round(6 * math.log2(r["f"] / 20)), {"f": r["f"], "n": 0, "db": -200, "first": now})
            e["n"] += 1; e["db"] = max(e["db"], r["db"]); e["f"] = r["f"]

def ring_list():
    with rlock: rows = sorted(ringlog.values(), key=lambda e: e["first"])[:12]
    return [{"f": e["f"], "db": e["db"], "secs": round(e["n"] * 0.2, 1), "t": round(e["first"] - session[0], 1)} for e in rows]

def ringmode(d):
    """Ring-out mode listens for sharper, earlier ringing and keeps a log in order of arrival."""
    m.RING_DB = 14 if d.get("on") else 22
    m.track = {}
    with rlock: ringlog.clear(); session[0] = time.time()
    return {}

last_meter_req = [0.0]

def meter_levels():
    """Input meter of every mic and line channel in dBFS, or None where nothing is read."""
    if m.DEMO:
        t = time.time()
        return [round(min(0, (-3 + 4 * math.sin(t * 1.3)) if i == 2 else (-28 + 10 * math.sin(t * (1 + i * 0.3) + i)) if i < 8 else -90), 1)
                for i in range(m.CHANNELS)]
    now = time.time()
    if now - last_meter_req[0] > 4:
        last_meter_req[0] = now; m.send_raw("/meters", "/meters/1")
    blob = m.state.get("/meters/1", b"")
    out = [struct.unpack_from("<h", blob, 4 + 2*(i-1))[0] / 256 if len(blob) >= 4 + 2*i else None
           for i in range(1, m.CHANNELS + 1)]
    return out

def target_curve(target, a):
    pts = m.TARGETS[target]
    want = np.interp(np.log(XS), np.log([p[0] for p in pts]), [p[1] for p in pts])
    shape = want - 3 * np.log2(XS / 1000)
    mask = (XS >= 100) & (XS <= 10000)
    return shape + np.median(a[mask] - shape[mask])

room = {"state": "idle", "left": 0, "result": None, "error": None, "cancel": False}

def live(d):
    strip = d.get("strip") if d.get("strip") in m.STRIPS else "ch01"
    target = d.get("target") if d.get("target") in m.TARGETS else "vocal"
    db, ring = m.analyse()                        # keeps the averages moving
    log_ring(ring)
    out = {"ok": bool(m.DEMO or time.time() - m.last_rx[0] < 8), "room": dict(room),
           "meters": meter_levels(), "ringlog": ring_list(), "eq": r1(eq_curve(strip)),
           "avg": [], "target": [], "bars": []}
    if m.spectrum_avg is not None and (m.audio["on"] or m.DEMO):
        a = np.interp(XS, m.freqs, m.spectrum_avg)
        out.update(avg=r1(a), target=r1(target_curve(target, a)), bars=third_octave(m.spectrum_avg))
    return out

# ---------- changing the mixer (only ever with "Allow changes" ticked) ----------
wlock = threading.Lock()

class writing:
    """Lets one request change the mixer, then goes back to listen-only."""
    def __init__(self, d):
        if not d.get("allow"): raise ValueError("Tick Allow changes first. Until then this app only reads from the mixer.")
    def __enter__(self): wlock.acquire(); m.READONLY = False
    def __exit__(self, *a): m.READONLY = True; wlock.release()

def apply_cuts(d):
    with writing(d):
        cuts = [c for c in d["cuts"] if c.get("kind", "cut") == "cut"]
        if not cuts: raise ValueError("Only cuts can be applied from here. Set boosts and the low cut yourself on the mixer.")
        return {"count": m.apply_cuts(d["strip"], cuts)}

def gain_set(d):
    ch = int(d["strip"][2:]); addr = f"/headamp/{ch:02}/gain"
    if ch > MICS or addr not in m.state: raise ValueError("Run the gain check first.")
    with writing(d):
        old = m.state[addr]
        new = max(-12, min(float(d["gain"]), old*72 - 12 + 6, 60))    # never more than 6 dB up at once
        m.history.append([(addr, old)]); m.send(addr, (new + 12) / 72)
    return {"gain": round(new, 1)}

def undo(d):
    with writing(d):
        if not m.history: raise ValueError("Nothing to undo.")
        for addr, val in reversed(m.history.pop()):
            if val is not None: m.send(addr, val)
            elif m.DEMO: m.state.pop(addr, None)
    return {}

# ---------- reading dynamics, low cut and noise ----------
def dyn_keys(strip):
    if not strip.startswith("ch"): return []
    b = m.STRIPS[strip][0]
    return [b + k for k in ("/dyn/on", "/dyn/thr", "/dyn/ratio", "/gate/on", "/gate/thr", "/gate/range", "/preamp/hpon", "/preamp/hpf")]

if m.DEMO:
    m.state.update({"/ch/01/dyn/on": 1, "/ch/01/dyn/thr": (60 - 18) / 60, "/ch/01/dyn/ratio": 5,
                    "/ch/01/gate/on": 1, "/ch/01/gate/thr": (80 - 65) / 80, "/ch/01/gate/range": (45 - 3) / 57,
                    "/ch/01/preamp/hpon": 0, "/ch/01/preamp/hpf": 0.3})

def inspect(d):
    """Read a channel's compressor, gate, low cut and EQ boosts and say what stands out."""
    strip = d["strip"]; base = m.STRIPS[strip][0]; out = []
    if not m.DEMO:
        for a in m.params(strip) + dyn_keys(strip): m.send(a); time.sleep(0.003)
        time.sleep(0.6)
    g = lambda k, dflt=None: m.state.get(base + k, dflt)
    if not strip.startswith("ch"):
        out.append(("info", "Compressor, gate and low cut are checked on input channels only."))
    else:
        hpf = 20 * 20 ** g("/preamp/hpf", 0) if g("/preamp/hpf") is not None else None   # about 20-400 Hz
        hint = HPF.get(d.get("target"), 0)
        if not g("/preamp/hpon", 0):
            out.append(("warn" if hint else "info", f"Low cut is off.{f' Try about {hint} Hz for this source.' if hint else ''}"))
        elif hpf: out.append(("ok", f"Low cut is on at about {hpf:.0f} Hz."))
        if g("/dyn/on", 0):
            thr = g("/dyn/thr", 0) * 60 - 60; ratio = RATIOS[max(0, min(11, int(g("/dyn/ratio", 3))))]
            line = f"Compressor on: threshold {thr:.0f} dB, ratio {ratio:g}:1."
            if thr > -6 or ratio < 1.5: out.append(("warn", line + " This is barely doing anything."))
            elif ratio >= 10 and thr < -30: out.append(("warn", line + " This acts like a limiter and may squash the sound."))
            else: out.append(("ok", line))
        else: out.append(("info", "Compressor is off."))
        if g("/gate/on", 0):
            thr = g("/gate/thr", 0) * 80 - 80; rng = g("/gate/range", 0) * 57 + 3
            line = f"Gate on: threshold {thr:.0f} dB, range {rng:.0f} dB."
            if thr > -35: out.append(("warn", line + " The threshold is high and may cut quiet notes and word endings."))
            elif rng > 40: out.append(("warn", line + " A deep range can sound chopped. 10 to 20 dB is gentler."))
            else: out.append(("ok", line))
        else: out.append(("info", "Gate is off."))
    base_eq = [(i, m.state.get(f"{base}/eq/{i}/g", 0.5) * 30 - 15) for i in range(1, m.STRIPS[strip][1] + 1)
               if int(m.state.get(f"{base}/eq/{i}/type", 2)) not in (0, 5)]
    for i, gn in base_eq:
        if gn >= 6: out.append(("warn", f"EQ{i} boosts {gn:+.1f} dB. Big boosts raise the risk of feedback."))
    if not m.state.get(f"{base}/eq/on", 1) and any(abs(gn) >= 0.5 for _, gn in base_eq):
        out.append(("warn", "The EQ is switched off, so its settings do nothing."))
    return {"lines": [{"level": l, "text": t} for l, t in out]}

def noise_check(d):
    """Measure the quiet level of a channel with nothing playing, and look for mains hum."""
    strip = d["strip"]; ch = int(strip[2:]) if strip.startswith("ch") else 99
    res = {"lines": []}
    if m.DEMO:
        med, top = -78.0, -71.0
    else:
        if ch > m.CHANNELS: raise ValueError("The noise check works on input channels only.")
        m.state.pop("/meters/1", None); vals = []
        for i in range(100):
            if i % 60 == 0: m.send_raw("/meters", "/meters/1")
            time.sleep(0.05)
            blob = m.state.get("/meters/1", b"")
            if len(blob) >= 4 + 2*ch: vals.append(struct.unpack_from("<h", blob, 4 + 2*(ch-1))[0] / 256)
        vals = [v for v in vals if v > -127]
        if not vals: raise ValueError("No meter reading from the mixer.")
        med, top = float(np.median(vals)), max(vals)
    verdict = ("very quiet" if med < -75 else "fine" if med < -60 else "a little noisy" if med < -50
               else "noisy. Is something still playing, or is the gain very high?")
    res["lines"].append({"level": "ok" if med < -60 else "warn",
                         "text": f"With nothing playing, this input sits at {med:.0f} dBFS (peaks {top:.0f}). That is {verdict}."})
    if m.DEMO or (m.audio["on"] and m.spectrum_avg is not None):
        avg = m.spectrum_avg
        if avg is None and m.DEMO:
            m.analyse(); avg = m.spectrum_avg
        found = []
        binw = m.RATE / m.N
        for base in (50, 60):
            for k in range(1, 5):
                i = int(round(base * k / binw))
                if i + 12 >= len(avg): continue
                around = np.r_[avg[i-10:i-3], avg[i+4:i+11]]
                if avg[i-1:i+2].max() - np.median(around) >= 12: found.append(base * k)
        if m.DEMO: found = [50, 100]
        if found:
            res["lines"].append({"level": "warn", "text": "Hum at " + ", ".join(f"{f} Hz" for f in found) +
                                 ". Check for a ground loop, an unbalanced cable or a dimmer on the same power."})
        else: res["lines"].append({"level": "ok", "text": "No mains hum seen in the listening input."})
    return res

# ---------- room check with pink noise ----------
def pink_loop(seconds=10):
    n = seconds * m.RATE
    spec = np.fft.rfft(np.random.randn(n))
    f = np.fft.rfftfreq(n, 1 / m.RATE); f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), n)         # an exact loop, so it repeats without a click
    return x / np.sqrt(np.mean(x ** 2))

def bands_of(avg):
    cs, lv = [], []
    for c in 1000 * 2 ** (np.arange(-14, 13) / 3):
        sel = (m.freqs >= c / 2 ** (1/6)) & (m.freqs < c * 2 ** (1/6))
        if not sel.any(): continue
        cs.append(float(c)); lv.append(10 * np.log10((10 ** (avg[sel] / 10)).sum() + 1e-12))
    return np.array(cs), np.array(lv)

def room_result(cs, lv):
    ref = np.median(lv[(cs >= 100) & (cs <= 8000)])
    dev = lv - ref
    rows = []
    for i, (c, dv) in enumerate(zip(cs, dev)):
        nb = np.r_[dev[max(0, i-2):i], dev[i+1:i+3]]
        sharp = dv - nb.mean()
        if dv >= 6 and sharp >= 4:
            rows.append({"f": round(c), "dev": round(float(dv), 1), "kind": "peak",
                         "text": f"{round(c)} Hz is {dv:.0f} dB above the average." + (" This low down it is probably a room mode. Cut it on the main left and right EQ, not on the channels." if c < 300 else " Try a gentle cut on the main EQ."),
                         "cut": {"f": round(c), "g": -round(float(min(6, dv * 0.5)), 1), "q": 4}})
        elif dv <= -8 and sharp <= -4:
            rows.append({"f": round(c), "dev": round(float(dv), 1), "kind": "dip",
                         "text": f"{round(c)} Hz is {-dv:.0f} dB below the average. Do not boost it. A dip like this is usually a cancellation, and moving the speaker or microphone helps more."})
    rows.sort(key=lambda r: -abs(r["dev"]))
    return {"rows": rows[:6], "bands": [{"f": round(c), "dev": round(float(v), 1)} for c, v in zip(cs, dev)]}

def room_run(dev, level):
    room.update(state="running", left=ROOM_SECS + 3, result=None, error=None, cancel=False)
    m.spectrum_avg = None
    stream = None
    try:
        if not m.DEMO:
            buf = pink_loop(); pos = [0]; done = [0]; ramp = 3 * m.RATE
            def cb(out, frames, t, status):
                idx = (pos[0] + np.arange(frames)) % len(buf); pos[0] += frames
                r = np.minimum(1, (done[0] + np.arange(frames)) / ramp); done[0] += frames
                out[:] = np.clip(buf[idx] * r * 10 ** (level / 20), -1, 1)[:, None]
            stream = m.sd.OutputStream(device=dev, channels=1, samplerate=m.RATE, callback=cb); stream.start()
        t0 = time.time()
        while time.time() - t0 < ROOM_SECS + 3 and not room["cancel"]:
            m.analyse(); room["left"] = max(0, round(ROOM_SECS + 3 - (time.time() - t0))); time.sleep(0.2)
    except Exception as e:
        room["error"] = str(e)
    finally:
        if stream:
            try: stream.stop(); stream.close()
            except Exception: pass
    if room["error"] or room["cancel"] or m.spectrum_avg is None:
        room.update(state="idle", left=0); return
    if m.DEMO:
        cs = 1000 * 2 ** (np.arange(-14, 13) / 3)
        lv = -40 + np.random.randn(len(cs)) * 0.6; lv[np.argmin(abs(cs - 63))] += 9; lv[np.argmin(abs(cs - 250))] += 7; lv[np.argmin(abs(cs - 125))] -= 10
    else: cs, lv = bands_of(m.spectrum_avg)
    room.update(state="done", left=0, result=room_result(cs, lv))

def room_start(d):
    if room["state"] == "running": raise ValueError("The room check is already running.")
    if not m.DEMO:
        if not m.audio["on"]: raise ValueError("Start listening first, using a measurement microphone placed where the audience sits.")
    level = max(-60.0, min(-15.0, float(d.get("level", -35))))
    threading.Thread(target=room_run, args=(d.get("device"), level), daemon=True).start()
    return {}

def room_stop(d): room["cancel"] = True; return {}

def out_devices(d):
    found = m.sd.query_devices() if m.sd else []
    return {"devices": [(i, x["name"]) for i, x in enumerate(found) if x["max_output_channels"]]}

# ---------- saved sounds ----------
def keys():
    out = [a for s in m.STRIPS for a in m.params(s) + dyn_keys(s)]
    return out + [f"/headamp/{i:02}/gain" for i in range(1, MICS + 1)]

def save_file(name):
    name = re.sub(r"[^\w -]", "", name or "").strip()
    if not name: raise ValueError("Type a name for this sound.")
    return SAVES / (name + ".json")

def load_file(name):
    p = save_file(name)
    if not p.exists(): raise ValueError("There is no saved sound called " + name)
    return json.loads(p.read_text())

def save(d):
    path = save_file(d["name"])
    for a in keys(): m.send(a); time.sleep(0.003)
    time.sleep(0.4 if not m.DEMO else 0)
    SAVES.mkdir(exist_ok=True)
    path.write_text(json.dumps({"model": m.MODEL, "notes": d.get("notes", ""), "types": d.get("types", {}),
                                "date": time.strftime("%Y-%m-%d %H:%M"),
                                "mixer": {a: m.state[a] for a in keys() if a in m.state}}, indent=1))
    return {"count": len(json.loads(path.read_text())["mixer"])}

def describe(v, strip):
    """Plain-language list of one strip's settings from a saved sound."""
    base, bands = m.STRIPS[strip]; out = []
    if strip.startswith("ch"):
        n = int(strip[2:]); gk = f"/headamp/{n:02}/gain"
        if n <= MICS and gk in v: out.append(f"Gain {v[gk]*72-12:.1f} dB")
        if v.get(base + "/preamp/hpon"): out.append(f"Low cut {20 * 20 ** v.get(base + '/preamp/hpf', 0):.0f} Hz")
    eq_on = v.get(base + "/eq/on", 1)
    for i in range(1, bands + 1):
        p = f"{base}/eq/{i}"; kind = int(v.get(p + "/type", 2)); f = m.x_to_f(v.get(p + "/f", 0.5))
        g = v.get(p + "/g", 0.5) * 30 - 15; q = 10 * (0.3/10) ** v.get(p + "/q", 0.5)
        if kind in (0, 5):
            if (kind == 0 and f > 25) or (kind == 5 and f < 18000): out.append(f"EQ{i}: {TYPE_NAMES[kind]} {f:.0f} Hz")
        elif abs(g) >= 0.5: out.append(f"EQ{i}: {TYPE_NAMES.get(kind, 'Band')} {f:.0f} Hz, {g:+.1f} dB, Q {q:.1f}")
    if out and not eq_on: out.append("(EQ switched off)")
    if strip.startswith("ch"):
        if v.get(base + "/dyn/on"):
            out.append(f"Compressor {v.get(base+'/dyn/thr',0)*60-60:.0f} dB, {RATIOS[max(0, min(11, int(v.get(base+'/dyn/ratio', 3))))]:g}:1")
        if v.get(base + "/gate/on"):
            out.append(f"Gate {v.get(base+'/gate/thr',0)*80-80:.0f} dB, range {v.get(base+'/gate/range',0)*57+3:.0f} dB")
    return out

def view(d):
    data = load_file(d["name"]); lines = describe(data["mixer"], d["strip"])
    return {"notes": data["notes"], "types": data["types"], "text": " | ".join(lines) or "Flat EQ, nothing else set"}

def saved(d):
    SAVES.mkdir(exist_ok=True)
    return {"names": sorted(p.stem for p in SAVES.glob("*.json"))}

def compare(d):
    a, b = load_file(d["a"]), load_file(d["b"])
    rows = []
    for s, (base, _) in m.STRIPS.items():
        ta, tb = describe(a["mixer"], s), describe(b["mixer"], s)
        if ta != tb:
            name = a["mixer"].get(base + "/config/name") or b["mixer"].get(base + "/config/name") or s
            rows.append({"strip": s, "name": name, "a": " | ".join(ta) or "Flat", "b": " | ".join(tb) or "Flat"})
    s = d.get("strip") if d.get("strip") in m.STRIPS else "ch01"
    ga = lambda v: (lambda k, dflt: v.get(k, dflt))
    return {"rows": rows, "curves": {"a": r1(eq_curve(s, ga(a["mixer"]))), "b": r1(eq_curve(s, ga(b["mixer"])))},
            "same": not rows}

def apply_saved(d):
    data = load_file(d["name"])
    if data["model"] != m.MODEL: raise ValueError("That sound was saved on a " + data["model"])
    allowed = set(keys()); only = m.STRIPS[d["only"]][0] + "/" if d.get("only") else None
    count, undo_list = 0, []
    with writing(d):
        for a, v in data["mixer"].items():
            if a not in allowed: continue
            if only and not a.startswith(only): continue
            if "/headamp/" in a and not d.get("gains"): continue
            if not d.get("faders") and "/mix/" in a: continue
            undo_list.append((a, m.state.get(a))); m.send(a, v); count += 1; time.sleep(0.003)
        if undo_list: m.history.append(undo_list)
    return {"count": count, "notes": data["notes"], "types": data["types"]}

def export(d):
    """A one-page summary of a saved sound that can be printed from the browser."""
    import html
    data = load_file(d["name"]); v = data["mixer"]; rows = []
    for s, (base, _) in m.STRIPS.items():
        lines = describe(v, s)
        name = v.get(base + "/config/name") or ""
        if lines or name:
            kind = data["types"].get(s, "")
            rows.append(f"<tr><td>{html.escape(s)}</td><td>{html.escape(str(name))}</td><td>{html.escape(kind)}</td><td>{html.escape(' | '.join(lines) or 'Flat')}</td></tr>")
    page = (f"<!doctype html><meta charset=utf-8><title>{html.escape(d['name'])}</title>"
            "<style>body{font:13px system-ui,sans-serif;margin:24px;color:#111}h1{margin:0 0 4px}td,th{border:1px solid #bbb;padding:4px 6px;text-align:left;vertical-align:top}"
            "table{border-collapse:collapse;width:100%;margin-top:12px}@page{size:A4;margin:12mm}</style>"
            f"<h1>{html.escape(d['name'])}</h1><div>{html.escape(data['model'])} - saved {html.escape(data.get('date', ''))}</div>"
            f"<p><b>Notes:</b> {html.escape(data['notes'] or '-')}</p>"
            "<table><tr><th>Strip</th><th>Name</th><th>Type</th><th>Settings</th></tr>" + "".join(rows) + "</table>")
    return {"html": page}

m.send_raw = lambda a, v: m.sock.sendto(m.encode(a, v), (m.MIXER, 10024))
m.EXTRA.update({
    "/api/live": live, "/api/preview": preview, "/api/ringmode": ringmode, "/api/gain": gain_check,
    "/api/gainset": gain_set, "/api/applycuts": apply_cuts, "/api/undo2": undo,
    "/api/inspect": inspect, "/api/noise": noise_check, "/api/roomstart": room_start, "/api/roomstop": room_stop,
    "/api/outdevs": out_devices, "/api/save": save, "/api/view": view, "/api/saved": saved,
    "/api/compare": compare, "/api/applysaved": apply_saved, "/api/export": export})

m.PAGE = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Sound Check</title><style>
body{margin:0;padding:16px;background:#1d2329;color:#edf1f2;font:15px system-ui,sans-serif;max-width:980px}
button,select,input{font:inherit;padding:8px 10px;border-radius:4px;border:1px solid #66737c;background:#2c343a;color:#edf1f2;cursor:pointer}
input[type=text]{cursor:text}input[type=checkbox]{padding:0;width:18px;height:18px;vertical-align:middle}
canvas{width:100%;background:#11151a;border-radius:4px;display:block}#cv{cursor:crosshair}
h3{margin:22px 0 4px;font-size:16px}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
.hot{background:#ff6b5e;color:#111;border-color:#ff6b5e}.on{background:#285650;border-color:#5fc6b8}.mute{color:#9aa7b0;font-size:13px}
#msg{color:#e9dfa8;min-height:1.4em}#bad{display:none;background:#7a2a24;padding:8px 10px;border-radius:4px;margin:8px 0}
#meters{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:4px}
.mt{background:#2c343a;border-radius:3px;padding:3px 5px;font-size:12px;overflow:hidden;white-space:nowrap}
.mt i{display:block;height:6px;background:#161a1e;margin-top:3px;position:relative}.mt b{display:block;height:6px;width:0}
.mt.clip{outline:2px solid #ff6b5e}.mt .cl{color:#ff6b5e;font-weight:700}
.card{background:#2c343a;border-radius:4px;padding:8px 10px;margin:6px 0}.ok{color:#5fc6b8}.warn{color:#ffb454}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #3b464e;padding:4px 6px;text-align:left;vertical-align:top}
.tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:12px;margin-right:6px;color:#111}
.tag.cut{background:#b79cff}.tag.boost{background:#5fc6b8}.tag.hpf{background:#e9dfa8}
</style>
<div class=row><b>Sound check</b><span id=dot class=mute>connecting</span>
<select id=ch></select><select id=shape><option value=vocal>Lead vocal<option value=backing>Backing vocal<option value=speech>Speech<option value=kick>Kick drum<option value=snare>Snare<option value=toms>Toms<option value=hihat>Hi-hat<option value=overheads>Overheads<option value=percussion>Percussion<option value=bass>Bass<option value=guitar>Electric guitar<option value=acoustic>Acoustic guitar<option value=keys>Keys<option value=strings>Strings<option value=brass>Brass<option value=fx>FX return<option value=full>Full mix</select></div>
<div id=bad></div>
<div class=row><select id=dev></select><label>Input <input id=inp type=number min=1 value=1 style=width:4em></label>
<button onclick=check()>Check this channel (10 s)</button><button onclick="ch.selectedIndex=(ch.selectedIndex+1)%ch.length;pick()">Next channel</button></div>
<div id=msg></div>
<h3>Levels</h3><div id=meters></div><div class=mute>Red outline: this input touched -1 dBFS in the last 30 seconds. Lower its gain.</div>
<h3>Spectrum</h3>
<div class=row><button id=bLine class=on onclick="mode='line';sync()">Line</button><button id=bBars onclick="mode='bars';sync()">1/3 octave bars</button><button id=bCurve onclick="mode='curve';sync()">1/3 octave curve</button>
<button id=bPeak onclick="peakOn=!peakOn;peak=[];sync()">Peak hold</button><button id=bFreeze onclick="frozen=!frozen;sync()">Freeze</button>
<span class=mute>Teal: now. White dashed: target. Purple: after the suggested changes.</span></div>
<canvas id=cv width=900 height=380></canvas><div id=place class=mute>Tap the graph to read a frequency.</div>
<h3>EQ on this channel</h3><canvas id=cv2 width=900 height=130></canvas>
<div class=mute>Yellow: the mixer's EQ now. Purple: with the suggested changes added.</div>
<h3>Suggestions</h3>
<div class=row><button onclick=gain()>Auto gain (8 s)</button><span id=gn></span></div>
<div id=sug></div>
<h3>Channel checks</h3>
<div class=row><button onclick=inspectCh()>Check compressor, gate and low cut</button><button onclick=noise()>Noise floor (5 s, nothing playing)</button></div><div id=chk></div>
<h3>Feedback</h3>
<div class=row><button id=bRing onclick=ringmode()>Ring-out mode (more sensitive)</button><span class=mute>Start it, then raise the monitor slowly. The log keeps what rang first.</span></div>
<div id=fb class=row></div><div id=rlog></div>
<h3>Room check with pink noise</h3>
<div class=mute>Plays pink noise through the PA, so warn people first. Put a measurement microphone where the audience sits, press Start listening above, and keep the fader down until you hear it at a safe level.</div>
<div class=row><select id=odev></select><label>Level <input id=olev type=number min=-60 max=-15 value=-35 style=width:4.5em> dB</label>
<button id=bRoom onclick=room()>Start room check (30 s)</button></div><div id=rm></div>
<h3>Saved sounds</h3>
<div class=row><input type=text id=nm placeholder="Friday band"><input type=text id=nt placeholder="Notes: venue, mics"><button onclick=save()>Save</button></div>
<div class=row><select id=list></select><button onclick=show()>Show settings for this channel</button><button onclick=exportIt()>Export one page</button></div>
<div class=row><select id=lb></select><button onclick=compare()>Compare with the one above</button></div><div id=cmp></div>
<h3>Changing the mixer</h3>
<div class=row><label><input type=checkbox id=allow onchange=sync()> Allow changes</label>
<span class=mute>Off: this app only reads. On: you can apply cuts, apply a gain, load a saved sound and undo.</span></div>
<div class=row id=wr style=display:none>
<button onclick=applySaved(false)>Load this channel from the saved sound</button><button onclick=applySaved(true)>Load every channel</button>
<label><input type=checkbox id=gf> include faders</label><label><input type=checkbox id=gg> include preamp gains</label>
<button onclick=undo()>Undo last change</button></div>
<script>
let types={},cuts=[],preview=[],mode='line',peakOn=false,peak=[],frozen=false,last=null,lastLive=null,busy=false,busy2=false,timer,seen='',ringOn=false,meterHold={},rmBtn=0,cmpData=null;
const $=id=>document.getElementById(id),say=t=>msg.textContent=t,L=40,W=860;
const X=f=>L+Math.log(f/20)/Math.log(1000)*W,Y=db=>10+Math.min(100,Math.max(0,-db))*3.2;
async function api(p,b){const r=await fetch('/api/'+p,b&&{method:'POST',headers:{'X-Stagehand':'1'},body:JSON.stringify(b)});
const j=await r.json();if(j.error){say(j.error);throw j.error}return j}
const A=o=>Object.assign({allow:allow.checked},o);
function el(tag,text,cls){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e}
function sync(){bLine.className=mode=='line'?'on':'';bBars.className=mode=='bars'?'on':'';bCurve.className=mode=='curve'?'on':'';bPeak.className=peakOn?'on':'';bFreeze.className=frozen?'on':'';
wr.style.display=allow.checked?'flex':'none';draw();render()}
function lines(box,list){box.textContent='';for(const l of list){const d=el('div',l.text,'card '+l.level);box.append(d)}}
// ----- tone advice -----
function pick(){clearTimeout(timer);gn.textContent='';if(types[ch.value])shape.value=types[ch.value];cuts=[];preview=[];sug.textContent='';chk.textContent='';api('select',{strip:ch.value})}
ch.onchange=pick;shape.onchange=()=>types[ch.value]=shape.value;
async function check(){pick();await api('listen',{device:+dev.value,channel:inp.value-1});await api('reset',{});say('Play or sing now...');
timer=setTimeout(async()=>{cuts=(await api('suggest',{target:shape.value})).cuts;say(cuts.length?'Suggestions are below and marked on the graph.':'Sounds balanced. No changes suggested.');
preview=(await api('preview',{cuts})).curve;render()},10000)}
function render(){sug.textContent='';for(const c of cuts){const d=el('div',null,'card');d.append(el('span',c.kind=='hpf'?'Low cut':c.kind=='boost'?'Boost':'Cut','tag '+c.kind));
d.append(el('b',c.kind=='hpf'?'High-pass at '+c.f+' Hz':(c.kind=='boost'?'Boost ':'Cut ')+c.f+' Hz by '+Math.abs(c.g)+' dB (Q '+c.q+')'));
d.append(el('div',c.why,'mute'));
if(allow.checked&&c.kind=='cut'){const b=el('button','Apply this cut');b.onclick=()=>api('applycuts',A({strip:ch.value,cuts:[c]})).then(j=>say('Applied '+j.count+' cut to '+ch.value));d.append(b)}
sug.append(d)}
if(allow.checked&&cuts.some(c=>c.kind=='cut')){const b=el('button','Apply all cuts','hot');b.onclick=()=>api('applycuts',A({strip:ch.value,cuts})).then(j=>say('Applied '+j.count+' cut(s) to '+ch.value));sug.append(b)}}
async function gain(){gn.textContent='';say('Play or sing as loud as you will in the show...');const j=await api('gain',{strip:ch.value});
say('Peak '+j.peak+' dB. Gain is '+j.now+' dB. Try '+j.new+' dB.');gn.textContent='';
if(allow.checked){const b=el('button','Set gain to '+j.new+' dB');b.onclick=()=>api('gainset',A({strip:ch.value,gain:j.new})).then(r=>say('Gain set to '+r.gain+' dB'));gn.append(b)}}
async function inspectCh(){chk.textContent='';lines(chk,(await api('inspect',{strip:ch.value,target:shape.value})).lines)}
async function noise(){say('Keep everything quiet for 5 seconds...');const j=await api('noise',{strip:ch.value});say('');lines(chk,j.lines)}
// ----- feedback -----
async function ringmode(){ringOn=!ringOn;bRing.className=ringOn?'on':'';await api('ringmode',{on:ringOn});say(ringOn?'Ring-out mode on. Raise the monitor slowly.':'Ring-out mode off.')}
function ringLog(list){rlog.textContent='';if(!list.length)return;const t=el('table');t.innerHTML='<tr><th>Frequency</th><th>Peak level</th><th>Rang for</th><th>First seen</th><th></th></tr>';
for(const r of list){const tr=el('tr');for(const v of[r.f+' Hz',r.db+' dB',r.secs+' s','+'+r.t+' s'])tr.append(el('td',v));
const td=el('td');if(allow.checked){const b=el('button','Cut');b.onclick=()=>api('applycuts',A({strip:ch.value,cuts:[{f:r.f,g:-6,q:8}]})).then(j=>say('Cut '+r.f+' Hz on '+ch.value));td.append(b)}tr.append(td);t.append(tr)}rlog.append(t)}
// ----- room -----
async function room(){const s=lastLive&&lastLive.room.state;
if(s=='running'){await api('roomstop',{});return}
if(rmBtn==0){rmBtn=1;bRoom.textContent='Tap again to play pink noise through the PA';bRoom.className='hot';setTimeout(()=>{rmBtn=0;if(!(lastLive&&lastLive.room.state=='running')){bRoom.textContent='Start room check (30 s)';bRoom.className=''}},6000);return}
rmBtn=0;await api('roomstart',{device:odev.value?+odev.value:null,level:+olev.value});say('Room check running...')}
function roomShow(r){if(r.state=='running'){bRoom.textContent='Stop ('+r.left+' s left)';bRoom.className='hot';rm.textContent='';return}
if(rmBtn==0){bRoom.textContent='Start room check (30 s)';bRoom.className=''}
if(r.error&&!rm.textContent)say(r.error);
if(r.state=='done'&&r.result&&rm.dataset.done!=JSON.stringify(r.result)){rm.dataset.done=JSON.stringify(r.result);rm.textContent='';say('Room check finished.');
if(!r.result.rows.length)rm.append(el('div','No strong problem frequencies found.','card ok'));
for(const x of r.result.rows){const d=el('div',null,'card '+(x.kind=='peak'?'warn':''));d.append(el('b',x.f+' Hz '+x.kind+' ('+(x.dev>0?'+':'')+x.dev+' dB)'));d.append(el('div',x.text,'mute'));rm.append(d)}
const c=el('canvas');c.width=900;c.height=120;rm.append(c);const g=c.getContext('2d');g.fillStyle='#161a1e';g.fillRect(0,0,900,120);
r.result.bands.forEach((b,i,a)=>{const x=L+i*(W/a.length),h=Math.max(-15,Math.min(15,b.dev))*3;g.fillStyle=Math.abs(b.dev)>=6?'#ff6b5e':'#5fc6b8';g.fillRect(x+2,60-Math.max(h,0),W/a.length-4,Math.abs(h)||1);g.fillStyle='#8d9aa3';g.font='11px system-ui';if(i%3==0)g.fillText(b.f<1000?b.f:(b.f/1000).toFixed(1).replace('.0','')+'k',x,116)})}}
// ----- saved sounds -----
const refresh=()=>api('saved',{}).then(j=>{for(const s of[list,lb]){s.textContent='';for(const n of j.names)s.add(new Option(n))}});
async function save(){const j=await api('save',{name:nm.value,notes:nt.value,types});say('Saved '+j.count+' settings.');refresh()}
async function show(){if(!list.value)return;const j=await api('view',{name:list.value,strip:ch.value});types=Object.assign(types,j.types);nt.value=j.notes;say(ch.value+': '+j.text)}
async function exportIt(){if(!list.value)return;const j=await api('export',{name:list.value});
const a=el('a');a.href=URL.createObjectURL(new Blob([j.html],{type:'text/html'}));a.download=list.value+'.html';a.click();say('Saved '+list.value+'.html to your downloads. Open it and print.')}
async function compare(){if(!list.value||!lb.value)return;const j=await api('compare',{a:list.value,b:lb.value,strip:ch.value});cmpData=j;cmp.textContent='';
if(j.same)cmp.append(el('div','Both sounds have the same settings.','card ok'));
if(j.rows.length){const t=el('table');t.innerHTML='<tr><th>Strip</th><th></th><th></th></tr>';t.rows[0].cells[1].textContent=list.value;t.rows[0].cells[2].textContent=lb.value;
for(const r of j.rows){const tr=el('tr');tr.append(el('td',r.name));tr.append(el('td',r.a));tr.append(el('td',r.b));t.append(tr)}cmp.append(t)}draw()}
async function applySaved(all){if(!list.value)return;const j=await api('applysaved',A({name:list.value,only:all?null:ch.value,faders:gf.checked,gains:gg.checked}));say('Loaded '+j.count+' settings.')}
async function undo(){await api('undo2',A({}));say('Last change undone')}
// ----- drawing -----
cv.onclick=e=>{const r=cv.getBoundingClientRect(),x=(e.clientX-r.left)*900/r.width,f=Math.round(20*1000**((x-L)/W));place.textContent=f+' Hz'};
const px=(i,n)=>L+i*W/(n-1);
function line(g,arr,yf,col,w,dash){g.strokeStyle=col;g.lineWidth=w;g.setLineDash(dash||[]);g.beginPath();arr.forEach((v,i)=>g[i?'lineTo':'moveTo'](px(i,arr.length),yf(v)));g.stroke();g.setLineDash([])}
function draw(){const j=last,k=lastLive;if(!j)return;const g=cv.getContext('2d');g.clearRect(0,0,900,380);g.font='14px system-ui';
g.fillStyle='#2f3a42';for(let d=0;d<=100;d+=20){g.fillRect(L,Y(-d),W,1);g.fillStyle='#8d9aa3';g.fillText(-d,4,Y(-d)+4);g.fillStyle='#2f3a42'}
g.fillStyle='#7d8b95';for(const f of[50,100,250,500,1000,2500,5000,10000]){g.fillRect(X(f),10,1,320);g.fillText(f<1000?f:f/1000+'k',X(f)-12,352)}g.fillText('dB',4,22);
if(k&&k.target.length)line(g,k.target,Y,'#ffffff',1.5,[6,5]);
if(mode=='bars'&&k&&k.bars.length){const n=k.bars.length;for(const b of k.bars){const x=X(b.f/1.122),x2=X(b.f*1.122);g.fillStyle='rgba(95,198,184,.55)';g.fillRect(x+1,Y(b.db),x2-x-2,330-Y(b.db))}}
else if(mode=='curve'&&k&&k.bars.length){const p=k.bars.map(b=>[X(b.f),Y(b.db)]);g.strokeStyle='#5fc6b8';g.lineWidth=3;g.beginPath();g.moveTo(p[0][0],p[0][1]);
for(let i=0;i<p.length-1;i++){const a=p[Math.max(0,i-1)],c=p[i],d=p[i+1],e=p[Math.min(p.length-1,i+2)];
g.bezierCurveTo(c[0]+(d[0]-a[0])/6,c[1]+(d[1]-a[1])/6,d[0]-(e[0]-c[0])/6,d[1]-(e[1]-c[1])/6,d[0],d[1])}g.stroke();
g.fillStyle='#5fc6b8';for(const q of p){g.beginPath();g.arc(q[0],q[1],3,0,7);g.fill()}}
else line(g,j.spectrum,Y,'#5fc6b8',2);
if(peakOn&&peak.length)line(g,peak,Y,'#8d9aa3',1);
if(k&&k.avg.length&&preview.length)line(g,k.avg.map((v,i)=>v+preview[i]),Y,'#b79cff',2);
const mark=(f,t,col,y)=>{g.fillStyle=col;g.fillRect(X(f)-1,y,2,330-y);g.fillText(t,X(f)+4,y+14)};
const s=j.strips.find(s=>s.id==ch.value);if(s)s.eq.forEach((b,i)=>{if(b[1])mark(b[0],'EQ'+(i+1)+' '+b[1],'#e9dfa8',60+i*18)});
for(const c of cuts)mark(c.f,(c.kind=='hpf'?'low cut ':c.g>0?'+':'')+(c.kind=='hpf'?'':c.g),'#b79cff',30);
for(const r of j.ring)mark(r.f,'ringing','#ff6b5e',4);
const h=cv2.getContext('2d');h.clearRect(0,0,900,130);h.font='13px system-ui';h.fillStyle='#2f3a42';
for(const d of[-12,-6,0,6,12]){const y=65-d*4.5;h.fillRect(L,y,W,1);h.fillStyle='#8d9aa3';h.fillText((d>0?'+':'')+d,4,y+4);h.fillStyle='#2f3a42'}
if(k&&k.eq.length){const Y2=v=>65-Math.max(-14,Math.min(14,v))*4.5;if(preview.length)line(h,k.eq.map((v,i)=>v+preview[i]),Y2,'#b79cff',2);line(h,k.eq,Y2,'#e9dfa8',2)}
if(cmpData){const Y2=v=>65-Math.max(-14,Math.min(14,v))*4.5;line(h,cmpData.curves.a,Y2,'#ffffff',1.5,[5,4]);line(h,cmpData.curves.b,Y2,'#ff9fd0',1.5,[2,3]);h.fillStyle='#fff';h.fillText('dashed: '+list.value+' and '+lb.value,L+8,124)}}
function showMeters(list){if(!showMeters.built){for(let i=0;i<list.length;i++){const d=el('div',null,'mt');d.append(el('span','ch'+String(i+1).padStart(2,'0')),el('span',''),el('span',''),el('i'));d.lastChild.append(el('b'));$('meters').append(d)}showMeters.built=1}
const now=Date.now();list.forEach((v,i)=>{const d=$('meters').children[i],[n,,val,bar]=[d.children[0],0,d.children[2],d.children[3]];
if(v==null||v<-127){bar.firstChild.style.width='0';val.textContent='';d.classList.remove('clip');return}
const pct=Math.max(0,Math.min(100,(v+60)/60*100));bar.firstChild.style.width=pct+'%';bar.firstChild.style.background=v>-3?'#ff6b5e':v>-12?'#ffb454':'#5fc6b8';
if(v>=-1)meterHold[i]=now;const clip=meterHold[i]&&now-meterHold[i]<30000;d.classList.toggle('clip',!!clip);
d.children[1].textContent=' '+Math.round(v)+(clip?' CLIP':'');d.children[1].className=clip?'cl':''})}
async function tick(){if(busy)return;busy=true;try{const j=await api('state');
if(!ch.length){for(const s of j.strips)ch.add(new Option(s.name||s.id,s.id));pick()}
for(const s of j.strips){const o=[...ch.options].find(o=>o.value==s.id);o.text=s.name||s.id}
if(!frozen){last=j;if(peakOn)peak=peak.length?j.spectrum.map((v,i)=>Math.max(v,peak[i]-0.3)):j.spectrum.slice()}
const m=await api('live',{strip:ch.value,target:shape.value});if(!frozen){lastLive=m}
dot.textContent=m.ok?'mixer connected':'no reply from the mixer';dot.style.color=m.ok?'#5fc6b8':'#ff6b5e';
bad.style.display=m.ok?'none':'block';bad.textContent='The mixer is not answering. Check that this computer is on the same Wi-Fi as the mixer, that the IP address is right, and that Terminal is allowed under Local Network in System Settings.';
showMeters(m.meters);ringLog(m.ringlog);roomShow(m.room);
const kk=j.ring.map(r=>r.f).join();if(kk!==seen){seen=kk;fb.textContent=kk?'Ringing now:':'No feedback detected.';
for(const r of j.ring){const b=el('button','Cut '+r.f+' Hz','hot');b.onclick=()=>{if(allow.checked)api('applycuts',A({strip:ch.value,cuts:[r]})).then(()=>say('Cut '+r.f+' Hz on '+ch.value));else say('Set a cut at '+r.f+' Hz on the mixer. Tick Allow changes to let this app do it.')};fb.append(b)}}
draw()}catch(e){}finally{busy=false}}
api('devices').then(j=>j.devices.forEach(d=>dev.add(new Option(d[1],d[0]))));
api('outdevs',{}).then(j=>{odev.add(new Option('Default output',''));j.devices.forEach(d=>odev.add(new Option(d[1],d[0])))});
refresh();setInterval(tick,250);
</script>"""

m.run()
