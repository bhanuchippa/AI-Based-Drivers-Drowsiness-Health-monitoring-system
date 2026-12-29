from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, fields, replace, asdict
from datetime import datetime
from enum import Enum
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np
import mediapipe as mp


try:
    import speech_recognition as sr
except Exception:
    sr = None
try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    import winsound
except ImportError:
    winsound = None

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from twilio.rest import Client
except ImportError:
    Client = None


# ==================================================
# CONFIG
# ==================================================
@dataclass
class Config:
    # --- camera / speed ---
    camera_index: int = 0
    cam_width: int = 640
    cam_height: int = 480
    process_width: int = 480              # higher = more accurate landmarks (was 320)
    process_height: int = 360             # (was 240)
    use_gaze: bool = True                 # iris tracking (slightly slower)

    # --- calibration ---
    calibration_seconds: float = 5.0
    cal_min_frames: int = 40              # minimum face frames needed to finish calibration
    ear_threshold_default: float = 0.21
    ear_open_ratio: float = 0.72          # closed threshold = open-eye EAR * ratio
    ear_reopen_ratio: float = 1.12        # eyes count as open again above closed_thr * this (hysteresis)
    perclos_ratio: float = 0.50           # PERCLOS "closed" = EAR below open-eye EAR * this (stricter, P80-style)
    adaptive_ear: bool = True
    reuse_profile: bool = False

    # --- detection ---
    pitch_sign: float = 1.0               # set to -1.0 if "HEAD DOWN" fires when you look UP
    head_down_deg: float = 28.0           # pitch change that counts as "head down"
    head_turn_deg: float = 50.0           # yaw change that counts as "looking away"
    head_tilt_deg: float = 30.0           # roll change (head lolling sideways)
    gaze_limit: float = 0.32              # iris offset that counts as "eyes off road"
    yawn_mar: float = 0.60
    yawn_seconds: float = 1.5
    nod_deg: float = 18.0                 # smaller dip that counts as a head nod for scoring
    nod_seconds: float = 0.6
    perclos_window: float = 60.0

    # --- fatigue score ---
    fatigue_caution: float = 40.0         # chime + on-screen warning
    fatigue_critical: float = 70.0        # sustained -> siren (smart mode)
    fatigue_critical_seconds: float = 10.0
    caution_repeat: float = 60.0

    # --- trigger: "smart" | "abnormal" | "both" | "either" ---
    trigger_mode: str = "smart"
    drowsy_seconds: float = 2.0           # eyes closed + head down (or "either")
    siren_eyes_closed: float = 3.0
    siren_head_down: float = 4.0
    siren_face_lost: float = 3.0
    siren_looking_away: float = 8.0
    siren_gaze_away: float = 10.0

    # --- pre-alarm warnings (beeps, no countdown) ---
    warn_eyes_closed: float = 3
    warn_head_down: float = 2
    warn_face_lost: float = 1
    warn_looking_away: float = 7
    warn_gaze_away: float = 7.0
    beep_on_looking_away: bool = False    # False = only show the on-screen flag, no beeping
    beep_on_gaze: bool = False            # eyes-off-road is shown on screen but does not beep

    # --- spoken prompts ---
    voice_prompts: bool = True            # needs: pip install pyttsx3
    speak_away_seconds: float = 2.5       # looking away this long -> "Please look forward and drive"
    speak_gaze_seconds: float = 3.5       # eyes off road this long -> same message
    speak_sleepy_seconds: float = 1.5     # eyes must stay closed this long before "Wake up. Take rest."
    speak_sleepy_on_fatigue: bool = False # True = also say it when the fatigue score is high (can fire with eyes open)
    speak_cooldown_away: float = 8.0      # seconds before repeating the look-forward message
    speak_cooldown_sleepy: float = 15.0   # seconds before repeating the wake-up message

    # --- response ---
    response_timeout: float = 30.0
    recover_seconds: float = 1.5
    pull_over_seconds: float = 5.0
    alert_delay: float = 3.0              # grace period before calls / SMS (press C to cancel)
    stop_siren_when_car_stops: bool = True
    escalation_window: float = 600.0
    call_cooldown: float = 120.0

    # --- logging / recording ---
    log_dir: str = "driver_logs"
    clip_seconds: float = 8.0
    clip_fps: float = 10.0
    telemetry: bool = False

    # --- misc ---
    use_windows_location: bool = True     # Windows Location Service (GPS / Wi-Fi), most accurate on a laptop
    use_ip_location: bool = True          # fallback: approximate, city level
    use_address_lookup: bool = True       # street address via OpenStreetMap when an alert is sent
    location_refresh: float = 30.0        # seconds between location updates (0 = once)
    mute: bool = False
    dry_run: bool = True                  # SAFETY: simulated alerts by default, use --live to send for real
    window: str = "AI Driver Safety System - ADVANCED"
    car_window: str = "Emergency Car Simulation"


# ==================================================
# CONSTANTS / LANDMARKS
# ==================================================
if not hasattr(mp, "solutions"):
    raise SystemExit("This script needs the classic MediaPipe 'solutions' API. "
                     "Install a compatible version:  pip install mediapipe==0.10.14")
mp_face = mp.solutions.face_mesh

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
NOSE, CHIN = 1, 152
MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 78, 308
R_IRIS, L_IRIS = 468, 473
POSE_IDS = [NOSE, CHIN, 33, 263, 61, 291]

# Generic 3D face model in OpenCV camera axes (x right, y down, z away from camera), mm.
# Frontal face == identity rotation.  Order matches POSE_IDS.
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),        # nose tip
    (0.0, 63.6, 12.5),      # chin
    (-43.3, -32.7, 26.0),   # right eye outer corner (appears on image-left, un-mirrored)
    (43.3, -32.7, 26.0),    # left eye outer corner
    (-28.9, 28.9, 24.1),    # right mouth corner
    (28.9, 28.9, 24.1),     # left mouth corner
], dtype=np.float64)


class State(Enum):
    CALIBRATING = 0
    MONITORING = 1
    ALERT = 2
    EMERGENCY = 3


STATE_COLORS = {
    State.CALIBRATING: (255, 200, 0),
    State.MONITORING: (0, 200, 0),
    State.ALERT: (0, 165, 255),
    State.EMERGENCY: (0, 0, 255),
}

C_INFO, C_OK, C_WARN, C_BAD = (200, 200, 200), (0, 200, 0), (0, 165, 255), (0, 0, 255)


# ==================================================
# SMALL HELPERS
# ==================================================
def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def put(img, text, pos, color=(255, 255, 255), scale=0.6, thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance_if_dark(img, brightness, limit=90.0):
    """Boost local contrast on dark frames so eyelid edges stay detectable."""
    if brightness >= limit:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((_CLAHE.apply(l), a, b)), cv2.COLOR_LAB2BGR)


class Hysteresis:
    """Debounced open/closed decision: needs `confirm` frames below the close threshold,
    and must rise above a higher threshold to count as open again."""
    def __init__(self, confirm=2):
        self.confirm = confirm
        self.reset()

    def reset(self):
        self.closed = False
        self.n = 0

    def update(self, value, close_thr, open_thr):
        if self.closed:
            if value > open_thr:
                self.closed, self.n = False, 0
        elif value < close_thr:
            self.n += 1
            if self.n >= self.confirm:
                self.closed = True
        else:
            self.n = 0
        return self.closed


class Timer:
    """How long a condition has been continuously true."""
    def __init__(self):
        self.t = None

    def update(self, cond, now):
        if cond:
            if self.t is None:
                self.t = now
            return now - self.t
        self.t = None
        return 0.0

    def reset(self):
        self.t = None


class TimeFraction:
    """Time-weighted fraction of a sliding window in which a condition was true (PERCLOS style)."""
    def __init__(self, window, min_cover=10.0):
        self.window, self.min_cover = window, min_cover
        self.reset()

    def reset(self):
        self.buf = deque()
        self.total = 0.0
        self.true = 0.0
        self.last = None

    def pause(self):
        self.last = None

    def update(self, cond, now):
        dt = 0.0 if self.last is None else min(now - self.last, 0.5)
        self.last = now
        self.buf.append((now, dt, cond))
        self.total += dt
        if cond:
            self.true += dt
        while self.buf and now - self.buf[0][0] > self.window:
            _, d, c = self.buf.popleft()
            self.total -= d
            if c:
                self.true -= d

    def value(self):
        if self.total < self.min_cover:
            return 0.0
        return clamp(self.true / self.total, 0.0, 1.0)


class RollingCounter:
    def __init__(self, window):
        self.window = window
        self.t = deque()

    def add(self, now):
        self.t.append(now)

    def count(self, now):
        while self.t and now - self.t[0] > self.window:
            self.t.popleft()
        return len(self.t)

    def reset(self):
        self.t.clear()


class BlinkTracker:
    """Separates normal blinks (< 1.2 s) from long closures (handled by timers)."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.events = deque()
        self.closed_since = None
        self.started = None
        self.total = 0

    def lost(self):
        self.closed_since = None

    def update(self, closed, now):
        if self.started is None:
            self.started = now
        if closed:
            if self.closed_since is None:
                self.closed_since = now
        elif self.closed_since is not None:
            dur = now - self.closed_since
            self.closed_since = None
            if 0.04 <= dur <= 1.2:
                self.events.append((now, dur))
                self.total += 1
        while self.events and now - self.events[0][0] > 60.0:
            self.events.popleft()

    def rate(self, now):
        if self.started is None or now - self.started < 20.0:
            return None
        return len(self.events) * 60.0 / min(60.0, now - self.started)

    def avg_duration(self):
        if len(self.events) < 3:
            return None
        return sum(d for _, d in self.events) / len(self.events)


# ==================================================
# FATIGUE ENGINE
# ==================================================
class FatigueEngine:
    """Fuses several drowsiness cues into one smoothed 0-100 score."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.perclos = TimeFraction(cfg.perclos_window)
        self.distract = TimeFraction(30.0)
        self.blinks = BlinkTracker()
        self.yawns = RollingCounter(300.0)
        self.nods = RollingCounter(120.0)
        self.score = 0.0
        self.parts = {}

    def reset(self):
        self.perclos.reset()
        self.distract.reset()
        self.blinks.reset()
        self.yawns.reset()
        self.nods.reset()
        self.score = 0.0
        self.parts = {}

    def face_lost(self):
        self.perclos.pause()
        self.distract.pause()
        self.blinks.lost()

    def update(self, now, dt):
        p = self.perclos.value()
        avg = self.blinks.avg_duration()
        parts = {
            "perclos": min(p / 0.20, 1.0) * 40.0,
            "blink": (clamp((avg - 0.20) / 0.20, 0.0, 1.0) * 15.0) if avg is not None else 0.0,
            "yawn": min(self.yawns.count(now) / 3.0, 1.0) * 15.0,
            "nod": min(self.nods.count(now) / 3.0, 1.0) * 15.0,
            "distract": min(self.distract.value() / 0.30, 1.0) * 15.0,
        }
        target = sum(parts.values())
        tau = 3.0 if target > self.score else 10.0      # rises fast, recovers slowly
        self.score += (target - self.score) * (1.0 - math.exp(-dt / tau))
        self.parts = parts

    def label(self):
        s = self.score
        if s < 25:
            return "ALERT", C_OK
        if s < self.cfg.fatigue_caution:
            return "MILD FATIGUE", (0, 220, 220)
        if s < self.cfg.fatigue_critical:
            return "DROWSY", C_WARN
        return "SEVERE", C_BAD


# ==================================================
# LOGGING / RECORDING
# ==================================================
class EventLog:
    def __init__(self, cfg: Config):
        self.dir = cfg.log_dir
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "events.csv")
        self.lock = threading.Lock()
        self.feed = deque(maxlen=8)

    def add(self, event, details="", color=C_INFO, show=True):
        ts = datetime.now()
        with self.lock:
            new = not os.path.exists(self.path)
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "event", "details"])
                w.writerow([ts.isoformat(timespec="seconds"), event, details])
        print(f"[LOG] {event} {details}")
        if show:
            self.feed.append((ts.strftime("%H:%M:%S"), f"{event} {details}".strip(), color))


def save_snapshot(cfg: Config, frame, tag):
    path = os.path.join(cfg.log_dir, f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
    threading.Thread(target=cv2.imwrite, args=(path, frame.copy()), daemon=True).start()
    return path


class Recorder:
    """Keeps the last few seconds of video so an alert can save what led up to it."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.buf = deque()
        self._last = 0.0

    def push(self, small, now):
        if now - self._last < 1.0 / self.cfg.clip_fps:
            return
        self._last = now
        self.buf.append((now, cv2.flip(small, 1)))
        while self.buf and now - self.buf[0][0] > self.cfg.clip_seconds:
            self.buf.popleft()

    def save_clip(self, tag):
        frames = list(self.buf)
        if len(frames) < 5:
            return None
        path = os.path.join(self.cfg.log_dir, f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        threading.Thread(target=self._write, args=(path, frames), daemon=True).start()
        return path

    @staticmethod
    def _write(path, frames):
        span = max(frames[-1][0] - frames[0][0], 0.1)
        fps = clamp(len(frames) / span, 4.0, 30.0)
        h, w = frames[0][1].shape[:2]
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not vw.isOpened():
            return
        for _, f in frames:
            vw.write(f)
        vw.release()


# ==================================================
# CAMERA (background thread keeps newest frame)
# ==================================================
class Camera:
    def __init__(self, cfg: Config):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(cfg.camera_index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.cam_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cam_height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.opened = self.cap.isOpened()
        self._frame, self._id = None, 0
        self._lock = threading.Lock()
        self._stop = False
        if self.opened:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = f
                    self._id += 1
            else:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            return self._frame, self._id

    def release(self):
        self._stop = True
        time.sleep(0.05)
        self.cap.release()


# ==================================================
# ALARM  (0 off, 1 caution chime, 2 warning beeps, 3 siren)
# ==================================================
class AlarmPlayer:
    SR = 22050

    def __init__(self, muted=False):
        self.level = 0
        self.muted = muted
        self._halt = threading.Event()
        self._cache = {}
        self._use_sd = sd is not None and winsound is None
        threading.Thread(target=self._run, daemon=True).start()

    def set_level(self, level):
        self.level = level

    def close(self):
        self.level = 0
        self._halt.set()

    def _wave(self, freq, ms):
        key = (freq, ms)
        if key not in self._cache:
            n = int(self.SR * ms / 1000)
            t = np.arange(n) / self.SR
            w = 0.35 * np.sin(2 * np.pi * freq * t)
            fade = min(n // 10, 400)
            if fade > 0:
                ramp = np.linspace(0, 1, fade)
                w[:fade] *= ramp
                w[-fade:] *= ramp[::-1]
            self._cache[key] = w.astype(np.float32)
        return self._cache[key]

    def _tone(self, freq, ms):
        if self.muted or self._halt.is_set():
            return
        try:
            if winsound:
                winsound.Beep(int(freq), int(ms))
            elif self._use_sd:
                sd.play(self._wave(freq, ms), self.SR)
                sd.wait()
            else:
                print("\a", end="", flush=True)
                self._halt.wait(ms / 1000)
        except Exception:
            self._use_sd = False
            self._halt.wait(ms / 1000)

    def _pause(self, sec, level):
        end = time.time() + sec
        while time.time() < end and self.level == level and not self._halt.is_set():
            time.sleep(0.03)

    def _run(self):
        while not self._halt.is_set():
            lv = self.level
            if lv == 0 or self.muted:
                self._halt.wait(0.05)
                continue
            if lv == 1:
                self._tone(660, 200)
                self._pause(1.5, 1)
            elif lv == 2:
                self._tone(1000, 140)
                self._pause(0.08, 2)
                self._tone(1000, 140)
                self._pause(0.40, 2)
            else:
                self._tone(960, 420)
                if self.level == 3:
                    self._tone(770, 420)


# ==================================================
# SECRETS  (environment variable OR secrets.json next to the script)
# ==================================================
def _load_secrets():
    for base in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        path = os.path.join(base, "secrets.json")
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    return {k: str(v) for k, v in json.load(f).items()}
            except Exception as e:
                print("[CONFIG] Could not read secrets.json:", e)
    return {}


_SECRETS = _load_secrets()


def secret(name, default=None):
    return os.getenv(name) or _SECRETS.get(name) or default


# ==================================================
# LOCATION
# ==================================================
WIN_LOCATION_PS = r"""
Add-Type -AssemblyName System.Device
$w = New-Object System.Device.Location.GeoCoordinateWatcher([System.Device.Location.GeoPositionAccuracy]::High)
$w.Start()
$t = 0
while (($w.Status -ne 'Ready') -and ($t -lt 120)) { Start-Sleep -Milliseconds 100; $t++ }
$c = $w.Position.Location
if ($c.IsUnknown) { exit 1 }
$i = [Globalization.CultureInfo]::InvariantCulture
$c.Latitude.ToString($i) + ',' + $c.Longitude.ToString($i) + ',' + $c.HorizontalAccuracy.ToString($i)
"""


def parse_win_location(text):
    """'lat,lon,accuracy' -> (lat, lon, accuracy_m) or None."""
    try:
        lat, lon, acc = (float(x) for x in text.strip().splitlines()[-1].split(","))
        if lat == 0 and lon == 0:
            return None
        return lat, lon, acc
    except Exception:
        return None


class Locator:
    """Tries: fixed coordinates -> Windows Location Service -> IP lookup. Refreshes in the background."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.data = {"lat": None, "lon": None, "source": "unknown", "accuracy": None, "address": None}
        self._halt = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def close(self):
        self._halt.set()

    def _loop(self):
        while not self._halt.is_set():
            try:
                self.refresh()
            except Exception as e:
                print("[LOCATION] refresh failed:", e)
            if self.cfg.location_refresh <= 0:
                return
            self._halt.wait(self.cfg.location_refresh)

    def _set(self, lat, lon, source, acc=None):
        moved = self.data["lat"] is None or abs(float(self.data["lat"]) - float(lat)) > 0.0005 \
            or abs(float(self.data["lon"]) - float(lon)) > 0.0005
        self.data.update(lat=lat, lon=lon, source=source, accuracy=acc)
        if moved:
            self.data["address"] = None
            print(f"[LOCATION] {lat:.5f},{lon:.5f}  source={source}" + (f"  accuracy~{acc:.0f}m" if acc else ""))

    def refresh(self):
        lat, lon = secret("LATITUDE"), secret("LONGITUDE")
        if lat and lon:
            self._set(float(lat), float(lon), "configured")
            return
        if self.cfg.use_windows_location and os.name == "nt":
            try:
                out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", WIN_LOCATION_PS],
                                     capture_output=True, text=True, timeout=20,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                r = parse_win_location(out.stdout)
                if r:
                    self._set(r[0], r[1], "Windows location", r[2])
                    return
                if self.data["source"] == "unknown":
                    print("[LOCATION] Windows location unavailable. Turn on Settings > Privacy > Location "
                          "(and 'Let desktop apps access your location').")
            except Exception as e:
                print("[LOCATION] Windows location error:", e)
        if self.cfg.use_ip_location and self.data["source"] in ("unknown", "IP (approximate)"):
            try:
                with urllib.request.urlopen("http://ip-api.com/json/?fields=lat,lon,status", timeout=4) as r:
                    d = json.loads(r.read().decode())
                if d.get("status") == "success":
                    self._set(d["lat"], d["lon"], "IP (approximate)", 5000.0)
            except Exception as e:
                print("[LOCATION] IP lookup failed:", e)

    def wait(self, seconds):
        end = time.time() + seconds
        while self.data["lat"] is None and time.time() < end:
            time.sleep(0.2)

    def link(self):
        if self.data["lat"] is None:
            return None
        return f"https://maps.google.com/?q={self.data['lat']},{self.data['lon']}"

    def address(self):
        """Street address from OpenStreetMap (cached per position). Returns None if unavailable."""
        d = self.data
        if d["lat"] is None or not self.cfg.use_address_lookup:
            return None
        if d["address"]:
            return d["address"]
        try:
            url = ("https://nominatim.openstreetmap.org/reverse?format=jsonv2&zoom=18"
                   f"&lat={d['lat']}&lon={d['lon']}")
            req = urllib.request.Request(url, headers={"User-Agent": "DriverSafetySystem/1.0"})
            with urllib.request.urlopen(req, timeout=5) as r:
                d["address"] = json.loads(r.read().decode()).get("display_name")
        except Exception as e:
            print("[LOCATION] Address lookup failed:", e)
        return d["address"]

    def summary(self):
        d = self.data
        if d["lat"] is None:
            return "unknown"
        acc = f" +/-{d['accuracy']:.0f}m" if d["accuracy"] else ""
        return f"{float(d['lat']):.5f},{float(d['lon']):.5f} ({d['source']}{acc})"


# ==================================================
# NOTIFIERS
# ==================================================
def explain_twilio_error(err):
    hints = {
        21608: "Trial account: destination number not verified (Console > Verified Caller IDs).",
        21219: "Trial account: destination number not verified.",
        21215: "Calls to this country are disabled (Console > Voice > Settings > Geo permissions).",
        21214: "Destination is not a valid phone number.",
        21211: "Destination number invalid. Use +countrycode format.",
        21212: "TWILIO_FROM is not a valid Twilio number.",
        21606: "TWILIO_FROM is not a Twilio number you own / not voice capable.",
        20003: "Authentication failed. Check TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN.",
        20404: "Account SID not found. Check TWILIO_ACCOUNT_SID.",
    }
    return hints.get(getattr(err, "code", None), "")


class TwilioNotifier:
    name = "Twilio"

    def __init__(self, log: EventLog):
        self.log = log
        # These are the NAMES of the settings (environment variables or keys in secrets.json),
        # not the values themselves.
        self.sid = secret("TWILIO_ACCOUNT_SID")
        self.token = secret("TWILIO_AUTH_TOKEN")
        self.from_ = secret("TWILIO_FROM")
        self.call_to = secret("EMERGENCY_NUMBER")
        self.sms = [n.strip() for n in secret("SMS_CONTACTS", "").split(",") if n.strip()]

    def ready(self):
        return Client is not None and all([self.sid, self.token, self.from_]) and bool(self.call_to or self.sms)

    def describe(self):
        out = ["twilio package: " + ("installed" if Client else "MISSING (pip install twilio)")]
        for k, v in (("TWILIO_ACCOUNT_SID", self.sid), ("TWILIO_AUTH_TOKEN", self.token),
                     ("TWILIO_FROM", self.from_), ("EMERGENCY_NUMBER", self.call_to)):
            out.append(f"{k}: {'set' if v else 'MISSING'}")
        out.append(f"SMS_CONTACTS: {len(self.sms)} number(s)")
        if self.sid and not self.sid.startswith("AC"):
            out.append("TWILIO_ACCOUNT_SID should start with 'AC'")
        for k, v in (("TWILIO_FROM", self.from_), ("EMERGENCY_NUMBER", self.call_to)):
            if v and not v.startswith("+"):
                out.append(f"{k} must be in +countrycode format")
        return out

    def _call(self, client, loc, address):
        where = ""
        if address:
            where = f"<Pause length='1'/><Say voice='alice' language='en-IN'>Location: {xml_escape(address)}.</Say>"
        elif loc["lat"] is not None:
            where = "<Pause length='1'/><Say voice='alice' language='en-IN'>The exact location was sent by text message.</Say>"
        attempts = [
            ("custom message", dict(twiml=(
                "<Response><Pause length='1'/>"
                "<Say voice='alice' language='en-IN'>Emergency alert. The driver is unresponsive. "
                "The vehicle is stopping at the roadside. Please send help.</Say><Pause length='1'/>"
                "<Say voice='alice' language='en-IN'>Repeating. The driver is unresponsive. "
                "Please send help.</Say>" + where + "</Response>"))),
            ("demo message", dict(url="http://demo.twilio.com/docs/voice.xml")),
        ]
        for label, kwargs in attempts:
            try:
                call = client.calls.create(to=self.call_to, from_=self.from_, **kwargs)
                self.log.add("CALL_PLACED", f"{label} sid={call.sid}", C_WARN)
                time.sleep(6)
                try:
                    final = client.calls(call.sid).fetch()
                    self.log.add("CALL_STATUS", f"{final.status}", C_INFO)
                except Exception as e:
                    print("[TWILIO] Could not read call status:", e)
                return True
            except Exception as e:
                hint = explain_twilio_error(e)
                self.log.add("CALL_FAILED", f"{label}: {e}", C_BAD)
                if hint:
                    print("[TWILIO HINT]", hint)
                    break
        return False

    def send(self, reason, loc, link, address=None):
        client = Client(self.sid, self.token)

        # SMS first: it is fast and reliable. The call follows (it waits a few seconds for status).
        note = "" if loc["source"] == "configured" else f" ({loc['source']})"
        body = (f"EMERGENCY: Driver unresponsive ({reason}). Vehicle stopping at roadside. "
                f"Location{note}: {link or 'unknown'}" + (f" | Near: {address}" if address else ""))
        for num in dict.fromkeys(self.sms + ([self.call_to] if self.call_to else [])):
            try:
                msg = client.messages.create(to=num, from_=self.from_, body=body)
                self.log.add("SMS_SENT", f"to={num} sid={msg.sid}", C_WARN)
            except Exception as e:
                self.log.add("SMS_FAILED", f"{num}: {e}", C_BAD)

        if self.call_to:
            self._call(client, loc, address)


class TelegramNotifier:
    name = "Telegram"

    def __init__(self, log: EventLog):
        self.log = log
        self.token = secret("TELEGRAM_BOT_TOKEN")
        self.chat = secret("TELEGRAM_CHAT_ID")

    def ready(self):
        return bool(self.token and self.chat)

    def describe(self):
        return [f"TELEGRAM_BOT_TOKEN: {'set' if self.token else 'missing'}",
                f"TELEGRAM_CHAT_ID: {'set' if self.chat else 'missing'}"]

    def _post(self, method, data):
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), method="POST")
        urllib.request.urlopen(req, timeout=8).read()

    def send(self, reason, loc, link, address=None):
        try:
            self._post("sendMessage", {"chat_id": self.chat,
                                       "text": f"EMERGENCY: driver unresponsive ({reason}). "
                                               f"Vehicle stopping at roadside.\n{link or 'Location unknown'}"
                                               + (f"\nNear: {address}" if address else "")})
            if loc["lat"] is not None:
                self._post("sendLocation", {"chat_id": self.chat, "latitude": loc["lat"], "longitude": loc["lon"]})
            self.log.add("TELEGRAM_SENT", "", C_WARN)
        except Exception as e:
            self.log.add("TELEGRAM_FAILED", str(e), C_BAD)


class AlertCenter:
    def __init__(self, cfg: Config, log: EventLog, locator: Locator):
        self.cfg, self.log, self.locator = cfg, log, locator
        self.notifiers = [TwilioNotifier(log), TelegramNotifier(log)]
        self.lock = threading.Lock()
        self.last = 0.0
        self.status = "idle"

    def describe(self):
        for n in self.notifiers:
            state = "READY" if n.ready() else "not configured"
            print(f"[CONFIG] {n.name}: {state}")
            if not n.ready():
                for line in n.describe():
                    print(f"[CONFIG]    {line}")
        if self.cfg.dry_run:
            print("[CONFIG] DRY RUN: no calls or messages will be sent. Use --live to send for real.")
        else:
            print("[CONFIG] LIVE MODE: real calls / messages WILL be sent on emergencies.")

    def dispatch(self, reason):
        threading.Thread(target=self._run, args=(reason,), daemon=True).start()

    def _run(self, reason):
        with self.lock:
            if time.time() - self.last < self.cfg.call_cooldown:
                self.status = "skipped (cooldown)"
                self.log.add("ALERT_SKIPPED", "cooldown active", C_INFO)
                return
            ready = [n for n in self.notifiers if n.ready()]
            if self.cfg.dry_run:
                self.status = "dry-run (nothing sent)"
                self.log.add("DRY_RUN", f"would notify via {[n.name for n in ready] or 'nobody'}: {reason}", C_WARN)
                self.last = time.time()
                return
            if not ready:
                self.status = "no notifier configured"
                self.log.add("ALERT_SKIPPED", "no notifier configured", C_BAD)
                return
            self.status = "sending..."
            link = self.locator.link()
            address = self.locator.address()
            self.log.add("LOCATION", f"{self.locator.summary()} {address or ''}".strip(), C_INFO)
            for n in ready:
                try:
                    n.send(reason, self.locator.data, link, address)
                except Exception as e:
                    self.log.add("NOTIFY_ERROR", f"{n.name}: {e}", C_BAD)
            self.status = "sent"
            self.last = time.time()


# ==================================================
# FACE ANALYSIS
# ==================================================
@dataclass
class Obs:
    face: bool = False
    ear: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    gaze_x: float = 0.5
    face_size: float = 0.0
    brightness: float = 0.0
    pts: object = None
    nose_line: object = None


def ear_of(pts, idx):
    p = pts[idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2.0 * h + 1e-6)


class FaceAnalyzer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=cfg.use_gaze,
                                     min_detection_confidence=0.6, min_tracking_confidence=0.6)
        self.idx = RIGHT_EYE + LEFT_EYE + POSE_IDS + [MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT]
        if cfg.use_gaze:
            self.idx += [R_IRIS, L_IRIS]
        self._rvec = self._tvec = None
        self._ear = None
        self._ang = None
        self._gaze = None

    def close(self):
        self.mesh.close()

    def analyze(self, frame):
        cfg = self.cfg
        H, W = frame.shape[:2]
        small = cv2.resize(frame, (cfg.process_width, cfg.process_height), interpolation=cv2.INTER_AREA)
        obs = Obs(brightness=float(small.mean()))
        # brightness is measured before enhancement so the LOW LIGHT flag stays honest
        rgb = cv2.cvtColor(enhance_if_dark(small, obs.brightness), cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            self._rvec = self._tvec = None
            return obs, small

        lm = res.multi_face_landmarks[0].landmark
        pts = np.zeros((478, 2), dtype=np.float32)
        for i in self.idx:
            pts[i, 0] = lm[i].x * W
            pts[i, 1] = lm[i].y * H
        obs.face, obs.pts = True, pts

        # --- eyes / mouth ---
        er, el = ear_of(pts, RIGHT_EYE), ear_of(pts, LEFT_EYE)
        # If the eyes disagree a lot, one is probably foreshortened / occluded: trust the more open one.
        raw = (er + el) / 2 if abs(er - el) < 0.35 * max(er, el, 1e-6) else max(er, el)
        self._ear = raw if self._ear is None else 0.5 * self._ear + 0.5 * raw
        obs.ear = float(self._ear)
        obs.mar = float(np.linalg.norm(pts[MOUTH_TOP] - pts[MOUTH_BOTTOM]) /
                        (np.linalg.norm(pts[MOUTH_LEFT] - pts[MOUTH_RIGHT]) + 1e-6))
        obs.face_size = float(np.linalg.norm(pts[33] - pts[263]) / W)

        # --- head pose (solvePnP) ---
        img = np.array([pts[i] for i in POSE_IDS], dtype=np.float64)
        cam = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1]], dtype=np.float64)
        try:
            if self._rvec is None:
                ok, rvec, tvec = cv2.solvePnP(MODEL_3D, img, cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
            else:
                ok, rvec, tvec = cv2.solvePnP(MODEL_3D, img, cam, None, self._rvec.copy(),
                                              self._tvec.copy(), True, cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            ok = False
        if ok and tvec[2] > 0:
            self._rvec, self._tvec = rvec, tvec
            R, _ = cv2.Rodrigues(rvec)
            sy = math.hypot(R[0, 0], R[1, 0])
            ang = np.array([math.degrees(math.atan2(R[2, 1], R[2, 2])),     # pitch
                            math.degrees(math.atan2(-R[2, 0], sy)),          # yaw
                            math.degrees(math.atan2(R[1, 0], R[0, 0]))])     # roll
            self._ang = ang if self._ang is None else 0.6 * self._ang + 0.4 * ang
            tip, _ = cv2.projectPoints(np.array([[0.0, 0.0, -80.0]]), rvec, tvec, cam, None)
            obs.nose_line = (tuple(pts[NOSE].astype(int)), tuple(tip[0][0].astype(int)))
        else:
            self._rvec = self._tvec = None
        if self._ang is not None:
            obs.pitch, obs.yaw, obs.roll = (float(a) for a in self._ang)

        # --- gaze (iris position inside the eye, horizontal) ---
        if cfg.use_gaze and len(lm) > L_IRIS:
            r = (pts[R_IRIS][0] - pts[33][0]) / (pts[133][0] - pts[33][0] + 1e-6)
            l = (pts[L_IRIS][0] - pts[362][0]) / (pts[263][0] - pts[362][0] + 1e-6)
            g = float(clamp((r + l) / 2, -0.5, 1.5))
            self._gaze = g if self._gaze is None else 0.5 * self._gaze + 0.5 * g
            obs.gaze_x = self._gaze
        return obs, small


# ==================================================
# BASELINE (calibration profile)
# ==================================================
@dataclass
class Baseline:
    ear_thr: float = 0.21
    open_ear: float = 0.30
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    gaze_x: float = 0.5
    mar: float = 0.1
    yawn_thr: float = 0.6
    saved: str = ""

    def save(self, path):
        self.saved = datetime.now().isoformat(timespec="seconds")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return Baseline(**{k: v for k, v in d.items() if k in Baseline.__dataclass_fields__})
        except Exception:
            return None


# ==================================================
# CAR SIMULATION
# ==================================================
def draw_car_sim(elapsed, T, status, countdown):
    w, h = 800, 450
    s = np.zeros((h, w, 3), dtype=np.uint8)
    s[:] = (200, 215, 235)
    p = clamp(elapsed / T, 0.0, 1.0)
    ease = p * p * (3 - 2 * p)
    speed = 80 * (1 - ease)
    dist = 80 * T * (p - p ** 3 + p ** 4 / 2)           # integral of the speed profile

    cv2.rectangle(s, (0, 150), (w, 330), (60, 60, 60), -1)      # road
    cv2.rectangle(s, (0, 330), (w, 375), (95, 95, 95), -1)      # shoulder
    cv2.line(s, (0, 330), (w, 330), (255, 255, 255), 3)
    off = int(dist * 4) % 120
    for x in range(-120, w + 120, 120):
        cv2.rectangle(s, (x - off, 238), (x - off + 60, 244), (255, 255, 255), -1)
    cv2.rectangle(s, (0, 375), (w, h), (60, 130, 60), -1)

    x, y = 240, int(165 + 125 * ease)
    cv2.rectangle(s, (x, y), (x + 150, y + 55), (0, 0, 220), -1)
    cv2.rectangle(s, (x + 35, y - 35), (x + 115, y), (0, 0, 180), -1)
    cv2.rectangle(s, (x + 45, y - 28), (x + 75, y - 5), (200, 230, 255), -1)
    cv2.rectangle(s, (x + 80, y - 28), (x + 105, y - 5), (200, 230, 255), -1)
    cv2.circle(s, (x + 35, y + 55), 15, (0, 0, 0), -1)
    cv2.circle(s, (x + 115, y + 55), 15, (0, 0, 0), -1)
    if int(elapsed * 2) % 2 == 0:
        cv2.circle(s, (x + 5, y + 10), 7, (0, 165, 255), -1)
        cv2.circle(s, (x + 145, y + 10), 7, (0, 165, 255), -1)

    put(s, "EMERGENCY VEHICLE SIMULATION", (20, 40), (0, 0, 255), 0.8)
    put(s, f"SPEED: {int(speed)} km/h", (600, 40), (0, 0, 0), 0.7)
    put(s, "CAR STOPPED - HAZARDS ON" if p >= 1 else "PULLING OVER...", (20, 100),
        (0, 140, 0) if p >= 1 else (0, 120, 200), 0.8)
    if countdown is not None:
        put(s, f"Alerts in {countdown:.0f}s - press C in main window to cancel", (20, 415), (0, 100, 255), 0.65)
    else:
        put(s, f"Alerts: {status}  (press C in main window to close)", (20, 415), (0, 0, 0), 0.65)
    return s


# ==================================================
# TRIGGER LOGIC
# ==================================================
def evaluate_trigger(cfg: Config, d, sens):
    """Returns the reason for a siren, or '' if everything is fine."""
    mode = cfg.trigger_mode
    s = lambda x: x * sens
    if mode == "either":
        return "eyes closed or head down" if d["any"] >= s(cfg.drowsy_seconds) else ""
    if d["both"] >= s(cfg.drowsy_seconds):
        return "eyes closed + head down"
    if mode == "both":
        return ""
    if d["closed"] >= s(cfg.siren_eyes_closed):
        return "microsleep (eyes closed)"
    if d["head"] >= s(cfg.siren_head_down):
        return "head down"
    if d["lost"] >= s(cfg.siren_face_lost):
        return "face lost"
    if d["away"] >= s(cfg.siren_looking_away):
        return "looking away"
    if d["gaze"] >= s(cfg.siren_gaze_away):
        return "eyes off road"
    if mode == "smart" and d["crit"] >= cfg.fatigue_critical_seconds:
        return "critical fatigue score"
    return ""


# ==================================================
# VOICE (optional)
# ==================================================
class VoiceAssistant:
    """Optional background English voice command listener and speech output.

    Text-to-speech runs on ONE dedicated thread that creates and owns the pyttsx3 engine
    (pyttsx3 is not thread-safe, especially on Windows).
    """
    def __init__(self, command_queue):
        self.commands = command_queue
        self.stop_event = threading.Event()
        self.recognizer = sr.Recognizer() if sr else None
        self.speech_q = queue.Queue()
        self._last_said = {}
        self.backend = self._pick_backend()
        print("[VOICE] Text-to-speech backend:", self.backend or "NONE (messages will only print)")
        threading.Thread(target=self._speech_loop, daemon=True).start()

    # ----- speech output -----
    # Backends (first that works wins): Windows built-in voice (PowerShell / SAPI, no install needed),
    # macOS `say`, Linux espeak / spd-say, then pyttsx3 as a last resort.
    def _pick_backend(self):
        if os.name == "nt":
            return "powershell"
        if sys.platform == "darwin" and shutil.which("say"):
            return "say"
        for exe in ("espeak-ng", "espeak", "spd-say"):
            if shutil.which(exe):
                return exe
        return "pyttsx3" if pyttsx3 else None

    def _say_with(self, backend, text):
        try:
            if backend == "powershell":
                safe = text.replace("'", "''")
                cmd = ("Add-Type -AssemblyName System.Speech; "
                       "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                       f"$s.Speak('{safe}')")
                r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                                   capture_output=True, text=True, timeout=30,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if r.returncode != 0:
                    print("[VOICE] PowerShell speech failed:", (r.stderr or "").strip()[:200])
                    return False
                return True
            if backend == "pyttsx3":
                eng = pyttsx3.init()            # fresh engine each time avoids the "silent after first use" bug
                eng.setProperty("rate", 165)
                eng.say(text)
                eng.runAndWait()
                return True
            subprocess.run([backend, text], timeout=30, capture_output=True)   # say / espeak / spd-say
            return True
        except Exception as e:
            print(f"[VOICE] {backend} speech error:", e)
            return False

    def _speech_loop(self):
        backend = self.backend
        while not self.stop_event.is_set():
            try:
                text = self.speech_q.get(timeout=0.5)
            except queue.Empty:
                continue
            ok = self._say_with(backend, text) if backend else False
            if not ok and backend != "pyttsx3" and pyttsx3:
                ok = self._say_with("pyttsx3", text)
            if not ok:
                print("[VOICE] Could not speak (no working text-to-speech). Message was:", text)
            self.speech_q.task_done()

    def speak(self, text):
        print("[VOICE]", text)
        self.speech_q.put(text)

    def wait_done(self):
        self.speech_q.join()

    def say_once(self, key, text, cooldown):
        """Speak `text` unless the same `key` was spoken less than `cooldown` seconds ago."""
        now = time.time()
        if now - self._last_said.get(key, 0.0) < cooldown or self.speech_q.qsize() > 1:
            return
        self._last_said[key] = now
        self.speak(text)

    # ----- voice commands -----
    def start(self):
        if not self.recognizer:
            print("[VOICE] Install SpeechRecognition (+ pyaudio) to enable voice commands.")
            return
        threading.Thread(target=self._listen_loop, daemon=True).start()
        self.speak("DriveGuard voice assistant is ready.")

    def _listen_loop(self):
        try:
            mic = sr.Microphone()
        except Exception as e:
            print("[VOICE] Microphone unavailable:", e)
            return
        while not self.stop_event.is_set():
            try:
                with mic as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.25)
                    audio = self.recognizer.listen(source, timeout=2, phrase_time_limit=4)
                text = self.recognizer.recognize_google(audio, language="en-IN").lower()
                print("[VOICE COMMAND]", text)
                if any(x in text for x in ("start monitoring", "start driveguard")):
                    self.commands.put("start")
                elif any(x in text for x in ("silence alarm", "stop alarm", "mute alarm")):
                    self.commands.put("silence")
                elif any(x in text for x in ("i am awake", "i'm awake", "awake", "cancel alert", "cancel emergency")):
                    self.commands.put("ack")
                elif "status" in text:
                    self.commands.put("status")
                elif "repeat" in text:
                    self.commands.put("repeat")
                elif "test emergency" in text:
                    self.commands.put("test")
            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                continue
            except Exception as e:
                print("[VOICE] Listening error:", e)
                self.stop_event.wait(1)

    def close(self):
        self.stop_event.set()


# ==================================================
# APPLICATION
# ==================================================
class DriverSafetyApp:
    PANEL_W = 330

    def __init__(self, cfg: Config):
        self.cfg = cfg
        os.makedirs(cfg.log_dir, exist_ok=True)
        self.profile_path = os.path.join(cfg.log_dir, "profile.json")
        self.log = EventLog(cfg)
        self.locator = Locator(cfg)
        self.alerts = AlertCenter(cfg, self.log, self.locator)
        self.alarm = AlarmPlayer(muted=cfg.mute)
        self.recorder = Recorder(cfg)
        self.fatigue = FatigueEngine(cfg)

        self.timer_names = ("both", "any", "closed", "head", "lost", "away", "gaze",
                            "yawn", "nod", "crit", "awake")
        self.T = {n: Timer() for n in self.timer_names}
        self.eye_hyst = Hysteresis(confirm=2)

        self.base = Baseline(ear_thr=cfg.ear_threshold_default)
        self.ear_thr = cfg.ear_threshold_default
        self.open_buf = deque(maxlen=1200)
        self.last_adapt = time.time()

        self.state = State.CALIBRATING
        self.cal, self.cal_start = [], time.time()
        self.alarm_since = self.emergency_since = 0.0
        self.trigger_reason = ""
        self.dispatched = False
        self.yawn_active = self.nod_active = False
        self.last_caution, self.caution_until = -1e9, 0.0
        self.recent_alerts = deque()
        self.hist = deque(maxlen=180)
        self.last_hist = 0.0

        self.hud = {"pd": 0.0, "yd": 0.0, "rd": 0.0, "gz": 0.0, "flags": [], "face": False,
                    "ear": 0.0, "mar": 0.0, "brightness": 0.0, "face_size": 0.0}
        self.stats = {"alerts": 0, "emergencies": 0, "responded": 0, "cancelled": 0, "dismissed": 0,
                      "yawns": 0, "nods": 0, "max_fatigue": 0.0, "triggers": {}}
        self.frames, self.fatigue_sum = 0, 0.0
        self.session_start = time.time()
        self.tele_file = self.tele_writer = None
        self.voice_commands = queue.Queue()
        self.voice = VoiceAssistant(self.voice_commands)

        if cfg.reuse_profile:
            b = Baseline.load(self.profile_path)
            if b:
                self.base, self.ear_thr = b, b.ear_thr
                self.state = State.MONITORING
                self.log.add("PROFILE_LOADED", f"saved {b.saved}", C_OK)

    # ---------- state helpers ----------
    def sensitivity(self, now):
        while self.recent_alerts and now - self.recent_alerts[0] > self.cfg.escalation_window:
            self.recent_alerts.popleft()
        n = len(self.recent_alerts)
        return 1.0 if n == 0 else 0.85 if n == 1 else 0.75

    def reset_timers(self):
        for t in self.T.values():
            t.reset()
        self.eye_hyst.reset()

    def close_car_window(self):
        try:
            cv2.destroyWindow(self.cfg.car_window)
        except cv2.error:
            pass

    def start_calibration(self, now):
        self.state = State.CALIBRATING
        self.cal, self.cal_start = [], now
        self.alarm.set_level(0)
        self.reset_timers()
        self.fatigue.reset()
        self.close_car_window()
        self.log.add("CALIBRATING", "", C_INFO)

    def finish_calibration(self):
        a = np.array(self.cal)
        # drop blink frames so the "open eye" level is not dragged down
        keep = a[a[:, 0] > 0.80 * np.median(a[:, 0])]
        if len(keep) < 20:
            keep = a
        # the driver must actually be looking forward and holding still during calibration
        if np.std(keep[:, 1]) > 6.0 or np.std(keep[:, 2]) > 6.0:
            self.log.add("CAL_RETRY", "head moved during calibration, retrying", C_WARN)
            self.voice.speak("Please look straight ahead and hold still.")
            self.start_calibration(time.time())
            return
        open_ear = float(np.percentile(keep[:, 0], 70))
        thr = float(clamp(open_ear * self.cfg.ear_open_ratio, 0.15, 0.27))
        mar = float(np.median(keep[:, 5]))
        self.base = Baseline(ear_thr=thr, open_ear=open_ear, pitch=float(np.median(keep[:, 1])),
                             yaw=float(np.median(keep[:, 2])), roll=float(np.median(keep[:, 3])),
                             gaze_x=float(np.median(keep[:, 4])), mar=mar,
                             yawn_thr=max(self.cfg.yawn_mar, mar + 0.40))
        self.ear_thr = thr
        self.open_buf.clear()
        self.base.save(self.profile_path)
        self.state = State.MONITORING
        self.log.add("CALIBRATED", f"ear_thr={thr:.3f} open_ear={open_ear:.3f} "
                                   f"pitch={self.base.pitch:.1f} yaw={self.base.yaw:.1f}", C_OK)

    def reset(self, why="manual"):
        self.alarm.set_level(0)
        self.state = State.MONITORING
        self.reset_timers()
        self.fatigue.reset()
        self.dispatched = False
        self.close_car_window()
        self.log.add("RESET", why, C_INFO)

    def enter_alert(self, why, now, frame):
        self.state = State.ALERT
        self.alarm_since, self.trigger_reason = now, why
        self.T["awake"].reset()
        self.alarm.set_level(3)
        self.recent_alerts.append(now)
        self.stats["alerts"] += 1
        self.stats["triggers"][why] = self.stats["triggers"].get(why, 0) + 1
        snap = save_snapshot(self.cfg, frame, "alert")
        clip = self.recorder.save_clip("alert")
        if why in ("looking away", "eyes off road", "face lost", "head down"):
            self.voice.speak("Please look forward and drive.")
        else:
            self.voice.speak("Wake up. Take rest. Say I am awake.")
        self.log.add("ALERT", f"{why} snap={os.path.basename(snap)} clip={os.path.basename(clip) if clip else '-'}", C_WARN)

    def enter_emergency(self, now, why):
        self.state = State.EMERGENCY
        self.emergency_since, self.trigger_reason = now, why
        self.dispatched = False
        self.alarm.set_level(3)
        self.stats["emergencies"] += 1
        # open the simulation window explicitly, in front of the main window
        cv2.namedWindow(self.cfg.car_window, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(self.cfg.car_window, 40, 40)
        try:
            cv2.setWindowProperty(self.cfg.car_window, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass
        self.voice.speak("Emergency simulation activated. Please pull over safely.")
        self.log.add("EMERGENCY", why, C_BAD)
        print("\n====== EMERGENCY: driver unresponsive, car pulling over (simulation) ======\n")

    def acknowledge(self, now):
        if self.state == State.ALERT:
            self.alarm.set_level(0)
            self.state = State.MONITORING
            self.reset_timers()
            self.stats["responded"] += 1
            self.log.add("ACKNOWLEDGED", "driver pressed C", C_OK)
        elif self.state == State.EMERGENCY and not self.dispatched:
            self.alarm.set_level(0)
            self.state = State.MONITORING
            self.reset_timers()
            self.close_car_window()
            self.stats["cancelled"] += 1
            self.log.add("EMERGENCY_CANCELLED", "before alerts were sent", C_OK)
        elif self.state == State.EMERGENCY and self.dispatched:
            # Calls / messages cannot be recalled, but the driver can dismiss the simulation.
            self.alarm.set_level(0)
            self.state = State.MONITORING
            self.reset_timers()
            self.fatigue.reset()
            self.dispatched = False
            self.close_car_window()
            self.stats["dismissed"] += 1
            self.log.add("EMERGENCY_DISMISSED", "alerts had already been sent", C_WARN)

    # ---------- drawing ----------
    def draw_overlay(self, frame, obs):
        if obs.face:
            pts = obs.pts
            for i in RIGHT_EYE + LEFT_EYE:
                cv2.circle(frame, (int(pts[i, 0]), int(pts[i, 1])), 1, (0, 255, 255), -1)
            if self.cfg.use_gaze:
                for i in (R_IRIS, L_IRIS):
                    cv2.circle(frame, (int(pts[i, 0]), int(pts[i, 1])), 2, (0, 255, 0), -1)
            if obs.nose_line:
                cv2.line(frame, obs.nose_line[0], obs.nose_line[1], (255, 128, 0), 2)

    def draw_panel(self, H, now):
        PW, hud = self.PANEL_W, self.hud
        p = np.full((H, PW, 3), (26, 26, 30), np.uint8)
        sep = (70, 70, 76)
        put(p, "DRIVER SAFETY  ADVANCED", (14, 26), (255, 255, 255), 0.6, 2)
        cv2.line(p, (14, 36), (PW - 14, 36), sep, 1)

        put(p, f"STATE  {self.state.name}", (14, 60), STATE_COLORS[self.state], 0.6, 2)
        extra = []
        if self.cfg.dry_run:
            extra.append("DRY")
        else:
            extra.append("LIVE")
        if self.alarm.muted:
            extra.append("MUTED")
        sens = self.sensitivity(now)
        if sens < 1.0:
            extra.append(f"THR x{sens:.2f}")
        if extra:
            put(p, " ".join(extra), (PW - 150, 60), (0, 165, 255), 0.42, 1)

        score = self.fatigue.score
        label, lcol = self.fatigue.label()
        put(p, f"FATIGUE {score:3.0f}/100  {label}", (14, 90), lcol, 0.5, 1)
        bx, by, bw, bh = 14, 98, PW - 28, 14
        cv2.rectangle(p, (bx, by), (bx + bw, by + bh), (50, 50, 56), -1)
        cv2.rectangle(p, (bx, by), (bx + int(bw * score / 100), by + bh), lcol, -1)
        for thr in (self.cfg.fatigue_caution, self.cfg.fatigue_critical):
            tx = bx + int(bw * thr / 100)
            cv2.line(p, (tx, by - 2), (tx, by + bh + 2), (255, 255, 255), 1)
        cv2.rectangle(p, (bx, by), (bx + bw, by + bh), sep, 1)

        now_blink = self.fatigue.blinks.rate(now)
        avg = self.fatigue.blinks.avg_duration()
        rows = [
            ("EAR", f"{hud['ear']:.2f}/{self.ear_thr:.2f}", "MAR", f"{hud['mar']:.2f}"),
            ("Pitch", f"{hud['pd']:+.0f}", "Yaw", f"{hud['yd']:+.0f}"),
            ("Roll", f"{hud['rd']:+.0f}", "Gaze", f"{hud['gz']:+.2f}"),
            ("PERCLOS", f"{self.fatigue.perclos.value() * 100:.0f}%",
             "Blinks/m", "--" if now_blink is None else f"{now_blink:.0f}"),
            ("Blink dur", "--" if avg is None else f"{avg:.2f}s",
             "Yawns 5m", str(self.fatigue.yawns.count(now))),
            ("Nods 2m", str(self.fatigue.nods.count(now)), "Light", f"{hud['brightness']:.0f}"),
        ]
        y = 136
        for l1, v1, l2, v2 in rows:
            put(p, l1, (14, y), (150, 150, 156), 0.42, 1)
            put(p, v1, (88, y), (255, 255, 0), 0.42, 1)
            put(p, l2, (PW // 2 + 6, y), (150, 150, 156), 0.42, 1)
            put(p, v2, (PW // 2 + 82, y), (255, 255, 0), 0.42, 1)
            y += 17

        y += 12
        put(p, "Fatigue history (3 min)", (14, y), (150, 150, 156), 0.42, 1)
        x0, y0, w, h = 14, y + 6, PW - 28, 48
        cv2.rectangle(p, (x0, y0), (x0 + w, y0 + h), sep, 1)
        for thr, col in ((self.cfg.fatigue_caution, (0, 200, 255)), (self.cfg.fatigue_critical, (0, 0, 255))):
            ty = y0 + h - int(thr / 100 * h)
            cv2.line(p, (x0, ty), (x0 + w, ty), col, 1)
        if len(self.hist) > 1:
            xs = np.linspace(x0, x0 + w, len(self.hist)).astype(np.int32)
            ys = (y0 + h - np.clip(np.array(self.hist), 0, 100) / 100 * h).astype(np.int32)
            cv2.polylines(p, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (0, 255, 0), 1)

        y = y0 + h + 22
        put(p, "Events", (14, y), (150, 150, 156), 0.42, 1)
        y += 16
        for ts, text, col in list(self.log.feed)[-5:]:
            put(p, f"{ts} {text}"[:44], (14, y), col, 0.38, 1)
            y += 14

        put(p, "LOC " + self.locator.summary()[:44], (14, H - 44), (150, 200, 150), 0.38, 1)
        put(p, "Q quit  R reset  K recal  M mute", (14, H - 26), (130, 130, 136), 0.4, 1)
        put(p, "E test  C cancel / I'm awake", (14, H - 10), (130, 130, 136), 0.4, 1)
        return p

    def draw_banners(self, frame, now):
        H, W = frame.shape[:2]
        flags = self.hud["flags"]
        if flags:
            put(frame, " | ".join(flags), (10, 24), (0, 0, 255), 0.55, 2)

        st = self.state
        if st == State.CALIBRATING:
            frac = clamp((now - self.cal_start) / self.cfg.calibration_seconds, 0, 1)
            put(frame, "Calibrating: look straight at the camera, eyes open", (12, H - 50), (255, 255, 255), 0.6)
            cv2.rectangle(frame, (12, H - 40), (W - 12, H - 28), (60, 60, 60), -1)
            cv2.rectangle(frame, (12, H - 40), (12 + int((W - 24) * frac), H - 28), (255, 200, 0), -1)
        elif st == State.MONITORING:
            put(frame, "Monitoring driver...", (12, H - 14), (0, 255, 0), 0.55)
            if self.fatigue.score >= self.cfg.fatigue_caution:
                put(frame, "FATIGUE WARNING - take a break", (12, H - 44), (0, 165, 255), 0.75, 2)
        elif st == State.ALERT:
            left = max(0.0, self.cfg.response_timeout - (now - self.alarm_since))
            put(frame, f"WAKE UP!  {left:.0f}s", (W // 2 - 110, 60), (0, 0, 255), 1.0, 3)
            put(frame, f"Reason: {self.trigger_reason}", (W // 2 - 150, 92), (255, 255, 255), 0.6)
            frac = left / self.cfg.response_timeout
            cv2.rectangle(frame, (20, H - 45), (W - 20, H - 30), (60, 60, 60), -1)
            cv2.rectangle(frame, (20, H - 45), (20 + int((W - 40) * frac), H - 30), (0, 0, 255), -1)
            put(frame, "Press C if you are awake", (20, H - 55), (255, 255, 255), 0.5, 1)
        else:
            put(frame, "EMERGENCY SERVICES SOS", (W // 2 - 190, 60), (0, 0, 255), 1.0, 3)
            put(frame, f"Reason: {self.trigger_reason}", (W // 2 - 190, 95), (255, 255, 255), 0.6)
            if not self.dispatched:
                left = max(0.0, self.cfg.alert_delay - (now - self.emergency_since))
                put(frame, f"Sending alerts in {left:.0f}s - press C to cancel", (20, H - 20), (0, 200, 255), 0.6)
            else:
                put(frame, f"Alerts: {self.alerts.status}  (C = close)", (20, H - 20), (0, 255, 255), 0.6)

    # ---------- telemetry / summary ----------
    def telemetry(self, now, fps, obs):
        if not self.cfg.telemetry:
            return
        if self.tele_writer is None:
            self.tele_file = open(os.path.join(self.cfg.log_dir, "telemetry.csv"), "a", newline="", encoding="utf-8")
            self.tele_writer = csv.writer(self.tele_file)
            if self.tele_file.tell() == 0:
                self.tele_writer.writerow(["time", "state", "fatigue", "ear", "mar", "pitch_d", "yaw_d",
                                           "roll_d", "perclos", "fps"])
        h = self.hud
        self.tele_writer.writerow([datetime.now().isoformat(timespec="seconds"), self.state.name,
                                   f"{self.fatigue.score:.1f}", f"{obs.ear:.3f}", f"{obs.mar:.3f}",
                                   f"{h['pd']:.1f}", f"{h['yd']:.1f}", f"{h['rd']:.1f}",
                                   f"{self.fatigue.perclos.value():.3f}", f"{fps:.0f}"])
        self.tele_file.flush()

    def write_summary(self):
        dur = time.time() - self.session_start
        summary = {
            "started": datetime.fromtimestamp(self.session_start).isoformat(timespec="seconds"),
            "duration_seconds": round(dur, 1),
            "frames": self.frames,
            "avg_fatigue": round(self.fatigue_sum / max(self.frames, 1), 1),
            "blinks": self.fatigue.blinks.total,
            "dry_run": self.cfg.dry_run,
            **self.stats,
        }
        summary["max_fatigue"] = round(summary["max_fatigue"], 1)
        name = f"session_{datetime.fromtimestamp(self.session_start).strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(os.path.join(self.cfg.log_dir, name), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print("[SYSTEM] Session summary:", json.dumps(summary))
        except OSError as e:
            print("[SYSTEM] Could not write summary:", e)

    # ---------- main loop ----------
    def run(self):
        cfg = self.cfg
        cam = Camera(cfg)
        if not cam.opened:
            print("Camera not detected!")
            return
        self.alerts.describe()
        self.voice.start()
        if cfg.voice_prompts:
            self.voice.speak("Driver safety system started.")
        if cfg.dry_run:
            print("[WARNING] DRY RUN is ON: the simulation still shows, but NO call/SMS will be made. "
                  "Start with --live to send real alerts.")
        analyzer = FaceAnalyzer(cfg)
        last_fid, last_new = -1, time.time()
        last_t, fps = time.time(), 0.0
        last_tele = 0.0

        try:
            while True:
                frame, fid = cam.read()
                if frame is None or fid == last_fid:
                    if time.time() - last_new > 5:
                        print("[ERROR] Camera stopped sending frames.")
                        break
                    time.sleep(0.002)
                    continue
                last_fid, last_new = fid, time.time()

                now = time.time()
                dt = clamp(now - last_t, 0.001, 0.5)
                last_t = now
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
                self.frames += 1

                # Voice commands are applied in the main UI thread.
                while not self.voice_commands.empty():
                    cmd = self.voice_commands.get_nowait()
                    if cmd == "start":
                        self.reset("voice start")
                        self.voice.speak("Monitoring is active.")
                    elif cmd == "silence":
                        self.alarm.set_level(0)
                        self.voice.speak("Alarm silenced. Monitoring continues.")
                    elif cmd == "ack":
                        self.acknowledge(now)
                        self.voice.speak("Acknowledged.")
                    elif cmd == "status":
                        self.voice.speak(f"State {self.state.name}. Fatigue score {int(self.fatigue.score)} out of 100.")
                    elif cmd == "repeat":
                        self.voice.speak("Say start monitoring, silence alarm, status, I am awake, or test emergency.")
                    elif cmd == "test":
                        if self.state in (State.MONITORING, State.ALERT):
                            self.enter_emergency(now, "voice test simulation")
                            self.voice.speak("Simulation started. Say I am awake to cancel.")

                # NOTE: analysis runs on the un-mirrored frame (needed for correct left/right
                # landmark geometry); the picture is mirrored only for display.
                obs, small = analyzer.analyze(frame)
                self.recorder.push(small, now)
                face = obs.face
                st = self.state

                # ---------- flags ----------
                eyes_closed = head_down = looking_away = gaze_off = yawning = soft_down = False
                perclos_closed = False
                pd = yd = rd = gz = 0.0
                if face:
                    if st == State.CALIBRATING:
                        self.cal.append((obs.ear, obs.pitch, obs.yaw, obs.roll, obs.gaze_x, obs.mar))
                        if now - self.cal_start >= cfg.calibration_seconds and len(self.cal) >= cfg.cal_min_frames:
                            self.finish_calibration()
                            st = self.state
                    else:
                        b = self.base
                        pd = wrap180(obs.pitch - b.pitch) * cfg.pitch_sign
                        yd = wrap180(obs.yaw - b.yaw)
                        rd = wrap180(obs.roll - b.roll)
                        gz = obs.gaze_x - b.gaze_x if cfg.use_gaze else 0.0
                        thr_eff = self.ear_thr * (1.0 - 0.30 * clamp(pd / 25.0, 0.0, 1.0))  # looking down shrinks EAR
                        looking_away = abs(yd) > cfg.head_turn_deg
                        turned = abs(yd) > cfg.head_turn_deg * 0.6
                        # When the head is turned, eyes look narrower and pitch/roll get distorted,
                        # so don't let a head turn be misread as closed eyes / head down.
                        # Hysteresis + 2-frame confirm stop EAR hovering at the threshold from flickering.
                        closed_raw = self.eye_hyst.update(obs.ear, thr_eff, thr_eff * cfg.ear_reopen_ratio)
                        eyes_closed = closed_raw and not turned
                        # stricter "mostly closed" test for PERCLOS (P80-style)
                        perclos_closed = (obs.ear < b.open_ear * cfg.perclos_ratio
                                          * (1.0 - 0.30 * clamp(pd / 25.0, 0.0, 1.0))) and not turned
                        head_down = (pd > cfg.head_down_deg or abs(rd) > cfg.head_tilt_deg) and not turned
                        soft_down = pd > cfg.nod_deg and not turned
                        gaze_off = (cfg.use_gaze and not eyes_closed and not looking_away
                                    and abs(gz) > cfg.gaze_limit)
                        yawning = obs.mar > b.yawn_thr
                else:
                    self.eye_hyst.reset()

                # ---------- timers ----------
                active = st in (State.MONITORING, State.ALERT)
                tracking = active and face
                T = self.T
                d = {
                    "both": T["both"].update(tracking and eyes_closed and head_down, now),
                    "any": T["any"].update(tracking and (eyes_closed or head_down), now),
                    "closed": T["closed"].update(tracking and eyes_closed, now),
                    "head": T["head"].update(tracking and head_down, now),
                    "lost": T["lost"].update(active and not face, now),
                    "away": T["away"].update(tracking and looking_away, now),
                    "gaze": T["gaze"].update(tracking and gaze_off, now),
                }
                d_yawn = T["yawn"].update(tracking and yawning, now)
                d_nod = T["nod"].update(tracking and soft_down, now)
                if d_yawn >= cfg.yawn_seconds and not self.yawn_active:
                    self.yawn_active = True
                    self.fatigue.yawns.add(now)
                    self.stats["yawns"] += 1
                    self.log.add("YAWN", f"count5m={self.fatigue.yawns.count(now)}", C_INFO)
                if d_yawn == 0:
                    self.yawn_active = False
                if d_nod >= cfg.nod_seconds and not self.nod_active:
                    self.nod_active = True
                    self.fatigue.nods.add(now)
                    self.stats["nods"] += 1
                if d_nod == 0:
                    self.nod_active = False

                # ---------- fatigue score ----------
                if st != State.CALIBRATING:
                    if tracking:
                        self.fatigue.perclos.update(perclos_closed, now)
                        self.fatigue.blinks.update(eyes_closed, now)
                        self.fatigue.distract.update(looking_away or gaze_off, now)
                    elif not face:
                        self.fatigue.face_lost()
                    self.fatigue.update(now, dt)
                    self.stats["max_fatigue"] = max(self.stats["max_fatigue"], self.fatigue.score)
                    self.fatigue_sum += self.fatigue.score
                d["crit"] = T["crit"].update(active and self.fatigue.score >= cfg.fatigue_critical, now)

                # adaptive EAR threshold (only while clearly alert)
                if cfg.adaptive_ear and st == State.MONITORING and face and not eyes_closed \
                        and self.fatigue.score < cfg.fatigue_caution:
                    self.open_buf.append(obs.ear)
                if cfg.adaptive_ear and now - self.last_adapt > 10 and len(self.open_buf) > 150:
                    open_ear = float(np.percentile(self.open_buf, 75))
                    target = clamp(open_ear * cfg.ear_open_ratio, self.base.ear_thr * 0.85, self.base.ear_thr * 1.15)
                    self.ear_thr = 0.8 * self.ear_thr + 0.2 * target
                    self.last_adapt = now

                # ---------- state machine ----------
                sens = self.sensitivity(now)
                if st == State.MONITORING:
                    why = evaluate_trigger(cfg, d, sens)
                    if why:
                        self.enter_alert(why, now, frame)
                    else:
                        if self.fatigue.score >= cfg.fatigue_caution and now - self.last_caution >= cfg.caution_repeat:
                            self.last_caution, self.caution_until = now, now + 4.0
                            self.log.add("FATIGUE_CAUTION", f"score={self.fatigue.score:.0f}", C_WARN)
                        warn = (d["closed"] >= cfg.warn_eyes_closed * sens
                                or d["head"] >= cfg.warn_head_down * sens
                                or d["lost"] >= cfg.warn_face_lost * sens
                                or (cfg.beep_on_looking_away and d["away"] >= cfg.warn_looking_away * sens)
                                or (cfg.beep_on_gaze and d["gaze"] >= cfg.warn_gaze_away * sens))
                        self.alarm.set_level(2 if warn else (1 if now < self.caution_until else 0))

                        if cfg.voice_prompts:
                            if (d["closed"] >= cfg.speak_sleepy_seconds
                                    or (cfg.speak_sleepy_on_fatigue and self.fatigue.score >= cfg.fatigue_caution)):
                                self.voice.say_once("sleepy", "Wake up. Take rest.", cfg.speak_cooldown_sleepy)
                            elif (d["away"] >= cfg.speak_away_seconds or d["gaze"] >= cfg.speak_gaze_seconds
                                  or d["head"] >= cfg.warn_head_down * sens
                                  or d["lost"] >= cfg.warn_face_lost * sens):
                                self.voice.say_once("away", "Please look forward and drive.", cfg.speak_cooldown_away)

                elif st == State.ALERT:
                    remaining = cfg.response_timeout - (now - self.alarm_since)
                    awake = face and not eyes_closed and not head_down and not looking_away and not gaze_off
                    if T["awake"].update(awake, now) >= cfg.recover_seconds:
                        self.alarm.set_level(0)
                        self.state = State.MONITORING
                        self.reset_timers()
                        self.stats["responded"] += 1
                        self.log.add("RESPONDED", f"after {now - self.alarm_since:.1f}s", C_OK)
                    elif remaining <= 0:
                        self.enter_emergency(now, self.trigger_reason or "no response")

                elif st == State.EMERGENCY:
                    elapsed = now - self.emergency_since
                    countdown = None if self.dispatched else max(0.0, cfg.alert_delay - elapsed)
                    cv2.imshow(cfg.car_window, draw_car_sim(elapsed, cfg.pull_over_seconds,
                                                            self.alerts.status, countdown))
                    if cfg.stop_siren_when_car_stops and elapsed >= cfg.pull_over_seconds:
                        self.alarm.set_level(0)
                    if not self.dispatched and elapsed >= cfg.alert_delay:
                        self.dispatched = True
                        snap = save_snapshot(cfg, frame, "emergency")
                        self.log.add("SNAPSHOT", os.path.basename(snap), C_INFO, show=False)
                        self.alerts.dispatch(self.trigger_reason or "no response")

                # ---------- HUD data ----------
                flags = []
                if eyes_closed: flags.append("EYES CLOSED")
                if head_down: flags.append("HEAD DOWN/TILT")
                if yawning: flags.append("YAWN")
                if looking_away: flags.append("LOOKING AWAY")
                if gaze_off: flags.append("EYES OFF ROAD")
                if not face and self.state != State.CALIBRATING: flags.append("NO FACE")
                if obs.brightness < 45: flags.append("LOW LIGHT")
                if face and obs.face_size < 0.10: flags.append("MOVE CLOSER")
                self.hud.update(pd=pd, yd=yd, rd=rd, gz=gz, flags=flags, face=face, ear=obs.ear, mar=obs.mar,
                                brightness=obs.brightness, face_size=obs.face_size)
                if now - self.last_hist >= 1.0:
                    self.hist.append(self.fatigue.score)
                    self.last_hist = now
                if now - last_tele >= 1.0:
                    last_tele = now
                    self.telemetry(now, fps, obs)

                # ---------- render ----------
                self.draw_overlay(frame, obs)
                if self.state == State.ALERT and int(now * 3) % 2 == 0:
                    tint = frame.copy()
                    tint[:] = (0, 0, 255)
                    frame = cv2.addWeighted(frame, 0.75, tint, 0.25, 0)
                view = cv2.flip(frame, 1)
                H = view.shape[0]
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, H - 1), STATE_COLORS[self.state], 4)
                self.draw_banners(view, now)
                put(view, f"FPS {fps:.0f}", (view.shape[1] - 80, 24), (200, 200, 200), 0.5, 1)
                cv2.imshow(cfg.window, np.hstack([view, self.draw_panel(H, now)]))

                # ---------- keys ----------
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("r"), ord("R")) and self.state != State.CALIBRATING:
                    self.reset("manual")
                elif key in (ord("e"), ord("E")) and self.state in (State.MONITORING, State.ALERT):
                    self.enter_emergency(now, "manual test")
                elif key in (ord("c"), ord("C")):
                    self.acknowledge(now)
                elif key in (ord("k"), ord("K")):
                    self.start_calibration(now)
                elif key in (ord("m"), ord("M")):
                    self.alarm.muted = not self.alarm.muted

                try:
                    if cv2.getWindowProperty(cfg.window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        finally:
            self.voice.close()
            self.alarm.close()
            self.locator.close()
            cam.release()
            analyzer.close()
            cv2.destroyAllWindows()
            if self.tele_file:
                self.tele_file.close()
            self.write_summary()
            print("[SYSTEM] Driver Safety System closed.")


# ==================================================
# CLI
# ==================================================
TEST_CALL = False
TEST_VOICE = False


def build_config():
    ap = argparse.ArgumentParser(description="AI Driver Safety System - Advanced")
    ap.add_argument("--camera", type=int, help="camera index (default 0)")
    ap.add_argument("--config", help="JSON file with Config overrides")
    ap.add_argument("--mode", choices=["smart", "abnormal", "both", "either"], help="trigger mode")
    ap.add_argument("--live", action="store_true",
                    help="actually place calls / send messages (default is dry-run)")
    ap.add_argument("--dry-run", action="store_true",
                    help="never place calls or send messages (default; wins if combined with --live)")
    ap.add_argument("--mute", action="store_true", help="start with sound off")
    ap.add_argument("--no-gaze", action="store_true", help="disable iris tracking (faster)")
    ap.add_argument("--reuse-profile", action="store_true", help="skip calibration, load saved profile")
    ap.add_argument("--telemetry", action="store_true", help="write per-second metrics to telemetry.csv")
    ap.add_argument("--test-voice", action="store_true", help="test the spoken prompts and exit")
    ap.add_argument("--test-call", action="store_true", help="send a test call/SMS now (no camera) and exit")
    ap.add_argument("--no-ip-location", action="store_true", help="disable approximate IP geolocation fallback")
    args = ap.parse_args()
    global TEST_CALL, TEST_VOICE
    TEST_CALL = args.test_call
    TEST_VOICE = args.test_voice

    cfg = Config()
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            data = json.load(f)
        valid = {f.name for f in fields(Config)}
        unknown = set(data) - valid
        if unknown:
            print("[CONFIG] Ignoring unknown keys:", ", ".join(sorted(unknown)))
        cfg = replace(cfg, **{k: v for k, v in data.items() if k in valid})
    overrides = {}
    if args.camera is not None: overrides["camera_index"] = args.camera
    if args.mode: overrides["trigger_mode"] = args.mode
    if args.live: overrides["dry_run"] = False
    if args.dry_run: overrides["dry_run"] = True          # --dry-run wins if both are given
    if args.mute: overrides["mute"] = True
    if args.no_gaze: overrides["use_gaze"] = False
    if args.reuse_profile: overrides["reuse_profile"] = True
    if args.telemetry: overrides["telemetry"] = True
    if args.no_ip_location: overrides["use_ip_location"] = False
    return replace(cfg, **overrides)


def run_test_call(cfg):
    log = EventLog(cfg)
    loc = Locator(cfg)
    center = AlertCenter(cfg, log, loc)
    center.describe()
    print("[TEST] Getting location (up to 20 s)...")
    loc.wait(20)
    print("[TEST] Location:", loc.summary())
    center.last = 0.0
    center._run("TEST CALL - ignore")
    print("[TEST] Result:", center.status)
    print("[TEST] Details are in driver_logs/events.csv (look for CALL_FAILED / SMS_FAILED).")
    loc.close()


def run_test_voice():
    v = VoiceAssistant(queue.Queue())
    v.speak("Please look forward and drive.")
    v.speak("Wake up. Take rest.")
    v.wait_done()
    print("[TEST] Done. If you heard nothing, check your speaker volume / output device.")


if __name__ == "__main__":
    _cfg = build_config()
    if TEST_VOICE:
        run_test_voice()
    elif TEST_CALL:
        run_test_call(replace(_cfg, dry_run=False))
    else:
        DriverSafetyApp(_cfg).run()
