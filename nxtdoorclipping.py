#!/usr/bin/env python
"""
NxtdoorClipping — pipeline automatique de clips verticaux (YouTube/Twitch -> Shorts/TikTok/Reels).

  1. Télécharge la vidéo            (yt-dlp)
  2. Transcrit avec horodatage/mot   (faster-whisper)
  3. Trouve les moments forts        (Claude si ANTHROPIC_API_KEY, sinon heuristique locale)
  4. Découpe + recadre en 9:16       (suivi de visage OpenCV, ou fond flouté)
     + sous-titres animés mot à mot  (ffmpeg / libass)
  5. Publie / programme              (Postiz, optionnel avec --post)

Exemple :
  run.bat "https://www.youtube.com/watch?v=XXXX" --clips 5 --lang fr
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
OUT_W, OUT_H = 1080, 1920


# --------------------------------------------------------------------------- utils
def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def ffmpeg_exe() -> str:
    """ffmpeg embarqué (imageio-ffmpeg), recopié sous le nom ffmpeg.exe pour que yt-dlp le reconnaisse."""
    import shutil
    import imageio_ffmpeg
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    local = ROOT / "bin" / exe
    if not local.exists():
        local.parent.mkdir(exist_ok=True)
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), local)
    os.environ["PATH"] = str(local.parent) + os.pathsep + os.environ.get("PATH", "")
    return str(local)


FFMPEG = ffmpeg_exe()


def log(msg: str) -> None:
    print(f"[NxtdoorClipping] {msg}", flush=True)


def fmt_ts(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^\w\s-]", "", s, flags=re.U).strip().lower()
    return re.sub(r"[\s_-]+", "-", s)[:n] or "clip"


def probe(path: Path) -> tuple[int, int, float, float]:
    """(width, height, fps, duration) via OpenCV."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return w, h, fps, (n / fps if fps else 0.0)


# --------------------------------------------------------------------------- 1. download
def download(src: str, workdir: Path, limit_min: float | None) -> Path:
    if Path(src).exists():
        return Path(src).resolve()
    import yt_dlp
    from yt_dlp.utils import download_range_func

    opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),
        "ffmpeg_location": FFMPEG,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    if limit_min:
        opts["download_ranges"] = download_range_func(None, [(0, limit_min * 60)])
        opts["force_keyframes_at_cuts"] = True
    log(f"Téléchargement : {src}")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(src, download=True)
        path = Path(info["requested_downloads"][0]["filepath"])
    (workdir / "source.json").write_text(
        json.dumps({k: info.get(k) for k in ("id", "title", "uploader", "webpage_url", "duration")},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Vidéo : {path.name}")
    return path


# --------------------------------------------------------------------------- 2. transcribe
def transcribe(video: Path, workdir: Path, model_size: str, lang: str | None) -> dict:
    cache = workdir / "transcript.json"
    if cache.exists():
        log("Transcription déjà en cache")
        return json.loads(cache.read_text(encoding="utf-8"))
    from faster_whisper import WhisperModel

    log(f"Transcription (modèle whisper '{model_size}', CPU) — peut prendre un moment…")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(video), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    segs, info = model.transcribe(audio, language=lang, word_timestamps=True, vad_filter=True)
    out = {"language": info.language, "segments": []}
    for s in segs:
        words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)}
                 for w in (s.words or []) if w.word.strip()]
        out["segments"].append({"s": round(s.start, 3), "e": round(s.end, 3), "text": s.text.strip(), "words": words})
        print(f"  {fmt_ts(s.start)} {s.text.strip()[:90]}", flush=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- 3. find moments
def audio_loudness(video: Path, segments: list[dict]) -> list[float]:
    """RMS moyen (dB) de chaque segment, pour l'heuristique."""
    sr = 8000
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(video), "-ac", "1", "-ar", str(sr),
                          "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    res = []
    for s in segments:
        chunk = a[int(s["s"] * sr):int(s["e"] * sr)]
        res.append(20 * np.log10(np.sqrt(np.mean(chunk ** 2)) + 1e-6) if len(chunk) else -60.0)
    return res


HOOKS = re.compile(r"\b(secret|incroyable|jamais|personne|pourquoi|comment|attention|vrai|truth|never|nobody|"
                   r"why|how|crazy|insane|best|worst|mistake|erreur|meilleur|pire|argent|money|million)\b", re.I)


def find_moments_heuristic(video: Path, segs: list[dict], n: int, mn: float, mx: float) -> list[dict]:
    log("Détection des moments forts (heuristique locale)")
    loud = audio_loudness(video, segs)
    lmean, lstd = float(np.mean(loud)), float(np.std(loud) or 1)
    cands = []
    for i in range(len(segs)):
        for j in range(i, len(segs)):
            dur = segs[j]["e"] - segs[i]["s"]
            if dur > mx:
                break
            if dur < mn:
                continue
            text = " ".join(s["text"] for s in segs[i:j + 1])
            words = len(text.split())
            score = (
                0.8 * (words / dur) / 3.0                                   # débit de parole
                + 0.6 * np.mean([(l - lmean) / lstd for l in loud[i:j + 1]])  # énergie
                + 0.5 * min(text.count("?") + text.count("!"), 4) / 4        # émotion / questions
                + 0.7 * bool(HOOKS.search(segs[i]["text"]))                  # bonne accroche
                + 0.3 * min(len(HOOKS.findall(text)), 5) / 5
                + 0.3 * bool(re.search(r"[.!?]$", segs[j]["text"]))          # finit proprement
            )
            cands.append({"start": segs[i]["s"], "end": segs[j]["e"], "score": float(score), "text": text})
    cands.sort(key=lambda c: -c["score"])
    picked: list[dict] = []
    for c in cands:
        if all(c["end"] <= p["start"] or c["start"] >= p["end"] for p in picked):
            first = re.split(r"(?<=[.!?])\s", c["text"])[0]
            c.update(title=first[:70], description=c["text"][:200], hashtags=["#shorts", "#viral"])
            picked.append(c)
        if len(picked) >= n:
            break
    return picked


def find_moments_claude(segs: list[dict], n: int, mn: float, mx: float, lang: str) -> list[dict]:
    import anthropic

    model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
    log(f"Détection des moments forts avec Claude ({model})")
    listing = "\n".join(f"[{i}] {fmt_ts(s['s'])}-{fmt_ts(s['e'])} {s['text']}" for i, s in enumerate(segs))
    prompt = f"""Tu es un monteur expert en clips viraux (TikTok, YouTube Shorts, Reels).
Voici la transcription d'une vidéo longue, découpée en segments numérotés.

<transcription>
{listing}
</transcription>

Choisis les {n} meilleurs moments à transformer en clips verticaux. Chaque clip doit :
- durer entre {mn:.0f} et {mx:.0f} secondes ;
- commencer sur une accroche forte (pas au milieu d'une phrase) et se terminer sur une chute ou une idée complète ;
- être compréhensible sans le reste de la vidéo ;
- ne pas chevaucher un autre clip.

Réponds UNIQUEMENT avec un tableau JSON, du meilleur au moins bon :
[{{"start_seg": <int>, "end_seg": <int>, "score": <0-100>, "title": "<titre accrocheur, max 60 caractères>",
"description": "<légende pour le post, 1-2 phrases>", "hashtags": ["#..", ...]}}]
Langue des titres et descriptions : {lang}."""
    client = anthropic.Anthropic()
    msg = client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    data = json.loads(re.search(r"\[.*\]", text, re.S).group(0))
    clips = []
    for d in data:
        i, j = max(0, int(d["start_seg"])), min(len(segs) - 1, int(d["end_seg"]))
        if j < i:
            continue
        start, end = segs[i]["s"], segs[j]["e"]
        while end - start > mx and j > i:  # tronque si trop long
            j -= 1
            end = segs[j]["e"]
        if end - start < mn * 0.7:
            continue
        clips.append({"start": start, "end": end, "score": float(d.get("score", 0)),
                      "title": d.get("title", ""), "description": d.get("description", ""),
                      "hashtags": d.get("hashtags", []),
                      "text": " ".join(s["text"] for s in segs[i:j + 1])})
    return clips[:n]


# --------------------------------------------------------------------------- 4a. reframe analysis
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


def face_model() -> Path:
    """Modèle de détection de visages YuNet (OpenCV Zoo), téléchargé une seule fois."""
    p = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    if not p.exists():
        import requests
        log("Téléchargement du modèle de détection de visages (YuNet, ~230 Ko)")
        r = requests.get(YUNET_URL, timeout=60)
        r.raise_for_status()
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(r.content)
    return p


def analyse_faces(video: Path, start: float, dur: float, w: int) -> tuple[np.ndarray | None, float]:
    """Retourne (centres x par tranche de 0.2 s en pixels source, taux de détection)."""
    import cv2
    sw = 640
    _, h, _, _ = probe(video)
    sh = int(round(h * sw / w / 2) * 2)
    det = cv2.FaceDetectorYN.create(str(face_model()), "", (sw, sh), score_threshold=0.7)
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
                             "-vf", f"fps=5,scale={sw}:{sh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE)
    size = sw * sh * 3
    xs: list[float | None] = []
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
        _, faces = det.detect(img)
        faces = [f for f in (faces if faces is not None else []) if f[2] > sw / 25]
        if faces:
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4]
            xs.append((x + fw / 2) * w / sw)
        else:
            xs.append(None)
    proc.wait()
    if not xs:
        return None, 0.0
    rate = sum(x is not None for x in xs) / len(xs)
    if rate < 0.3:
        return None, rate
    arr = np.array([np.nan if x is None else x for x in xs], dtype=float)
    idx = np.arange(len(arr))
    ok = ~np.isnan(arr)
    arr = np.interp(idx, idx[ok], arr[ok])
    # médiane glissante pour retirer les fausses détections
    k = 5
    pad = np.pad(arr, k // 2, mode="edge")
    arr = np.array([np.median(pad[i:i + k]) for i in range(len(arr))])
    return arr, rate


def camera_path(centers: np.ndarray, n_frames: int, fps: float, w: int, cw: int) -> np.ndarray:
    """Trajectoire de caméra lissée (zone morte + amorti) par image."""
    t_samples = np.arange(len(centers)) / 5.0
    t_frames = np.arange(n_frames) / fps
    target = np.interp(t_frames, t_samples, centers)
    cam = np.empty(n_frames)
    c = target[0]
    dead = cw * 0.12
    for i, tx in enumerate(target):
        if abs(tx - c) > dead:
            c += (tx - c) * 0.08
        cam[i] = c
    return np.clip(cam - cw / 2, 0, w - cw).astype(int)


# --------------------------------------------------------------------------- 4b. captions
def ass_time(t: float) -> str:
    t = max(t, 0)
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def build_ass(segs: list[dict], start: float, end: float, title: str, path: Path) -> None:
    words = [w for s in segs for w in s["words"] if w["s"] >= start - 0.05 and w["e"] <= end + 0.05]
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial Black,92,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,3,2,60,60,520,1
Style: Title,Arial Black,64,&H00FFFFFF,&H00FFFFFF,&H00000000,&HC0000000,-1,0,0,0,100,100,0,0,3,18,0,8,80,80,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    if title:
        ev.append(f"Dialogue: 1,{ass_time(0)},{ass_time(3.0)},Title,,0,0,0,,{{\\fad(150,300)}}{title.upper()}")
    # regroupe les mots en blocs de 3 max (coupure sur ponctuation ou pause)
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= 3 or w["s"] - cur[-1]["e"] > 0.6 or re.search(r"[.!?,]$", cur[-1]["w"])):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    for ch in chunks:
        for k, w in enumerate(ch):
            s = w["s"] - start
            e = (ch[k + 1]["s"] if k + 1 < len(ch) else w["e"] + 0.15) - start
            txt = " ".join(
                (f"{{\\c&H00E5FF&\\fscx110\\fscy110}}{x['w'].upper()}{{\\r}}" if x is w else x["w"].upper())
                for x in ch)
            ev.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{txt}")
    path.write_text(head + "\n".join(ev) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- 4c. render
def render_clip(video: Path, clip: dict, segs: list[dict], out: Path, captions: bool) -> str:
    w, h, fps, _ = probe(video)
    start, end = clip["start"], clip["end"]
    dur = end - start
    ass = out.with_suffix(".ass")
    build_ass(segs, start, end, clip.get("title", ""), ass) if captions else None
    sub = f",ass={ass.name}" if captions else ""
    common_out = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                  "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", out.name]

    if w / h <= OUT_W / OUT_H + 0.01:  # déjà vertical
        cmd = [FFMPEG, "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
               "-vf", f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease,"
                      f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2{sub}", *common_out]
        subprocess.run(cmd, check=True, cwd=out.parent)
        return "vertical"

    centers, rate = analyse_faces(video, start, dur, w)
    if centers is None:  # pas de visage stable -> plein cadre sur fond flouté
        fc = (f"[0:v]split[a][b];[a]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
              f"crop={OUT_W}:{OUT_H},gblur=sigma=35,eq=brightness=-0.08[bg];"
              f"[b]scale={OUT_W}:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2{sub}[v]")
        cmd = [FFMPEG, "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
               "-filter_complex", fc, "-map", "[v]", "-map", "0:a?", *common_out]
        subprocess.run(cmd, check=True, cwd=out.parent)
        return f"fond flouté (visages {rate:.0%})"

    # suivi de visage : on lit les images brutes, on recadre en Python, on renvoie à ffmpeg
    cw = int(round(h * OUT_W / OUT_H / 2) * 2)
    n_frames = int(dur * fps) + 2
    xs = camera_path(centers, n_frames, fps, w, cw)
    dec = subprocess.Popen([FFMPEG, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen([FFMPEG, "-y", "-v", "error",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cw}x{h}", "-r", f"{fps:.5f}", "-i", "-",
                            "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
                            "-map", "0:v", "-map", "1:a?", "-vf", f"scale={OUT_W}:{OUT_H}:flags=lanczos{sub}",
                            *common_out], stdin=subprocess.PIPE, cwd=out.parent)
    size = w * h * 3
    i = 0
    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        x = xs[min(i, len(xs) - 1)]
        enc.stdin.write(np.ascontiguousarray(frame[:, x:x + cw]).tobytes())
        i += 1
    enc.stdin.close()
    dec.wait()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg a échoué pendant l'encodage")
    return f"suivi de visage (visages {rate:.0%})"


# --------------------------------------------------------------------------- 5. Postiz
def postiz_request(method: str, path: str, **kw):
    import requests
    base = os.environ.get("POSTIZ_URL", "").rstrip("/")
    key = os.environ.get("POSTIZ_API_KEY", "")
    if not base or not key:
        sys.exit("POSTIZ_URL et POSTIZ_API_KEY doivent être définis dans .env")
    r = requests.request(method, f"{base}/public/v1{path}", headers={"Authorization": key}, timeout=300, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"Postiz {r.status_code}: {r.text[:500]}")
    return r.json()


def postiz_list() -> None:
    for it in postiz_request("GET", "/integrations"):
        print(f"{it.get('id')}  {it.get('identifier') or it.get('providerIdentifier')}  {it.get('name')}")


def postiz_publish(clips: list[dict], start_at: dt.datetime, every_h: float) -> None:
    ids = [i.strip() for i in os.environ.get("POSTIZ_INTEGRATIONS", "").split(",") if i.strip()]
    if not ids:
        sys.exit("Définis POSTIZ_INTEGRATIONS dans .env (lance `run.bat --postiz-list` pour voir les ids)")
    extra = json.loads(os.environ.get("POSTIZ_SETTINGS", "{}") or "{}")
    for k, c in enumerate(clips):
        when = start_at + dt.timedelta(hours=every_h * k)
        with open(c["file"], "rb") as f:
            up = postiz_request("POST", "/upload", files={"file": (Path(c["file"]).name, f, "video/mp4")})
        content = f"{c['title']}\n\n{c['description']}\n\n{' '.join(c.get('hashtags', []))}".strip()
        body = {
            "type": "schedule",
            "date": when.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "shortLink": False,
            "tags": [],
            "posts": [{"integration": {"id": iid},
                       "value": [{"content": content, "image": [{"id": up.get("id"), "path": up.get("path")}]}],
                       "settings": extra.get(iid, {})} for iid in ids],
        }
        postiz_request("POST", "/posts", json=body)
        log(f"Programmé sur Postiz : {Path(c['file']).name} -> {when:%Y-%m-%d %H:%M}")


# --------------------------------------------------------------------------- main
def main() -> None:
    load_env(ROOT / ".env")
    ap = argparse.ArgumentParser(description="NxtdoorClipping — pipeline automatique de clips verticaux")
    ap.add_argument("source", nargs="?", help="URL YouTube/Twitch (ou chemin d'un fichier vidéo)")
    ap.add_argument("--clips", type=int, default=5, help="nombre de clips (défaut 5)")
    ap.add_argument("--min", type=float, default=20, help="durée min d'un clip en s (défaut 20)")
    ap.add_argument("--max", type=float, default=60, help="durée max d'un clip en s (défaut 60)")
    ap.add_argument("--lang", default=None, help="langue de la vidéo (fr, en…) ; auto si absent")
    ap.add_argument("--model", default=os.environ.get("WHISPER_MODEL", "small"),
                    help="modèle whisper : tiny, base, small, medium, large-v3 (défaut small)")
    ap.add_argument("--limit", type=float, default=None, help="ne traiter que les N premières minutes")
    ap.add_argument("--no-captions", action="store_true", help="pas de sous-titres incrustés")
    ap.add_argument("--no-ai", action="store_true", help="forcer l'heuristique locale même avec une clé Claude")
    ap.add_argument("--post", action="store_true", help="programmer les clips sur Postiz")
    ap.add_argument("--post-start", default=None, help="première publication 'AAAA-MM-JJ HH:MM' (défaut : +1 h)")
    ap.add_argument("--post-every", type=float, default=4, help="heures entre deux publications (défaut 4)")
    ap.add_argument("--postiz-list", action="store_true", help="lister les comptes connectés dans Postiz")
    ap.add_argument("--out", default=str(ROOT / "output"), help="dossier de sortie")
    a = ap.parse_args()

    if a.postiz_list:
        return postiz_list()
    if not a.source:
        ap.error("indique une URL ou un fichier vidéo")

    out_root = Path(a.out)
    tmp = out_root / "_work"
    tmp.mkdir(parents=True, exist_ok=True)
    video = download(a.source, tmp, a.limit)
    workdir = out_root / slug(video.stem, 60)
    workdir.mkdir(parents=True, exist_ok=True)

    tr = transcribe(video, workdir, a.model, a.lang)
    segs = tr["segments"]
    if not segs:
        sys.exit("Aucune parole détectée dans la vidéo.")
    lang = a.lang or tr["language"]

    if os.environ.get("ANTHROPIC_API_KEY") and not a.no_ai:
        try:
            clips = find_moments_claude(segs, a.clips, a.min, a.max, lang)
        except Exception as e:  # noqa: BLE001
            log(f"Claude indisponible ({e}) -> heuristique locale")
            clips = find_moments_heuristic(video, segs, a.clips, a.min, a.max)
    else:
        clips = find_moments_heuristic(video, segs, a.clips, a.min, a.max)
    if not clips:
        sys.exit("Aucun moment trouvé : essaie d'élargir --min/--max.")

    for k, c in enumerate(clips, 1):
        out = workdir / f"clip_{k:02d}_{slug(c['title'])}.mp4"
        log(f"Clip {k}/{len(clips)} : {fmt_ts(c['start'])} → {fmt_ts(c['end'])}  « {c['title']} »")
        mode = render_clip(video, c, segs, out, not a.no_captions)
        c["file"], c["mode"] = str(out), mode
        log(f"   ✓ {out.name}  [{mode}]")

    (workdir / "clips.json").write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Terminé : {len(clips)} clips dans {workdir}")

    if a.post:
        start_at = (dt.datetime.strptime(a.post_start, "%Y-%m-%d %H:%M").astimezone() if a.post_start
                    else dt.datetime.now().astimezone() + dt.timedelta(hours=1))
        postiz_publish(clips, start_at, a.post_every)


if __name__ == "__main__":
    main()
