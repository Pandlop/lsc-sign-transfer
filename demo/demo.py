"""
demo.py - Colombian Sign Language (LSC) recogniser: webcam -> MediaPipe -> pose transformer -> phrase -> speech.

Recognises the 54 LSC-54 signs (33 courtesy phrases, 11 colours, numbers 1-10), one sign at a time.
It is a fixed-vocabulary sign recogniser, not sentence translation.

Files it needs (from the training runs; copy them into this demo/ folder, or point to them with the options):
    05_demo_model.pt                 runs/05_demo_model.pt            the fine-tuned recogniser   (--model)
    asl_full.pt                      runs/04_pretrain/asl_full.pt     frozen encoder for teaching (--encoder)
    lsc54.npz / _meta.csv / _labels.csv  data/packed/                 prototypes of the 54 known signs (--packed)
The code it shares with training (point selection, normalisation, handedness fix, features, model) is imported
from ../slr, so the webcam clips are processed exactly like the training clips.

Setup (once), Python 3.11:
    python3.11 -m venv venv            (Windows: py -3.11 -m venv venv)
    source venv/bin/activate           (Windows: venv\\Scripts\\activate)
    pip install -r ../requirements-demo.txt

Run:
    python demo.py                          # webcam, Spanish speech
    python demo.py --lang en                # English speech
    python demo.py --video some_sign.avi    # a video file instead of the webcam (for testing)
    python demo.py --check LSC54_videos/    # run every video in a folder, print predictions vs folder names
                                            # (Windows: add  2>nul  to hide MediaPipe's log lines; Mac: 2>/dev/null)
    python demo.py --record demo.mp4        # also save the annotated video (for the presentation backup)

Keys (window focused): q quit | space start/stop a sign manually | l switch language | s say the last sign again
                       t teach a new sign (type its name in the terminal, then sign it 5 times; t again = finish early)
                       x forget all taught signs

Teach a new sign (few-shot, no training): the frozen pretrained encoder (asl_full.pt) turns each example into an
embedding; their average is the new sign's prototype. The 54 known signs also get prototypes (from LSC-54, computed
once and cached). A clip is given to a taught sign only if its nearest prototype is that taught sign; otherwise the
fine-tuned model's answer is used. Taught signs are saved to taught_signs.npz and reloaded next time.
How it decides a sign started/ended: a sign starts when a hand appears and moves; it ends when the hands
leave the frame or stay still for ~0.6 s. If that misfires in your lighting, use the space bar.
"""
import argparse
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import pandas as pd
import mediapipe as mp
import unicodedata
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import torch
import pyttsx3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from slr.preprocess import process_clip                # noqa: E402  (same point selection / trimming / normalisation)
from slr.features import clip_to_input                 # noqa: E402  (same handedness fix / finger features / resampling)
from slr.models import load_model, load_encoder        # noqa: E402
from slr.keypoints import frame_543, make_holistic     # noqa: E402  (same MediaPipe settings and layout as extraction)

# ---------------------------------------------------------------- what to say for each sign
PHRASES = {  # gloss (as in the dataset folders, normalised) -> (Spanish, English)
    # courtesy
    "apoyar": ("Apoyar", "Support"), "ayudar": ("Ayudar", "Help"), "bano": ("Baño", "Bathroom"),
    "bien": ("Bien", "Good"), "bienvenido": ("Bienvenido", "Welcome"), "buenas noches": ("Buenas noches", "Good night"),
    "buenas tardes": ("Buenas tardes", "Good afternoon"), "buenos dias": ("Buenos días", "Good morning"),
    "chao": ("Chao", "Bye"), "como esta": ("¿Cómo está?", "How are you?"), "con gusto": ("Con gusto", "My pleasure"),
    "denada": ("De nada", "You're welcome"), "esperar": ("Esperar", "Wait"), "excelente": ("Excelente", "Excellent"),
    "gracias": ("Gracias", "Thank you"), "hola": ("Hola", "Hello"), "invitar": ("Invitar", "Invite"),
    "lo siento": ("Lo siento", "I'm sorry"), "mal": ("Mal", "Bad"), "maso menos": ("Más o menos", "So-so"),
    "muchas gracias": ("Muchas gracias", "Thank you very much"), "muy bien": ("Muy bien", "Very good"),
    "muy mal": ("Muy mal", "Very bad"), "necesitar": ("Necesitar", "Need"), "no": ("No", "No"),
    "perdon": ("Perdón", "Sorry"), "perfecto": ("Perfecto", "Perfect"), "permiso": ("Permiso", "Excuse me"),
    "por favor": ("Por favor", "Please"), "presentar": ("Presentar", "Introduce"), "sentarse": ("Sentarse", "Sit down"),
    "si": ("Sí", "Yes"), "tranquilo": ("Tranquilo", "Calm down"),
    # colours
    "amarillo": ("Amarillo", "Yellow"), "azul": ("Azul", "Blue"), "blanco": ("Blanco", "White"),
    "cafe": ("Café", "Brown"), "gris": ("Gris", "Gray"), "morado": ("Morado", "Purple"),
    "naranja": ("Naranja", "Orange"), "negro": ("Negro", "Black"), "rojo": ("Rojo", "Red"),
    "rosado": ("Rosado", "Pink"), "verde": ("Verde", "Green"),
    # numbers
    "uno": ("Uno", "One"), "dos": ("Dos", "Two"), "tres": ("Tres", "Three"), "cuatro": ("Cuatro", "Four"),
    "cinco": ("Cinco", "Five"), "seis": ("Seis", "Six"), "siete": ("Siete", "Seven"), "ocho": ("Ocho", "Eight"),
    "nueve": ("Nueve", "Nine"), "dies": ("Diez", "Ten"),
}


def phrase(gloss, lang):
    if gloss.startswith("*"):                                      # a taught sign: say its name as typed
        return gloss[1:]
    es, en = PHRASES.get(gloss, (gloss, gloss))
    return es if lang == "es" else en


# ---------------------------------------------------------------- speech (never blocks the video)
class Speaker:
    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text, lang):
        self.q.put((text, lang))

    def _run(self):
        engine = None
        while True:
            text, lang = self.q.get()
            try:
                if platform.system() == "Darwin":                 # macOS built-in voices
                    voice = ["-v", "Paulina"] if lang == "es" else []
                    r = subprocess.run(["say", *voice, text], capture_output=True)
                    if r.returncode != 0:
                        subprocess.run(["say", text])
                    continue
                if engine is None:
                    
                    engine = pyttsx3.init()
                    for v in engine.getProperty("voices"):        # prefer a voice in the right language
                        name = (getattr(v, "name", "") + " " + str(getattr(v, "languages", ""))).lower()
                        if (lang == "es" and ("spanish" in name or "es_" in name or "es-" in name)) or \
                           (lang == "en" and ("english" in name or "en_" in name or "en-" in name)):
                            engine.setProperty("voice", v.id)
                            break
                engine.say(text)
                engine.runAndWait()
            except Exception as e:                                  # speech is optional: print instead
                print(f"[speech unavailable: {e}] {text}")


# ---------------------------------------------------------------- hand activity (for segmentation)
def hands_visible(f):
    return bool(np.isfinite(f[468, 0]) or np.isfinite(f[522, 0]))


def hand_speed(prev, cur):
    """Mean movement of the visible wrists between two frames (normalised image units)."""
    d = []
    for w in (468, 522):
        if np.isfinite(prev[w, 0]) and np.isfinite(cur[w, 0]):
            d.append(np.linalg.norm(cur[w, :2] - prev[w, :2]))
    return float(np.mean(d)) if d else 0.0


# ---------------------------------------------------------------- the recogniser
class Recogniser:
    def __init__(self, model_path, threshold, device="cpu"):
        self.model, ck = load_model(model_path, device)
        self.features, self.glosses, self.device = ck["features"], ck["glosses"], device
        self.threshold = threshold
        print(f"model: {Path(model_path).name} | pretrained on {ck.get('source', '?')} | {len(self.glosses)} signs | "
              f"features {self.features} | confidence threshold {threshold:.2f}")

    @torch.no_grad()
    def classify(self, frames543, return_clip=False):
        """List of (543,3) frames -> (top-3 [(gloss, prob)], reason or None[, processed clip])."""
        clip, info = process_clip(np.stack(frames543))          # 81 points, trim, normalise
        if clip is None:
            return ([], info, None) if return_clip else ([], info)
        x = torch.from_numpy(clip_to_input(clip, self.features))[None].to(self.device)
        p = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        top = np.argsort(-p)[:3]
        out = [(self.glosses[i], float(p[i])) for i in top]
        return (out, None, clip) if return_clip else (out, None)


# ---------------------------------------------------------------- few-shot: teach new signs
class Teacher:
    """Prototype classifier on the frozen pretrained encoder (the project's few-shot method)."""

    def __init__(self, encoder_path, packed_dir, store_path, fresh=False, device="cpu"):
        self.enc, ck = load_encoder(encoder_path, n_classes=1, device=device)
        self.enc.eval()
        self.features, self.device, self.store_path = ck["features"], device, Path(store_path)
        self.known_names, self.known = self._known_prototypes(Path(packed_dir), Path(encoder_path))
        self.taught = {}                                           # name -> list of unit embeddings
        if self.store_path.exists() and not fresh:
            d = np.load(self.store_path, allow_pickle=False)
            for name, e in zip(d["names"], d["embs"]):
                self.taught.setdefault(str(name), []).append(e)
            print(f"loaded taught signs: {self.summary()}")

    @torch.no_grad()
    def embed_clips(self, clips):
        X = np.stack([clip_to_input(c, self.features) for c in clips])
        e = self.enc.embed(torch.from_numpy(X).to(self.device)).cpu().numpy()
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)

    def _known_prototypes(self, packed_dir, encoder_path):
        cache = encoder_path.with_name("known_prototypes.npz")
        if cache.exists():
            d = np.load(cache, allow_pickle=False)
            return [str(n) for n in d["names"]], d["protos"]
        if not (packed_dir / "lsc54.npz").exists():
            print("(no lsc54.npz next to demo.py: taught signs are used only when very similar - cosine >= 0.85)")
            return [], np.zeros((0, 1), np.float32)
        
        print("computing prototypes for the 54 known signs (once, ~1 min)...")
        d = np.load(packed_dir / "lsc54.npz")
        X, off = d["X"], d["offsets"]
        meta = pd.read_csv(packed_dir / "lsc54_meta.csv", dtype={"gloss": str})
        embs = []
        for i in range(0, len(meta), 256):
            embs.append(self.embed_clips([X[off[j]:off[j + 1]] for j in range(i, min(i + 256, len(meta)))]))
        embs = np.concatenate(embs)
        names = sorted(meta.gloss.unique())
        protos = np.stack([embs[(meta.gloss == g).to_numpy()].mean(0) for g in names])
        protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8
        np.savez(cache, names=np.array(names), protos=protos.astype(np.float32))
        return names, protos

    def add(self, name, clips):
        self.taught.setdefault(name, []).extend(list(self.embed_clips(clips)))
        self.save()

    def forget(self):
        self.taught = {}
        if self.store_path.exists():
            self.store_path.unlink()

    def save(self):
        names = [n for n, es in self.taught.items() for _ in es]
        embs = np.stack([e for es in self.taught.values() for e in es]) if names else np.zeros((0, 1))
        np.savez(self.store_path, names=np.array(names), embs=embs.astype(np.float32))

    def summary(self):
        return ", ".join(f"{n} ({len(es)})" for n, es in self.taught.items()) or "none"

    def match(self, clip):
        """Returns (taught name, its similarity, best known similarity) if a taught sign is the nearest prototype."""
        if not self.taught:
            return None
        e = self.embed_clips([clip])[0]
        names = list(self.taught)
        P = np.stack([np.mean(self.taught[n], 0) for n in names])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        sims = P @ e
        j = int(np.argmax(sims))
        best_known = float((self.known @ e).max()) if len(self.known) else 0.85
        if sims[j] > best_known:
            return names[j], float(sims[j]), best_known
        return None


class Segmenter:
    """Start a sign when a hand is visible and moving; end it when hands disappear or stay still."""

    def __init__(self, fps=25.0):
        self.fps = fps
        self.reset()

    def reset(self):
        self.active, self.frames, self.absent, self.still, self.moving = False, [], 0, 0, 0
        self.prev = None

    def push(self, f):
        """Returns the finished clip (list of frames) or None."""
        vis = hands_visible(f)
        speed = hand_speed(self.prev, f) if self.prev is not None else 0.0
        self.prev = f
        moving = speed > 0.004
        if not self.active:
            self.moving = self.moving + 1 if (vis and moving) else 0
            self.frames = (self.frames + [f])[-6:]                 # keep a few frames of lead-in
            if self.moving >= 3:
                self.active, self.absent, self.still = True, 0, 0
            return None
        self.frames.append(f)
        self.absent = 0 if vis else self.absent + 1
        self.still = 0 if moving else self.still + 1
        too_long = len(self.frames) > 5 * self.fps
        if self.absent >= int(0.3 * self.fps) or self.still >= int(0.6 * self.fps) or too_long:
            clip = self.frames
            self.reset()
            return clip if len(clip) >= 8 else None
        return None


# ---------------------------------------------------------------- drawing
def draw(frame_bgr, res, status, result, lang, threshold):
    du, H = mp.solutions.drawing_utils, mp.solutions.holistic
    du.draw_landmarks(frame_bgr, res.pose_landmarks, H.POSE_CONNECTIONS)
    du.draw_landmarks(frame_bgr, res.left_hand_landmarks, H.HAND_CONNECTIONS)
    du.draw_landmarks(frame_bgr, res.right_hand_landmarks, H.HAND_CONNECTIONS)
    out = cv2.flip(frame_bgr, 1)                                   # mirror only for display (feels natural)
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(out, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if result:
        top, ok = result
        cv2.rectangle(out, (0, h - 110), (w, h), (0, 0, 0), -1)
        main = phrase(top[0][0], lang) if ok else "?  (not sure)"
        cv2.putText(out, main, (10, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0) if ok else (0, 200, 255), 3)
        alts = "   ".join(f"{phrase(g, lang)} {p:.0%}" for g, p in top)
        cv2.putText(out, alts + f"   (threshold {threshold:.0%})", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    return out


# ---------------------------------------------------------------- main loops
def run_stream(args, rec, speaker, teacher=None):
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open {'video ' + args.video if args.video else 'camera ' + str(args.camera)}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    seg = Segmenter(fps if 5 < fps < 120 else 25.0)
    writer, lang, result, manual = None, args.lang, None, None
    teach_name, teach_clips = None, []
    holistic = make_holistic()
    print("running - q quit | space start/stop a sign | t teach a new sign | x forget taught signs")

    def handle(clip_frames):
        nonlocal result, teach_name, teach_clips
        top, why, clip = rec.classify(clip_frames, return_clip=True)
        if not top:
            print(f"(ignored clip: {why})")
            return
        if teach_name is not None:                                 # collecting examples of a new sign
            teach_clips.append(clip)
            print(f"  example {len(teach_clips)}/{args.teach_k} of '{teach_name}'")
            if len(teach_clips) >= args.teach_k:
                finish_teaching()
            return
        hit = teacher.match(clip) if teacher else None
        if hit:
            name, sim, known = hit
            result = ([("*" + name, sim)] + top[:2], True)
            print(f"TAUGHT SIGN: {name} (similarity {sim:.2f} vs best known sign {known:.2f})")
            speaker.say(name, lang)
            return
        confident = top[0][1] >= rec.threshold
        result = (top, confident)
        print(f"{'SIGN' if confident else 'unsure'}: " + ", ".join(f"{g} {p:.2f}" for g, p in top))
        if confident:
            speaker.say(phrase(top[0][0], lang), lang)

    def finish_teaching():
        nonlocal teach_name, teach_clips
        if teach_clips:
            teacher.add(teach_name, teach_clips)
            print(f"learned '{teach_name}' from {len(teach_clips)} examples | taught signs: {teacher.summary()}")
            speaker.say(teach_name, lang)
        teach_name, teach_clips = None, []

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        res = holistic.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))   # NOT mirrored: same as the training videos
        f = frame_543(res)
        if manual is not None:                                     # space bar mode
            manual.append(f)
        else:
            clip = seg.push(f)
            if clip:
                handle(clip)
        if teach_name is not None:
            status = f"TEACHING '{teach_name}': sign it ({len(teach_clips)}/{args.teach_k})  t = finish"
        else:
            status = ("RECORDING (space to stop)" if manual is not None else
                      "signing..." if seg.active else "ready - sign when you want") + f"   [{lang}]"
            if teacher and teacher.taught:
                status += f"   taught: {', '.join(teacher.taught)}"
        out = draw(bgr, res, status, result, lang, rec.threshold)
        if args.record:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(out)
        if not args.no_window:
            cv2.imshow("LSC sign recogniser", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("l"):
                lang = "en" if lang == "es" else "es"
            if key == ord("s") and result and result[1]:
                speaker.say(phrase(result[0][0][0], lang), lang)
            if key == ord("t"):
                if teacher is None:
                    print("teaching needs asl_full.pt next to demo.py (see the top of this file)")
                elif teach_name is None:
                    name = input("\nName of the new sign (then sign it in the window): ").strip()
                    if name:
                        teach_name, teach_clips, result = name, [], None
                        seg.reset()
                else:
                    finish_teaching()
            if key == ord("x") and teacher:
                teacher.forget()
                print("forgot all taught signs")
            if key == ord(" "):
                if manual is None:
                    manual = []
                    seg.reset()
                else:
                    frames, manual = manual, None
                    if len(frames) >= 8:
                        handle(frames)
    if args.video and seg.active and len(seg.frames) >= 8:
        handle(seg.frames)
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def run_check(args, rec):
    """Every video in a folder as ONE sign (no segmentation): prediction vs the sign named in its path.
    One MediaPipe tracker for all videos, in folder order - like the training extraction and like the live webcam
    (a fresh tracker per short clip misses hands that start raised next to the face)."""
    

    def norm(s):
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().strip().lower()

    vids = sorted(p for p in Path(args.check).rglob("*") if p.suffix.lower() in (".avi", ".mp4", ".mov", ".mkv"))[: args.limit]
    known = set(rec.glosses)
    holistic = make_holistic()
    n = correct = confident = confident_ok = no_hands = 0
    for p in vids:
        truth = next((norm(part) for part in reversed(p.parts) if norm(part) in known), None)
        cap, frames = cv2.VideoCapture(str(p)), []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(frame_543(holistic.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        cap.release()
        top, why = rec.classify(frames) if frames else ([], "no frames")
        rel = str(p.relative_to(args.check))
        if not top:
            no_hands += truth is not None
            print(f"  -  {rel:55s} -> ({why})", flush=True)
            continue
        pred, prob = top[0]
        if truth is not None:
            n += 1
            correct += pred == truth
            if prob >= rec.threshold:
                confident += 1
                confident_ok += pred == truth
        mark = "OK " if pred == truth else "XX "
        print(f"{mark} {rel:55s} -> {pred:15s} {prob:.2f}" + ("" if prob >= rec.threshold else "  (below threshold)"), flush=True)
    print(f"\nvideos: {n + no_hands} | no usable hands: {no_hands}")
    if n:
        print(f"classified: {correct}/{n} = {correct / n:.1%} correct")
        if confident:
            print(f"above the {rec.threshold:.0%} threshold (what the demo would speak): {confident_ok}/{confident} = "
                  f"{confident_ok / confident:.1%} correct, {confident / n:.0%} of clips")


def first(*paths):
    """The first of these files that exists (else the first one, so the error message names it)."""
    return str(next((p for p in paths if Path(p).exists()), paths[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=first(HERE / "05_demo_model.pt", ROOT / "runs/05_demo_model.pt"))
    ap.add_argument("--lang", choices=["es", "en"], default="es")
    ap.add_argument("--threshold", type=float, default=0.5, help="only speak when the top probability is at least this")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="a video file instead of the webcam")
    ap.add_argument("--check", help="folder of videos: classify each whole video and compare with its folder name")
    ap.add_argument("--limit", type=int, default=None, help="with --check: only the first N videos")
    ap.add_argument("--record", help="save the annotated video to this .mp4")
    ap.add_argument("--no_window", action="store_true", help="don't open a window (e.g. on a server)")
    ap.add_argument("--encoder", default=first(HERE / "asl_full.pt", ROOT / "runs/04_pretrain/asl_full.pt"),
                    help="frozen pretrained encoder for teaching new signs")
    ap.add_argument("--packed", default=first(HERE / "lsc54.npz", ROOT / "data/packed/lsc54.npz"),
                    help="lsc54.npz (with its _meta.csv) for the known signs' prototypes")
    ap.add_argument("--teach_k", type=int, default=5, help="examples to collect when teaching a new sign")
    ap.add_argument("--fresh", action="store_true", help="ignore previously taught signs")
    args = ap.parse_args()

    rec = Recogniser(args.model, args.threshold)
    if args.check:
        run_check(args, rec)
        return
    teacher = None
    if Path(args.encoder).exists():
        teacher = Teacher(args.encoder, Path(args.packed).parent, HERE / "taught_signs.npz", fresh=args.fresh)
    else:
        print(f"(no {Path(args.encoder).name}: teaching new signs is off)")
    run_stream(args, rec, Speaker(), teacher)


if __name__ == "__main__":
    main()
