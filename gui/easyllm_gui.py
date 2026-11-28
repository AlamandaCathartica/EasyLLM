"""EasyLLM: a chat GUI for running 4-bit / 8-bit / fp16 Hugging Face models (up to ~32B in 4-bit on a 24 GB+ GPU).

    python gui/easyllm_gui.py                 local, opens http://127.0.0.1:7860
    python gui/easyllm_gui.py --demo          fake model, no GPU needed
    python gui/easyllm_gui.py --tunnel ...    Colab: public Cloudflare quick tunnel protected by a key
"""
import argparse
import base64
import hmac
import io
import json
import os
import platform
import re
import secrets
import shutil
import threading
import time
import warnings
import webbrowser
from importlib import metadata

from flask import Flask, Response, g, jsonify, request, send_file

# Fewer fragmentation OOMs when a 32B model leaves only a few GiB of headroom. Must be set before torch starts CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(HERE, "web")
DEMO = os.environ.get("EASYLLM_DEMO") == "1"
DEMO_SLOW = float(os.environ.get("EASYLLM_DEMO_SLOW", "1"))  # demo only: stretch fake load times
ACCESS_KEY = os.environ.get("EASYLLM_KEY", "")
GIB = 1024 ** 3
BPP = {"fp16": 2.0, "8bit": 1.1, "4bit": 0.62}  # approx. bytes per parameter incl. quant overhead (same as the web page)
KV_RESERVE = 1.5 * GIB  # VRAM kept free for prefill activations on top of the KV cache
# Image input (multimodal models only)
MAX_IMAGES = 4            # per message
MAX_IMAGES_TOTAL = 8      # per request, across the whole conversation (each image costs roughly 1000 tokens)
MAX_IMG_SIDE = 896        # longest side in pixels; larger images are shrunk before they reach the model
MAX_IMG_BYTES = 12 * 1024 * 1024
# bitsandbytes must not quantize the vision encoder / projector / output head: it hurts quality and can break the model.
VISION_SKIP = ["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head"]
# demo mode only: pretend these model names are multimodal
DEMO_THINK = re.compile(r"qwen3", re.I)
DEMO_VISION = re.compile(r"qwen3[._-]?5|[-_]vl\b|vision|llava|gemma[-_]?3|pixtral|llama[-_]?4", re.I)
try:
    VERSION = open(os.path.join(ROOT, "VERSION"), encoding="utf-8").read().strip()
except OSError:
    VERSION = "dev"

# --------------------------------------------------------------------------- log
# One buffer for everything: app events, Python prints/warnings, library output (HF download bars,
# bitsandbytes, CUDA...) and, via ingest(), the cloudflared tunnel.
import codecs
import logging
import sys

_LOG, _LOG_LOCK, _SEQ = [], threading.Lock(), [0]
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _classify(text, default="info"):
    low = text.lower()
    if "traceback" in low or "error" in low or "exception" in low or "failed" in low:
        return "error"
    if "warn" in low:
        return "warn"
    return default


def _upsert(key, text, lvl):
    """Add a log line, or rewrite the one with this key (progress bars redraw the same line)."""
    with _LOG_LOCK:
        _SEQ[0] += 1
        if key is not None:
            for e in reversed(_LOG[-60:]):
                if e["k"] == key:
                    e.update(i=_SEQ[0], m=text, l=lvl)
                    return key
        key = _SEQ[0] if key is None else key
        _LOG.append({"i": _SEQ[0], "k": key, "t": time.strftime("%H:%M:%S"), "l": lvl, "m": text})
        del _LOG[:-1500]
        return key


def log(msg, lvl="info"):
    _upsert(None, str(msg), lvl)


class _LineBuffer:
    """Turns raw text chunks into log lines. \n ends a line, \r redraws the current one (tqdm)."""

    def __init__(self, default="info", prefix=""):
        self.default, self.prefix = default, prefix
        self.cur, self.key, self.lock = "", None, threading.Lock()

    def feed(self, text):
        with self.lock:
            for tok in re.split(r"(\r\n|\n|\r)", text):
                if tok in ("\n", "\r\n"):
                    self.cur, self.key = "", None
                elif tok == "\r":
                    self.cur = ""  # keep self.key: the next text replaces the same line
                elif tok:
                    self.cur += tok
                    clean = _ANSI.sub("", self.cur).rstrip()
                    if clean:
                        lvl = _classify(clean, self.default)
                        redraw = self.key is not None
                        self.key = _upsert(self.key, self.prefix + clean, "prog" if redraw and lvl == self.default else lvl)


class _Tee:
    """Wraps sys.stdout / sys.stderr so Python-level writes are logged and still shown."""

    def __init__(self, orig, lb):
        self._o, self._lb = orig, lb

    def write(self, s):
        try:
            self._lb.feed(s)
        except Exception:  # noqa: BLE001
            pass
        return self._o.write(s)

    def __getattr__(self, name):
        return getattr(self._o, name)


def _capture_fd(fd, lb):
    """Catch C-level output (CUDA, bitsandbytes, subprocesses) written straight to fd 1/2, and pass it on."""
    try:
        saved = os.dup(fd)
        r, w = os.pipe()
        os.dup2(w, fd)
        os.close(w)
    except OSError:
        return

    def pump():
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            try:
                data = os.read(r, 4096)
            except OSError:
                break
            if not data:
                break
            try:
                lb.feed(dec.decode(data))
            except Exception:  # noqa: BLE001
                pass
            try:
                os.write(saved, data)
            except OSError:
                pass

    threading.Thread(target=pump, daemon=True).start()


def capture_output():
    """Send everything this process prints to the log. Safe to call more than once."""
    if getattr(sys, "_easyllm_capture", False):
        return
    sys._easyllm_capture = True
    out, err = _LineBuffer("info"), _LineBuffer("info")
    # In Jupyter/Colab, print() goes to a kernel object, not to fd 1, so wrap it as well.
    # In a plain terminal print() ends up on fd 1/2, which the fd capture below already sees.
    if type(sys.stdout).__module__.startswith("ipykernel") or type(sys.stdout).__module__.startswith("colab"):
        sys.stdout, sys.stderr = _Tee(sys.stdout, out), _Tee(sys.stderr, err)
    else:
        try:
            sys.stdout.reconfigure(line_buffering=True)  # keep prints in order with stderr
        except Exception:  # noqa: BLE001
            pass
    _capture_fd(1, out)
    _capture_fd(2, err)
    # keep the dev server's per-request lines (GET /api/state ...) out of the log
    logging.getLogger("werkzeug").setLevel(logging.ERROR)


def ingest(text, source=""):
    """Add text from another source (e.g. the cloudflared process) to the log."""
    lb = _LineBuffer("info", prefix=f"[{source}] " if source else "")
    lb.feed(text if text.endswith("\n") else text + "\n")


def friendly(e):
    s = str(e)
    n = type(e).__name__
    if "out of memory" in s.lower() or n == "OutOfMemoryError":
        return ("Out of GPU memory. Use 4-bit, pick a smaller model, lower max new tokens, or clear the chat "
                "(a 32B model in 4-bit needs a 24 GB+ GPU such as L4 or A100).")
    if "compressed-tensors" in s and "pip install" in s:
        return (s + " In Colab, run that command in a cell, then Runtime > Restart session and start EasyLLM again "
                "(the notebook installs it automatically on a fresh run).")
    if type(e) is RuntimeError:  # our own messages (preflight, context limit): already readable
        return s
    if "does not recognize this architecture" in s or ("model type" in s and "transformers" in s.lower()):
        return ("This model is newer than the installed transformers. Run pip install -U \"transformers>=5.2\", then restart "
                "the session (in Colab: Runtime > Restart session) and start EasyLLM again. Qwen3.5 needs transformers 5.2 or newer.")
    if "401" in s or "gated" in s.lower() or "GatedRepoError" in n:
        return "This model is gated. Accept its license on Hugging Face and add an HF token (Colab secret HF_TOKEN or the Advanced field)."
    if "404" in s or "RepositoryNotFound" in n:
        return "Model repo not found. Check the repo id."
    return s or n


def _ver(pkg):
    try:
        return metadata.version(pkg)
    except Exception:
        return "-"


# ------------------------------------------------------------------------ engine
def _compute_dtype(torch):
    """bf16 where the GPU has it (L4/A100/H100: safer for Qwen-style 32B models), fp16 on a T4."""
    try:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:  # noqa: BLE001
        pass
    return torch.float16


def _dtype_kw(torch):
    """transformers >= 4.56 renamed torch_dtype to dtype; pass whichever this version understands."""
    try:
        import transformers
        from packaging.version import Version

        key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    except Exception:  # noqa: BLE001
        key = "torch_dtype"
    return {key: _compute_dtype(torch)}


def _guess_params(name):
    m = re.search(r"(?:^|[^a-zA-Z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", name.split("/")[-1])
    return float(m.group(1)) * 1e9 if m else 0.0


def _preflight(model_id, quant, token, gpu_total_gib):
    """Before downloading tens of GB: will the weights fit in VRAM, and is there enough disk? Raises RuntimeError if not.
    Returns (prequant, vision): prequant is True when the repo is already quantized (bitsandbytes 4-bit checkpoint),
    vision is True when the model is multimodal (its config has a vision encoder). Network errors here are not fatal."""
    prequant = vision = False
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id, token=token)
        prequant = getattr(cfg, "quantization_config", None) is not None
        if not prequant and hasattr(cfg, "text_config"):
            prequant = getattr(cfg.text_config, "quantization_config", None) is not None
        vision = getattr(cfg, "vision_config", None) is not None
    except Exception as e:  # noqa: BLE001
        log(f"Preflight: could not read the model config ({type(e).__name__}); continuing", "warn")
    size = n_params = 0
    gguf_only = False
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_id, token=token, files_metadata=True)
        files = [(f.rfilename, f.size or 0) for f in (info.siblings or [])]
        st = [x for x in files if x[0].endswith(".safetensors")]
        gguf_only = not st and not any(x[0].endswith(".bin") for x in files) and any(x[0].endswith(".gguf") for x in files)
        main = [x for x in st if os.path.basename(x[0]).startswith("model")]  # skip e.g. consolidated.safetensors
        pick = main or st or [x for x in files if x[0].endswith(".bin")]
        size = sum(x[1] for x in pick)
        n_params = (getattr(getattr(info, "safetensors", None), "total", 0) or 0)
    except Exception as e:  # noqa: BLE001
        log(f"Preflight: could not read the repo file list ({type(e).__name__}); continuing", "warn")
    if gguf_only:
        base = re.sub(r"[-_.]?(i1[-_.])?GGUF$", "", model_id, flags=re.I)
        raise RuntimeError(
            f"{model_id} is a GGUF repo (llama.cpp format), which this loader can't run. Use a safetensors repo instead: "
            f"the original model (e.g. {base}) with the 4bit setting, or an AWQ/bitsandbytes-4bit upload of it.")
    n_params = n_params or _guess_params(model_id)
    if prequant:
        need = size / GIB * 1.02 if size else (n_params * BPP["4bit"] / GIB)
        how = "pre-quantized checkpoint"
    elif n_params:
        need = n_params * BPP[quant] / GIB
        how = f"{n_params / 1e9:.1f}B params in {quant}"
    else:
        need, how = 0.0, ""
    if need and gpu_total_gib:
        need += 0.8 + (1.0 if vision and not prequant else 0.0)  # the vision encoder stays in 16-bit
        log(f"Preflight: needs about {need:.1f} GiB VRAM ({how}); GPU has {gpu_total_gib:.1f} GiB")
        if need > gpu_total_gib * 0.97:
            raise RuntimeError(
                f"Won't fit: needs about {need:.1f} GiB but the GPU has {gpu_total_gib:.1f} GiB. "
                "A 32B model in 4-bit needs a 24 GB+ GPU (Colab L4 or A100). Pick a smaller model or switch the runtime.")
    if size:
        try:
            from huggingface_hub import constants

            d = constants.HF_HUB_CACHE
            while not os.path.exists(d) and os.path.dirname(d) != d:
                d = os.path.dirname(d)
            free = shutil.disk_usage(d).free
            log(f"Preflight: download {size / GIB:.1f} GiB, free disk {free / GIB:.1f} GiB")
            if size * 1.02 > free:
                raise RuntimeError(
                    f"Not enough disk: the download is {size / GIB:.1f} GiB but only {free / GIB:.1f} GiB is free. "
                    "Prefer a pre-quantized '-bnb-4bit' repo (about a third of the size), or enable Google Drive caching.")
        except RuntimeError:
            raise
        except Exception:  # noqa: BLE001
            pass
    return prequant, vision


# ------------------------------------------------------------------ image input
def decode_image(data_url):
    """data: URL from the browser -> RGB PIL image no larger than MAX_IMG_SIDE. Raises ValueError with a readable message."""
    m = re.match(r"data:image/(png|jpe?g|webp|gif|bmp);base64,(.+)$", data_url or "", re.S | re.I) if isinstance(data_url, str) else None
    if not m:
        raise ValueError("Unsupported image. Use PNG, JPEG, WebP, GIF or BMP.")
    try:
        raw = base64.b64decode(m.group(2), validate=True)
    except Exception:  # noqa: BLE001
        raise ValueError("The image data is corrupted.") from None
    if len(raw) > MAX_IMG_BYTES:
        raise ValueError(f"Image is too large ({len(raw) / 1024 / 1024:.0f} MB). The limit is {MAX_IMG_BYTES // 1024 // 1024} MB.")
    if DEMO:
        return {"bytes": len(raw)}  # demo mode has no model, so skip decoding
    try:
        from PIL import Image, ImageOps

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
        if im.mode in ("RGBA", "LA", "P"):  # flatten transparency onto white instead of black
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.getchannel("A"))
            im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((MAX_IMG_SIDE, MAX_IMG_SIDE), Image.LANCZOS)
        if min(im.size) < 32:  # vision encoders need a few patches to work with
            k = 32 / min(im.size)
            im = im.resize((max(32, round(im.width * k)), max(32, round(im.height * k))), Image.LANCZOS)
        return im
    except Exception:  # noqa: BLE001
        raise ValueError("Could not read the image file.") from None


def prepare_messages(raw, vision):
    """Validate the chat history from the browser. Images are accepted only when the loaded model is multimodal."""
    out, total = [], 0
    for m in raw:
        role, content, imgs = m.get("role"), m.get("content") or "", m.get("images") or []
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or not isinstance(imgs, list):
            raise ValueError("Malformed message.")
        if imgs:
            if not vision:
                raise ValueError("This model can't read images. Load a multimodal model (for example Qwen3.5 9B) to use image input.")
            if role != "user":
                raise ValueError("Only user messages can carry images.")
            if len(imgs) > MAX_IMAGES:
                raise ValueError(f"At most {MAX_IMAGES} images per message.")
            total += len(imgs)
            if total > MAX_IMAGES_TOTAL:
                raise ValueError(f"Too many images in this conversation (limit {MAX_IMAGES_TOTAL}). Clear the chat to start fresh.")
        out.append({"role": role, "content": content, "images": [decode_image(x) for x in imgs]})
    return out


def to_chat_parts(messages):
    """Our {role, content, images} messages -> the content-parts format that multimodal chat templates expect,
    plus the flat list of images in the order their {"type": "image"} placeholders appear."""
    chat_msgs, images = [], []
    for m in messages:
        parts = []
        for im in m.get("images") or []:
            parts.append({"type": "image"})
            images.append(im)
        if m["content"] or not parts:
            parts.append({"type": "text", "text": m["content"]})
        chat_msgs.append({"role": m["role"], "content": parts})
    return chat_msgs, images


class Engine:
    def __init__(self):
        self.status = "idle"  # idle | loading | ready | generating | error
        self.phase = ""
        self.error = ""
        self.model_id = ""
        self.quant = ""
        self.model = None
        self.tok = None
        self.proc = None     # AutoProcessor, only for multimodal models
        self.vision = False  # True only when a multimodal model is loaded AND its processor works: unlocks image input
        self.think_ok = False  # True when the model's chat template has an enable_thinking switch (Qwen3 / Qwen3.5 ...)
        self.last_prompt = ""
        self.load_t0 = 0.0
        self.load_secs = 0.0
        self.stop_flag = threading.Event()
        self.was_stopped = False
        self.lock = threading.Lock()
        self.gen = {"prompt": 0, "tokens": 0, "tps": 0.0, "elapsed": 0.0, "max": 0}
        self.kv_per_tok = 0  # bytes of KV cache per token, set after load
        self._demo_vram = 0.35

    # ---- hardware
    def gpu(self):
        if DEMO:
            return {"name": "Tesla T4 (demo)", "total": 14.6, "used": self._demo_vram}
        try:
            import torch

            if not torch.cuda.is_available():
                return {"name": "No GPU", "total": 0.0, "used": 0.0}
            free = total = 0
            n = torch.cuda.device_count()
            for i in range(n):
                f, t = torch.cuda.mem_get_info(i)
                free, total = free + f, total + t
            name = torch.cuda.get_device_properties(0).name + (f" x{n}" if n > 1 else "")
            return {"name": name, "total": total / GIB, "used": (total - free) / GIB}
        except Exception:
            return {"name": "Unknown", "total": 0.0, "used": 0.0}

    def system(self):
        return {
            "python": platform.python_version(),
            "torch": "demo" if DEMO else _ver("torch"),
            "transformers": "demo" if DEMO else _ver("transformers"),
            "bitsandbytes": "demo" if DEMO else _ver("bitsandbytes"),
        }

    # ---- load / unload
    def load(self, model_id, quant, token):
        with self.lock:
            if self.status in ("loading", "generating"):
                raise RuntimeError("Busy. Wait for the current job to finish.")
            self.status, self.error, self.phase = "loading", "", "Starting"
            self.model_id, self.quant = model_id, quant
            self.load_t0 = time.time()
        threading.Thread(target=self._load, args=(model_id, quant, token), daemon=True).start()

    def _free(self):
        self.model = None
        self.tok = None
        self.proc = None
        self.vision = False
        self.think_ok = False
        if DEMO:
            self._demo_vram = 0.35
            return
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

    def _load(self, model_id, quant, token):
        try:
            log(f"Loading {model_id} ({quant})")
            self.phase = "Freeing memory"
            self._free()
            if DEMO:
                self.phase = "Loading tokenizer"
                time.sleep(0.5 * DEMO_SLOW)
                self.phase = "Downloading weights"
                print("Some weights of the model were not initialized from the checkpoint (demo)")
                for pct in range(0, 101, 20):
                    sys.stderr.write(f"\rDownloading model.safetensors: {pct:3d}%|{'#' * (pct // 10):<10}| {pct * 0.8:.1f}M/80.0M")
                    time.sleep(0.25 * DEMO_SLOW)
                sys.stderr.write("\n")
                warnings.warn("`torch_dtype` is deprecated! Use `dtype` instead! (demo)")
                self.phase = "Moving to GPU"
                os.write(2, b"CUDA: device 0 initialised (demo, written at C level)\n")
                time.sleep(0.6 * DEMO_SLOW)
                self._demo_vram = {"fp16": 6.2, "8bit": 8.1, "4bit": 5.6}.get(quant, 5.6)
                self.model, self.tok = object(), object()
                self.vision = bool(DEMO_VISION.search(model_id))
                self.think_ok = bool(DEMO_THINK.search(model_id))
                if self.vision:
                    log("Multimodal model detected (demo): image input unlocked", "ok")
            else:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

                token = token or os.environ.get("HF_TOKEN") or None
                if not torch.cuda.is_available():
                    raise RuntimeError("No GPU found. In Colab choose Runtime > Change runtime type > a GPU (L4 or A100 for 32B).")
                cdtype = _compute_dtype(torch)
                self.phase = "Checking memory and disk"
                prequant, vision = _preflight(model_id, quant, token, self.gpu()["total"])
                proc = None
                if vision:
                    self.phase = "Loading image processor"
                    try:
                        from transformers import AutoProcessor

                        proc = AutoProcessor.from_pretrained(model_id, token=token)
                        if getattr(proc, "image_processor", None) is None or not hasattr(proc, "tokenizer"):
                            raise ValueError("no image processor in this repo")
                        log(f"Multimodal model: {type(proc).__name__} ready", "ok")
                    except Exception as e:  # noqa: BLE001
                        log(f"Multimodal model, but its image processor failed to load ({type(e).__name__}: {e}). Image input stays locked.", "warn")
                        proc, vision = None, False
                self.phase = "Loading tokenizer"
                tok = proc.tokenizer if proc is not None else AutoTokenizer.from_pretrained(model_id, token=token)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                n_gpu = torch.cuda.device_count()
                kw = dict(token=token, low_cpu_mem_usage=True, **_dtype_kw(torch))
                if n_gpu > 1:  # e.g. 2x T4: spread layers, leave ~1.5 GiB per card for activations
                    kw["device_map"] = "auto"
                    kw["max_memory"] = {i: f"{max(1, int(torch.cuda.mem_get_info(i)[0] / GIB - 1.5))}GiB" for i in range(n_gpu)}
                else:
                    kw["device_map"] = {"": 0}  # everything on the GPU, never silently offloaded to slow CPU RAM
                if prequant:
                    if quant != "4bit":
                        log(f"{model_id} is already 4-bit quantized; ignoring the {quant} setting", "warn")
                    # its saved quantization_config is used as is
                elif quant == "4bit":
                    kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,   # saves ~0.4 bit/param (about 1.6 GiB at 32B)
                        bnb_4bit_compute_dtype=cdtype,
                        **({"llm_int8_skip_modules": VISION_SKIP} if vision else {}),
                    )
                elif quant == "8bit":
                    kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True, **({"llm_int8_skip_modules": VISION_SKIP} if vision else {}))
                self.phase = "Downloading and loading weights"
                log(f"Compute dtype {str(cdtype).replace('torch.', '')}, {n_gpu} GPU(s)")
                model = None
                if vision:
                    try:
                        import transformers

                        vlm = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForMultimodalLM")
                        model = vlm.from_pretrained(model_id, **kw)
                    except (ValueError, KeyError, ImportError, AttributeError) as e:
                        log(f"Could not load as a vision model ({type(e).__name__}: {e}). Loading it as text-only; image input stays locked.", "warn")
                        proc, vision = None, False
                if model is None:
                    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
                model.eval()
                self.tok, self.model, self.proc, self.vision = tok, model, proc, vision
                tmpl = (getattr(proc, "chat_template", None) if proc is not None else None) or getattr(tok, "chat_template", None)
                self.think_ok = "enable_thinking" in str(tmpl or "")
                if self.think_ok:
                    log("This model has a thinking mode: the Thinking switch in Settings is available", "ok")
                self.kv_per_tok = self._kv_bytes_per_token(model, cdtype)
                self._free_cache()
                cap = self._ctx_cap()
                if cap:
                    log(f"KV cache costs {self.kv_per_tok / 1024:.0f} KiB/token; about {cap} tokens of context fit in the free VRAM")
            self.load_secs = time.time() - self.load_t0
            self.phase = ""
            self.status = "ready"
            log(f"Model ready in {self.load_secs:.0f}s, VRAM {self.gpu()['used']:.1f} GiB" + (", image input unlocked" if self.vision else ""), "ok")
        except Exception as e:  # noqa: BLE001
            self._free()
            self.status, self.error, self.phase = "error", friendly(e), ""
            log(f"Load failed: {self.error}", "error")

    @staticmethod
    def _kv_bytes_per_token(model, dtype):
        try:
            c = model.config
            c = getattr(c, "text_config", None) or c
            heads = c.num_attention_heads
            kv_heads = getattr(c, "num_key_value_heads", None) or heads
            hd = getattr(c, "head_dim", None) or c.hidden_size // heads
            return 2 * c.num_hidden_layers * kv_heads * hd * (4 if dtype == "fp32" else 2)
        except Exception:  # noqa: BLE001
            return 0

    @staticmethod
    def _free_cache():
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _ctx_limit(self):
        """Longest context the model supports. Multimodal configs keep max_position_embeddings in text_config."""
        c = self.model.config
        for cand in (c, getattr(c, "text_config", None)):
            v = getattr(cand, "max_position_embeddings", None)
            if v:
                return int(v)
        return 4096

    def _ctx_cap(self):
        """How many tokens (prompt + reply) fit in the VRAM that is free right now. 0 = unknown."""
        if not self.kv_per_tok:
            return 0
        try:
            import torch

            self._free_cache()
            free = sum(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count()))
            free -= KV_RESERVE * torch.cuda.device_count()
            return max(0, int(free / self.kv_per_tok))
        except Exception:  # noqa: BLE001
            return 0

    def unload(self):
        with self.lock:
            if self.status in ("loading", "generating"):
                raise RuntimeError("Busy. Stop generation first.")
            self._free()
            self.kv_per_tok = 0
            self.status, self.error, self.phase, self.model_id = "idle", "", "", ""
        log("Model unloaded")

    # ---- generation
    def stream(self, messages, p):
        with self.lock:
            if self.status != "ready":
                raise RuntimeError("No model loaded.")
            self.status = "generating"
        self.stop_flag.clear()
        self.was_stopped = False
        try:
            yield from (self._demo_stream if DEMO else self._real_stream)(messages, p)
            self.was_stopped = self.stop_flag.is_set()  # user pressed Stop (read before cleanup sets the flag)
        finally:
            self.stop_flag.set()  # also stops the worker if the client disconnected
            if self.status == "generating":
                self.status = "ready"
            if not DEMO:
                self._free_cache()  # hand the KV cache back so the next turn (or a recovery after OOM) starts clean

    def _demo_stream(self, messages, p):
        last = messages[-1]["content"].lower()
        n_img = len(messages[-1].get("images") or [])
        if n_img:
            text = (f"(demo) I received **{n_img} image{'s' if n_img > 1 else ''}** along with your message. "
                    "A real multimodal model such as Qwen3.5 would describe what it sees here.\n")
        elif "thread" in last or "process" in last:
            text = (
                "A **process** is an independent program with its own memory space; a **thread** is a unit of "
                "execution that lives *inside* a process and shares its memory.\n\n"
                "- Processes are isolated, so a crash in one rarely affects others.\n"
                "- Threads are cheaper to create and switch, but need locks to share data safely.\n"
                "- Use processes for CPU-bound parallelism, threads for I/O-bound work.\n\n"
                "```python\nimport threading\n\ndef work(n):\n    print('thread', n)\n\n"
                "for i in range(3):\n    threading.Thread(target=work, args=(i,)).start()\n```\n"
            )
        else:
            text = "This is a **demo** reply. Load a real model in Colab to get real answers.\n"
        if self.think_ok and p.get("thinking", True):
            text = "<think>\nThe user wants an answer. Let me work through it step by step before replying.\n</think>\n\n" + text
        words = text.split(" ")
        self.gen = {"prompt": 48, "tokens": 0, "tps": 0.0, "elapsed": 0.0, "max": int(p.get("max_new_tokens", 512))}
        t0 = time.time()
        for i, w in enumerate(words):
            if self.stop_flag.is_set():
                return
            time.sleep(0.04)
            self.gen["tokens"] += 2
            self.gen["elapsed"] = time.time() - t0
            self.gen["tps"] = self.gen["tokens"] / max(self.gen["elapsed"], 1e-3)
            yield w + ("" if i == len(words) - 1 else " ")

    def _think_kw(self, p):
        """chat-template kwargs: switch thinking off when the user asked for it and the template supports it."""
        return {"enable_thinking": False} if self.think_ok and not (p or {}).get("thinking", True) else {}

    def _vision_inputs(self, messages, p=None):
        """Multimodal prompt: chat template from the processor (with image placeholders), then text + pixels together."""
        import torch

        chat_msgs, images = to_chat_parts(messages)
        proc, tk = self.proc, self._think_kw(p)
        try:
            text = proc.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True, **tk)
        except Exception:  # template rejects the system role: fold it into the first user turn
            if chat_msgs and chat_msgs[0]["role"] == "system":
                sys_parts = chat_msgs.pop(0)["content"]
                if chat_msgs:
                    chat_msgs[0]["content"] = sys_parts + chat_msgs[0]["content"]
            text = proc.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True, **tk)
        self.last_prompt = text
        inputs = proc(text=[text], images=images or None, return_tensors="pt", add_special_tokens=False)
        return inputs.to("cuda", dtype=_compute_dtype(torch))  # only floating tensors (pixel values) are cast

    def _inputs(self, messages, p=None):
        if self.vision:
            return self._vision_inputs(messages, p)
        tok, tk = self.tok, self._think_kw(p)
        try:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **tk)
        except Exception:  # template rejects the system role: fold it into the first user turn
            msgs = [dict(m) for m in messages]
            if msgs and msgs[0]["role"] == "system":
                sys_txt = msgs.pop(0)["content"]
                if msgs:
                    msgs[0]["content"] = sys_txt + "\n\n" + msgs[0]["content"]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tk)
        self.last_prompt = text
        return tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")

    def _real_stream(self, messages, p):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        import torch

        flag = self.stop_flag

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), flag.is_set(), dtype=torch.bool, device=input_ids.device)

        class Counting(TextIteratorStreamer):
            n = 0
            first = True

            def put(self, value):
                if self.first:
                    self.first = False
                else:
                    self.n += int(value.numel())
                super().put(value)

        inputs = self._inputs(messages, p)
        n_prompt = int(inputs["input_ids"].shape[1])
        ctx = self._ctx_limit()
        cap = self._ctx_cap()  # limited by free VRAM, which is what runs out first with a 32B model
        if cap:
            ctx = min(ctx, cap)
        if n_prompt >= ctx - 16:
            raise RuntimeError(
                f"Conversation is too long for the {ctx} tokens this model can hold in the free VRAM "
                f"({n_prompt} tokens used). Clear the chat or start a new one.")
        max_new = max(16, min(int(p.get("max_new_tokens", 512)), ctx - n_prompt))
        streamer = Counting(self.tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new,
            repetition_penalty=float(p.get("repetition_penalty", 1.05)),
            pad_token_id=self.tok.pad_token_id,
            stopping_criteria=StoppingCriteriaList([Stop()]),
        )
        temp = float(p.get("temperature", 0.7))
        if temp > 0:
            kw.update(do_sample=True, temperature=temp, top_p=float(p.get("top_p", 0.9)))
        else:
            kw.update(do_sample=False)

        err = []

        def run():
            try:
                with torch.inference_mode():
                    self.model.generate(**kw)
            except Exception as e:  # noqa: BLE001
                err.append(e)
                streamer.end()

        self.gen = {"prompt": n_prompt, "tokens": 0, "tps": 0.0, "elapsed": 0.0, "max": max_new}
        t0 = time.time()
        th = threading.Thread(target=run, daemon=True)
        th.start()
        if self.think_ok and self.last_prompt.rstrip().endswith("<think>"):
            yield "<think>\n"
        for chunk in streamer:
            self.gen["tokens"] = streamer.n
            self.gen["elapsed"] = time.time() - t0
            self.gen["tps"] = streamer.n / max(self.gen["elapsed"], 1e-3)
            yield chunk
        th.join()
        self.gen["tokens"] = streamer.n
        self.gen["elapsed"] = time.time() - t0
        self.gen["tps"] = streamer.n / max(self.gen["elapsed"], 1e-3)
        if err:
            raise err[0]


eng = Engine()
app = Flask(__name__)


# ----------------------------------------------------------------------- access
@app.before_request
def guard():
    if not ACCESS_KEY:
        return None
    ck = request.cookies.get("easyllm_key", "")
    if hmac.compare_digest(ck, ACCESS_KEY):
        return None
    qk = request.args.get("key", "")
    if qk and hmac.compare_digest(qk, ACCESS_KEY):
        g.set_cookie = True
        return None
    return Response("Forbidden. Open the full link printed by the notebook (it ends with ?key=...).", 403)


@app.after_request
def after(resp):
    if g.get("set_cookie"):
        secure = request.headers.get("X-Forwarded-Proto", "") == "https"
        resp.set_cookie("easyllm_key", ACCESS_KEY, httponly=True, samesite="Lax", secure=secure, max_age=86400)
    resp.headers["Cache-Control"] = "no-store"
    return resp


# -------------------------------------------------------------------------- API
@app.get("/")
def index():
    return send_file(os.path.join(WEB, "index.html"))


@app.get("/api/state")
def state():
    gpu = eng.gpu()
    return jsonify(
        status=eng.status,
        phase=eng.phase,
        error=eng.error,
        model=eng.model_id,
        quant=eng.quant,
        load_secs=(time.time() - eng.load_t0) if eng.status == "loading" else eng.load_secs,
        gpu=gpu,
        gen=eng.gen,
        vision=bool(eng.vision),
        thinking_ctl=bool(eng.think_ok),
        demo=DEMO,
        version=VERSION,
        system=eng.system(),
        log_seq=_SEQ[0],
    )


@app.get("/api/log")
def get_log():
    since = int(request.args.get("since", 0))
    with _LOG_LOCK:
        return jsonify(lines=[x for x in _LOG if x["i"] > since], seq=_SEQ[0])


@app.post("/api/load")
def load():
    d = request.get_json(force=True)
    model = (d.get("model") or "").strip()
    quant = d.get("quant", "4bit")
    if not model or quant not in ("fp16", "8bit", "4bit"):
        return jsonify(error="Pick a model and precision."), 400
    try:
        eng.load(model, quant, (d.get("token") or "").strip())
    except RuntimeError as e:
        return jsonify(error=str(e)), 409
    return jsonify(ok=True)


@app.post("/api/unload")
def unload():
    try:
        eng.unload()
    except RuntimeError as e:
        return jsonify(error=str(e)), 409
    return jsonify(ok=True)


@app.post("/api/stop")
def stop():
    eng.stop_flag.set()
    return jsonify(ok=True)


@app.post("/api/chat")
def chat():
    d = request.get_json(force=True)
    msgs = d.get("messages") or []
    if eng.status != "ready":
        return jsonify(error="No model loaded." if eng.status != "generating" else "Already generating."), 409
    if not msgs or msgs[-1].get("role") != "user":
        return jsonify(error="Last message must be from the user."), 400
    params = d.get("params") or {}
    try:  # images are accepted only if the loaded model is multimodal
        msgs = prepare_messages(msgs, eng.vision)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    def gen():
        try:
            for piece in eng.stream(msgs, params):
                yield json.dumps({"t": piece}) + "\n"
            yield json.dumps({"done": True, "stopped": eng.was_stopped, "stats": eng.gen}) + "\n"
        except Exception as e:  # noqa: BLE001
            log(f"Generation failed: {friendly(e)}", "error")
            yield json.dumps({"error": friendly(e)}) + "\n"

    return Response(gen(), mimetype="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


# --------------------------------------------------------------------------- main
def main():
    global DEMO, DEMO_SLOW, ACCESS_KEY
    ap = argparse.ArgumentParser(description="EasyLLM: chat GUI for LLMs on a small GPU")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--tunnel", action="store_true", help="expose the GUI through a Cloudflare quick tunnel (Colab)")
    ap.add_argument("--url-file", help="write the public link here once the tunnel is up")
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, ".cache"), help="where the cloudflared binary is cached")
    ap.add_argument("--key", default="", help="access key required in the link / cookie (generated when --tunnel is used)")
    ap.add_argument("--demo", action="store_true", help="simulate a model, no GPU needed")
    ap.add_argument("--demo-slow", type=float, default=0.0, help="demo only: stretch the fake load time")
    args = ap.parse_args()

    DEMO = DEMO or args.demo
    if args.demo_slow:
        DEMO_SLOW = args.demo_slow
    if args.tunnel and not args.key:
        args.key = secrets.token_urlsafe(16)
    ACCESS_KEY = args.key or ACCESS_KEY

    capture_output()
    log(f"EasyLLM v{VERSION}" + (" (demo mode)" if DEMO else ""))

    from werkzeug.serving import make_server

    srv = make_server(args.host, args.port, app, threaded=True)
    print(f"EasyLLM is running at http://{args.host}:{args.port}/", flush=True)

    if args.tunnel:
        sys.path.insert(0, HERE)
        import tunnel

        def on_url(url):
            log(f"Public link ready: {url}", "ok")  # the access key is never logged
            if args.url_file:
                with open(args.url_file, "w", encoding="utf-8") as f:
                    f.write(url + "/" + (f"?key={ACCESS_KEY}" if ACCESS_KEY else ""))

        tunnel.start(args.port, args.cache_dir, on_url,
                     on_error=lambda m: log(m, "error"),
                     on_line=lambda ln: ingest(ln, "cloudflared"))
    elif not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{args.host}:{args.port}/")).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
