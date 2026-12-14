"""Download bundled binary assets (fonts + YuNet model) on first run.

The GitHub repo ships text only; the OFL fonts (~1.5 MB) and the YuNet
face-detection model (228 KB) are fetched from their official free
sources. Everything degrades gracefully offline: missing fonts fall
back to system fonts, missing YuNet falls back to Haar detection.

Run manually:  python -m clipmind.fetch_assets
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request

_ASSETS = os.path.join(os.path.dirname(__file__), "assets")
_FONTS_DIR = os.path.join(_ASSETS, "fonts")
_MODELS_DIR = os.path.join(_ASSETS, "models")

_GF = "https://raw.githubusercontent.com/google/fonts/main"
# local filename -> official source URL (all SIL OFL 1.1)
FONTS: dict[str, str] = {
    "Anton-Regular.ttf": f"{_GF}/ofl/anton/Anton-Regular.ttf",
    "ArchivoBlack-Regular.ttf": f"{_GF}/ofl/archivoblack/ArchivoBlack-Regular.ttf",
    "BebasNeue-Regular.ttf": f"{_GF}/ofl/bebasneue/BebasNeue-Regular.ttf",
    "Inter-ExtraBold.ttf": f"{_GF}/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "LuckiestGuy-Regular.ttf": f"{_GF}/apache/luckiestguy/LuckiestGuy-Regular.ttf",
    "Montserrat-ExtraBold.ttf": f"{_GF}/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
    "Oswald-Bold.ttf": f"{_GF}/ofl/oswald/Oswald%5Bwght%5D.ttf",
    "PlayfairDisplay-Bold.ttf": f"{_GF}/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    "Poppins-Bold.ttf": f"{_GF}/ofl/poppins/Poppins-Bold.ttf",
    "Poppins-ExtraBold.ttf": f"{_GF}/ofl/poppins/Poppins-ExtraBold.ttf",
    "Raleway-ExtraBold.ttf": f"{_GF}/ofl/raleway/Raleway%5Bwght%5D.ttf",
}

YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://raw.githubusercontent.com/opencv/opencv_zoo/main/"
             "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _download(url: str, dest: str) -> bool:
    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        urllib.request.urlretrieve(url, tmp)
        if os.path.getsize(tmp) < 1024:
            os.unlink(tmp)
            return False
        os.replace(tmp, dest)
        return True
    except Exception:
        return False


def ensure_assets(verbose: bool = False) -> dict[str, bool]:
    """Fetch any missing assets. Never raises; returns per-asset status."""
    status: dict[str, bool] = {}
    for name, url in FONTS.items():
        dest = os.path.join(_FONTS_DIR, name)
        ok = os.path.exists(dest) or _download(url, dest)
        status[name] = ok
        if verbose:
            print(f"font {name}: {'ok' if ok else 'FAILED (system font fallback)'}")
    dest = os.path.join(_MODELS_DIR, YUNET_NAME)
    ok = os.path.exists(dest)
    if not ok and _download(YUNET_URL, dest):
        digest = hashlib.sha256(open(dest, "rb").read()).hexdigest()
        ok = digest == YUNET_SHA256
        if not ok:
            os.unlink(dest)
    status[YUNET_NAME] = ok
    if verbose:
        print(f"model {YUNET_NAME}: {'ok' if ok else 'FAILED (Haar fallback)'}")
    return status


if __name__ == "__main__":
    result = ensure_assets(verbose=True)
    sys.exit(0 if all(result.values()) else 1)
