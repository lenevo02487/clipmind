"""Project library: every run saved, browsable later.

library/<video-name>-<YYYYMMDD-HHMMSS>/
    clip01-score90.mp4 / .jpg (frame) / .txt (description) ...
    metadata.json  (scores, timestamps, hooks, style, ai mode, source)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime

from .highlights import Clip

LIBRARY_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "library")


def _slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return slug[:40] or "video"


def extract_frame(clip_path: str, frame_path: str) -> bool:
    """Best-effort poster frame at 2s (or start for very short clips)."""
    for ss in ("2", "0.5"):
        proc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", ss, "-i", clip_path,
             "-frames:v", "1", frame_path],
            capture_output=True)
        if proc.returncode == 0 and os.path.exists(frame_path):
            return True
    return False


def save_project(source_video: str, clips: list[Clip],
                 rendered: list[str], descriptions: list[str],
                 caption_style: str = "default", ai_mode: str = "auto",
                 library_dir: str | None = None) -> str:
    """Copy a finished run into the library; returns the project dir."""
    root = library_dir or LIBRARY_DIR
    stem = os.path.splitext(os.path.basename(source_video))[0]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    project = os.path.join(root, f"{_slug(stem)}-{stamp}")
    os.makedirs(project, exist_ok=True)
    meta_clips = []
    for clip, path, desc in zip(clips, rendered, descriptions):
        name = os.path.basename(path)
        dest = os.path.join(project, name)
        if os.path.abspath(path) != os.path.abspath(dest):
            shutil.copy2(path, dest)
        frame = os.path.splitext(dest)[0] + "-frame.jpg"
        extract_frame(dest, frame)
        desc_path = os.path.splitext(dest)[0] + ".txt"
        with open(desc_path, "w") as f:
            f.write(desc)
        meta_clips.append({
            "file": name, "frame": os.path.basename(frame),
            "description_file": os.path.basename(desc_path),
            "score": clip.score, "start": round(clip.start, 2),
            "end": round(clip.end, 2),
            "duration": round(clip.duration, 2),
            "hook": clip.hook, "reasons": clip.reasons,
        })
    metadata = {
        "source": os.path.basename(source_video),
        "created": datetime.now().isoformat(timespec="seconds"),
        "caption_style": caption_style, "ai_mode": ai_mode,
        "clips": meta_clips,
    }
    with open(os.path.join(project, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return project


def list_projects(library_dir: str | None = None) -> list[dict]:
    """Past projects, newest first, from their metadata.json files."""
    root = library_dir or LIBRARY_DIR
    projects = []
    if not os.path.isdir(root):
        return projects
    for name in sorted(os.listdir(root), reverse=True):
        meta_path = os.path.join(root, name, "metadata.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            meta["project"] = name
            meta["path"] = os.path.join(root, name)
            projects.append(meta)
    return projects
