"""Short, isolated Wavelength auditions for studio setup. No song or pass state."""
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from instruments import SR, _wav
from studio_catalog import studio_environment


MAX_SECONDS = 40


def _environment(profile):
    # Keep explicit instrument search paths, but isolate settings, defaults and caches.
    env = studio_environment(profile)
    for name in ("XDG_DATA_HOME", "TMPDIR", "TMP", "TEMP"):
        env[name] = str(profile)
    return env


def _dependencies(names, candidates):
    """A failed neighbour must not break the trigger of a surviving compressor or duck."""
    selected = set(names)
    pending = list(names)
    while pending:
        fx = candidates[pending.pop()].get("fx", [])
        if not isinstance(fx, list):
            continue
        for effect in fx:
            if not isinstance(effect, dict) or effect.get("bypass"):
                continue
            for field in ("sidechain", "trigger"):
                key = effect.get(field)
                if isinstance(key, str) and key not in selected:
                    if key not in candidates:
                        raise ValueError(f"Missing {field} track {key!r}")
                    selected.add(key)
                    pending.append(key)
    return [track for key, track in candidates.items() if key in selected]


def _run(wl, folder, env, bpm, frames, tracks):
    # Wavelength rounds up to a frame. Avoid adding a frame at a float boundary.
    job = dict(tempo=bpm, sampleRate=SR, blockSize=512, tail=0, retries=0,
               length=(frames-.01)/SR, tracks=tracks)
    (folder/"job.json").write_text(json.dumps(job, allow_nan=False), encoding="utf8")
    cmd = [str(wl), "render", "job.json", "--out", "audio", "--no-png",
           "--stems", "float", "--deliver", "wav:24", "--json", "--jobs", "0"]
    result = subprocess.run(cmd, cwd=folder, env=env, capture_output=True,
                            timeout=90, check=False, stdin=subprocess.DEVNULL)
    if result.returncode:
        detail = (result.stdout or result.stderr).decode("utf8", "replace").strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict):
                detail = str(parsed.get("error") or parsed.get("failedTracks") or detail)
        except ValueError:
            pass
        raise ValueError(f"Wavelength exit {result.returncode}: {detail[:440]}")
    report = json.loads(result.stdout)
    if not isinstance(report, dict) or not report.get("ok") or report.get("failedTracks"):
        raise ValueError("Incomplete Wavelength audition")
    if report.get("defaultsApplied"):
        raise ValueError("Unexpected Wavelength defaults")
    records = report.get("tracks")
    if not isinstance(records, list) or any(not isinstance(x, dict) for x in records):
        raise ValueError("Missing Wavelength stem report")
    if [r.get("name") for r in records] != [t["name"] for t in tracks]:
        raise ValueError("Unexpected Wavelength stem list")
    items = {r["name"]: r for r in records}
    # Some builds report SFZ / plug-in limitations only in the master list.
    for warning in report.get("warnings") or []:
        match = re.match(r"""^track ['"]([^'"]+)['"]: (.*)$""", str(warning), re.I)
        if match and match[1] in items:
            item = items[match[1]]
            existing = item.get("warnings") or []
            if match[2] not in existing:
                item["warnings"] = [*existing, match[2]]
    return items


def audition(wl: Path, scratch: Path, bpm: float, seconds: float, tracks: list[dict]
             ) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, list[str]]]:
    """Return audio, failures and warnings keyed by unique Wavelength track names.

    Audio is pre-fader stereo float64, after track effects, at 48 kHz. Each call
    owns only its temporary subdirectory. Use absolute paths for local assets.
    """
    if not math.isfinite(bpm) or not 30 <= bpm <= 300:
        raise ValueError("Expected 30–300 BPM")
    if not math.isfinite(seconds) or not 1/SR <= seconds <= MAX_SECONDS:
        raise ValueError(f"Probe must be at least one frame and at most {MAX_SECONDS} seconds")
    frames = round(SR * seconds)
    candidates = {}
    for t in tracks:
        name = t.get("name") if isinstance(t, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_ -]*", name):
            raise ValueError("Expected a simple ASCII track name")
        if name in candidates:
            raise ValueError(f"Duplicate track {name}")
        candidates[name] = t
    if not candidates:
        return {}, {}, {}
    wl, scratch = Path(wl).resolve(), Path(scratch).resolve()
    if not wl.is_file():
        raise FileNotFoundError(wl)
    scratch.mkdir(parents=True, exist_ok=True)
    outputs, failures, warnings = {}, {}, {}

    with tempfile.TemporaryDirectory(dir=scratch, prefix="probe-") as tmp:
        base = Path(tmp)
        env = _environment(base)

        def measure(names):
            try:
                batch = _dependencies(names, candidates)
                with tempfile.TemporaryDirectory(dir=base, prefix="batch-") as path:
                    folder = Path(path)
                    reports = _run(wl, folder, env, bpm, frames, batch)
                    for name in names:
                        item = reports[name]
                        warnings[name] = list(map(str, item.get("warnings") or []))
                        try:
                            file = (folder/item.get("file", "")).resolve()
                            if not file.is_relative_to(folder/"audio"/"stems") or not file.is_file():
                                raise ValueError("Missing or invalid stem path")
                            audio = _wav(file, frames)
                            if np.max(np.abs(audio)) <= 1.e-7:
                                raise ValueError("Silent audition")
                            outputs[name] = audio
                        except (OSError, TypeError, ValueError) as exc:
                            failures[name] = str(exc)
            except (ValueError, TypeError, subprocess.TimeoutExpired) as exc:
                if len(names) == 1:
                    failures[names[0]] = str(exc)
                else:
                    cut = len(names)//2
                    measure(names[:cut])
                    measure(names[cut:])

        # Bound the size of the renderer's intermediate files and native allocations.
        keys = list(candidates)
        batch_size = min(16, max(1, 8_000_000//frames))
        for i in range(0, len(keys), batch_size):
            measure(keys[i:i+batch_size])
    return outputs, failures, warnings
