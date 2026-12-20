"""Fingerprint only the local files used by the selected sounds and alternates."""
import os
from pathlib import Path
import re

from common import digest
from studio_catalog import AUDIO


_PATHS = re.compile(r'\b(sample|default_path)\s*=\s*("[^"]*"|[^<\r\n]*?)(?=\s+\w+\s*=|<|$)', re.I)


def _local(value):
    if not value or str(value).startswith(("//", "\\\\")):
        raise ValueError("Expected a local studio asset")
    path = Path(value).expanduser().resolve()
    if not path.exists() or path == path.parent:
        raise ValueError(f"Missing or invalid studio asset: {path}")
    return path


def _sfz_samples(file):
    """Read local sample assignments, including spaces and Windows separators."""
    base = file.parent
    for line in file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.partition("//")[0].strip()
        for opcode, raw in _PATHS.findall(line):
            name = raw.strip().strip('"').replace("\\", "/")
            if opcode.lower() == "default_path":
                base = file.parent/name
            elif name and not name.startswith("*"):
                if Path(name).suffix.lower() not in AUDIO:
                    raise ValueError(f"Unsupported SFZ sample: {name}")
                yield _local(base/name)


def _members(folder, plugin=False):
    """Visit one declared bank or plug-in bundle, never a whole sample root."""
    if folder.is_file():
        yield folder
        return
    found = False
    for current, dirs, files in os.walk(folder):
        here = Path(current)
        dirs[:] = [d for d in dirs if not (here/d).is_symlink()
                   and not getattr(here/d, "is_junction", lambda: False)()]
        for name in files:
            file = here/name
            if file.is_symlink():
                continue
            if plugin:
                if here.name != "MacOS" and file.suffix.lower() not in (
                        ".vst3", ".clap", ".dll", ".so", ".dylib"):
                    continue
            elif file.suffix.lower() not in AUDIO and name.lower() != "multisample.xml":
                continue
            found = True
            yield file
    if not found:
        raise ValueError(f"No studio assets found in {folder}")


def _sound_files(sound, plugins):
    plugin = sound.get("plugin", "")
    if plugin and not plugin.startswith("builtin:"):
        matches = [p for p in plugins if plugin.casefold() in {
            p.get("id", "").casefold(), p.get("name", "").casefold(),
            (p.get("format", "")+":"+p.get("name", "")).casefold()}]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous plug-in: {plugin}")
        yield from _members(_local(matches[0].get("bundle")), plugin=True)
    if sound.get("state"):
        yield _local(sound["state"])
    sampler = sound.get("sampler", {})
    if sampler.get("sfz"):
        sfz = _local(sampler["sfz"])
        yield sfz
        yield from _sfz_samples(sfz)
    if sampler.get("sample"):
        yield _local(sampler["sample"])
    if sampler.get("multisample"):
        yield from _members(_local(sampler["multisample"]))
    kit = sampler.get("kit", {})
    if isinstance(kit, dict):
        for entry in kit.values():
            yield _local(entry.get("file") if isinstance(entry, dict) else entry)
    else:
        yield from _members(_local(kit))


def pins(picks: dict, catalog: dict) -> dict:
    """Return absolute asset paths and SHA-256 values. Built-in presets need no files."""
    files = set()
    for choice in picks.values():
        for spec in (choice, choice.get("alternate")):
            if spec:
                files.update(_sound_files(spec["sound"], catalog.get("plugins", [])))
    return {str(f): digest(f) for f in sorted(files)}


def verify_pins(manifest: dict):
    """Abort before use if any pinned file is absent, unreadable or different."""
    if not isinstance(manifest, dict):
        raise ValueError("Expected a studio asset manifest")
    for name, expected in manifest.items():
        try:
            if not isinstance(name, str) or not Path(name).is_absolute():
                raise ValueError("Expected an absolute asset path")
            path = _local(name)
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Changed studio asset: {name}")
        except OSError as exc:
            raise ValueError(f"Cannot read studio asset: {name}") from exc
