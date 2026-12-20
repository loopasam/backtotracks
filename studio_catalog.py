"""Read-only discovery for studio setup. A listing is not a playback test.

The caller owns the scratch directory. Returned paths are local and should
stay with the project that uses them, outside the public repository.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import json
import os
import re
import subprocess


PITCHED = ("lead", "pad", "bass")
KEYS = {"kick": 36, "snare": 38, "hats": 42}
AUDIO = {".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3", ".caf"}
OTHER = {".sfz", ".exs", ".nki", ".fxp", ".multisample", ".sf2", ".sf3", ".dspreset"}
LIMIT = 12

# These are search categories, never the final choice. Interleaving avoids
# spending the audition budget on e.g. twelve similarly named hats in one kit.
FAMILIES = {"lead": ("Pluck", "Lead", "Keys", "Brass"),
            "pad": ("Pad", "Keys", "Brass", "Pluck"),
            "bass": ("Bass",)}
BANKS = {
    "lead": ("piano|rhodes|keys", "guitar|harp|pluck", "violin|vl|strings?",
             "lead|bell|mallet|flute|sax|trumpet|horn"),
    "pad": ("pad|strings?|violin|vl", "rhodes|piano|keys", "organ|choir|brass|cello|vc"),
    "bass": ("bass", "cello|vc"),
}
HIT = re.compile(r"\b(kicks?|bd|bass drums?|snares?|sd|claps?|cp|(?:hi ?)?hats?|hh|chh|ohh)\b")
EXCLUDE = re.compile(r"\b(?:loops?|demos?|bpm|phrases?|fills?|reverse|reversed|breaks?|stems?)\b")


def _words(text):
    return " ".join(re.findall(r"[a-z]+|[0-9]+", text.casefold()))


def _round_robin(groups):
    groups = [iter(group) for group in groups]
    while groups:
        active = []
        for group in groups:
            item = next(group, None)
            if item is not None:
                yield item
                active.append(group)
        groups = active


def _roots(values, warnings):
    roots = []
    for raw in [*values, *os.environ.get("WAVELENGTH_SAMPLES_PATH", "").split(os.pathsep)]:
        if not raw:
            continue
        p = Path(raw).expanduser().resolve()
        if not p.is_dir():
            warnings.append(f"Sample folder unavailable: {p}")
        elif p not in roots:
            roots.append(p)
    return roots


def _inventory(roots, scratch, warnings):
    """List every recognized file. Optional drum labels only describe filenames."""
    files = []
    seen = set()
    for root in sorted(roots, key=lambda p: (len(p.parts), str(p))):
        if any(root.is_relative_to(p) for p in seen):
            continue
        seen.add(root)
        for current, folders, names in os.walk(root, onerror=lambda e: warnings.append(str(e))):
            base = Path(current)
            folders[:] = sorted(f for f in folders if not f.startswith(".")
                                and not (base/f).is_symlink() and base/f != scratch
                                and not getattr(base/f, "is_junction", lambda: False)())
            for name in sorted(names, key=str.casefold):
                path = base/name
                suffix = path.suffix.casefold()
                if suffix not in AUDIO | OTHER or name.startswith(".") or path.is_symlink():
                    continue
                row = dict(path=str(path))
                files.append(row)
                if suffix not in AUDIO:
                    continue
                text = _words(path.stem)
                parent = _words(base.name)
                if EXCLUDE.search(_words(str(path.relative_to(root)))):
                    continue
                match = HIT.search(text) or HIT.search(parent)
                if not match:
                    continue
                kind = match.group(1)
                role = ("kick" if kind.startswith(("kick", "bass drum", "bd"))
                        else "snare" if kind.startswith(("snare", "clap", "sd", "cp"))
                        else "hats")
                if role == "hats":
                    family = "open" if "open" in text or kind == "ohh" else "closed"
                elif role == "snare":
                    family = "clap" if kind.startswith(("clap", "cp")) else "snare"
                else:
                    family = "kick"
                row.update(role=role, family=family)
    return files


def _percussion(items, key):
    # Spread early picks over different folders AND different hit families.
    groups = defaultdict(list)
    for (family, folder), paths in items.items():
        paths.sort(key=lambda p: (len(p.name), p.name.casefold(), p.name))
        groups[family].append(paths)
    streams = [_round_robin(groups[k]) for k in sorted(groups)]
    for path in _round_robin(streams):
        yield dict(name=path.stem, kind="sample", sound=dict(plugin="builtin:sampler",
                   sampler=dict(sample=str(path), root=key, oneShot=True, attack=0)))


def _banks(rows, role):
    groups = defaultdict(list)
    for row in rows:
        text = _words(row["name"]+" "+row.get("category", ""))
        if re.search(r"\b(kit|dkit|fx|loops?|drums?)\b", text) or (
                role != "bass" and "bass" in text.split()):
            continue
        for priority, pattern in enumerate(BANKS[role]):
            if re.search(r"\b(?:"+pattern+r")\b", text):
                groups[priority].append(row)
                break
    for row in _round_robin(groups[k] for k in sorted(groups)):
        kind = row["kind"]
        yield dict(name=row["name"].strip(), kind=kind, sound=dict(plugin="builtin:sampler",
                   sampler={kind:row["path"]}))


def _patches(presets, role):
    groups = defaultdict(list)
    for p in presets:
        groups[p.get("category")].append(p["name"])
    for name in _round_robin(groups[c] for c in FAMILIES[role]):
        yield dict(name=name, kind="preset", sound=dict(plugin="builtin:synth", preset=name))


def _states(entries, plugins, warnings):
    result = []
    for spec in entries:
        plugin, sep, raw = spec.partition("=")
        if not sep or not plugin.strip() or not raw:
            raise ValueError("Use plugin=path for a saved instrument state")
        plugin = plugin.strip()
        p = Path(raw).expanduser().resolve()
        matches = [x for x in plugins if "instrument" in x.get("features", [])
                   and not x.get("blocked") and x.get("format") != "builtin"
                   and plugin.casefold() in {x["id"].casefold(), x["name"].casefold(),
                                             (x["format"]+":"+x["name"]).casefold()}]
        if len(matches) != 1:
            warnings.append(f"State skipped, instrument missing, blocked or ambiguous: {plugin}")
        elif not p.is_file():
            warnings.append(f"State unavailable: {p}")
        else:
            plug = matches[0]
            result.append(dict(name=f"{plug['name']} / {p.stem}", kind="state",
                               sound=dict(plugin=plug["format"]+":"+plug["name"], state=str(p))))
    return result


def _bound(stream):
    picked, sounds, names = [], set(), Counter()
    for x in stream:
        key = json.dumps(x["sound"], sort_keys=True)
        if key in sounds:
            continue
        sounds.add(key)
        names[x["name"]] += 1
        if names[x["name"]] > 1:
            x = dict(x, name=f"{x['name']} ({names[x['name']]})")
        picked.append(x)
        if len(picked) == LIMIT:
            break
    return picked


def studio_environment(cache: Path):
    """Keep Wavelength's settings isolated while preserving plug-in search paths."""
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if os.name == "nt":
        user = Path.home()/"AppData/Local"
        extra = [str(x) for x in (user/"Programs/Common/VST3", user/"Common/VST3") if x.is_dir()]
        env["WAVELENGTH_VST3_PATH"] = os.pathsep.join(filter(None, [
            env.get("WAVELENGTH_VST3_PATH"), *extra]))
    for key in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        env[key] = str(cache)
    for key in ("WAVELENGTH_DEFAULTS", "WAVELENGTH_SOUNDS"):
        env.pop(key, None)
    return env


def scan(wl: Path, roots: list[Path], states: list[str], scratch: Path):
    """Return the full local inventory without selecting or auditioning sounds."""
    warnings = []
    errors = []
    roots = _roots(roots, warnings)
    scratch = Path(scratch).resolve()
    cache = scratch/"catalog"
    env = studio_environment(cache)
    env["WAVELENGTH_SAMPLES_PATH"] = os.pathsep.join(map(str, roots))

    def query(*args):
        try:
            done = subprocess.run([str(Path(wl).resolve()), *args, "--json"], cwd=cache,
                                  env=env, capture_output=True, timeout=90, check=True)
            data = json.loads(done.stdout)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            if not data.get("ok"):
                raise ValueError(str(data.get("error", "Unsuccessful scan")))
            rows = data[args[0]]
            if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                raise ValueError("Expected a list of records")
            warnings.extend(map(str, data.get("warnings") or []))
            return rows
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            errors.append(f"{args[0]} scan failed: {exc}")
            warnings.append(errors[-1])
            return []

    plugins = query("plugins", "--rescan")
    presets = query("presets", "builtin:synth")
    samples = query("samples")
    for row in samples:
        if row.get("path"):
            path = Path(row["path"]).resolve()
            row.update(path=str(path), available=path.exists() and not path.is_relative_to(scratch))
    files = _inventory(roots, scratch, warnings)
    patches = _states(states, plugins, warnings)
    formats = Counter(Path(row["path"]).suffix.casefold() for row in files)
    percussion = Counter(row["role"] for row in files if "role" in row)
    counts = dict(audio=sum(formats[ext] for ext in AUDIO), filesByExtension=dict(formats),
                  sampleEntries=len(samples), indexedKinds=dict(Counter(x["kind"] for x in samples)),
                  builtinPresets=len(presets), plugins=len(plugins), states=len(patches),
                  percussionFiles={k:percussion[k] for k in KEYS})
    if formats.get(".nki"):
        warnings.append("NKI maps require a compatible player and saved state.")
    return dict(roots=list(map(str, roots)), plugins=plugins, presets=presets, samples=samples,
                states=patches, files=files, counts=counts, warnings=warnings, scanErrors=errors)


def shortlist(catalog):
    """Build bounded candidate lists from a saved inventory without accessing the machine."""
    hits = {role: defaultdict(list) for role in KEYS}
    for row in catalog["files"]:
        if "role" in row:
            path = Path(row["path"])
            hits[row["role"]][row["family"], path.parent].append(path)
    bank_types = defaultdict(list)
    for row in sorted(catalog["samples"], key=lambda x: x["name"].casefold()):
        kind = row["kind"]
        if kind in ("multisample", "sfz") and row.get("available"):
            bank_types[kind].append(row)

    candidates = {}
    for role in PITCHED:
        # Prioritize an explicit patch, then audition at least one sound from
        # each available source before giving more slots to the synthesizer.
        synth = _patches(catalog["presets"], role)
        streams = [deepcopy(catalog["states"][:2]), synth, _banks(bank_types["multisample"], role),
                   synth, _banks(bank_types["sfz"], role), synth]
        candidates[role] = _bound(_round_robin(streams))
    for role, key in KEYS.items():
        drum = dict(name="Built-in "+role, kind="drums", sound={"plugin":"builtin:drums"})
        candidates[role] = _bound(_round_robin([[drum], _percussion(hits[role], key)]))

    return candidates


def discover(wl: Path, roots: list[Path], states: list[str], scratch: Path):
    """Compatibility wrapper for callers requesting both inventory and candidates."""
    catalog = scan(wl, roots, states, scratch)
    return dict(catalog, candidates=shortlist(catalog))
