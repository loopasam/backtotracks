"""Read-only discovery for studio setup. A listing is not a playback test.

The caller owns the scratch directory. Returned paths are local and should
stay with the project that uses them, outside the public repository.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import subprocess


PITCHED = ("lead", "pad", "bass")
KEYS = {"kick": 36, "snare": 38, "hats": 42}
KIT_KEYS = {"kick": (35, 36), "snare": (38, 40), "hats": (42, 44, 46)}
AUDIO = {".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3", ".caf"}
OTHER = {".sfz", ".exs", ".nki", ".fxp", ".multisample", ".sf2", ".sf3", ".dspreset"}
LIMIT = 12

# These are search categories, never the final choice. Interleaving avoids
# spending the audition budget on e.g. twelve similarly named hats in one kit.
FAMILIES = {"lead": ("Pluck", "Lead", "Keys", "Brass"),
            "pad": ("Pad", "Keys", "Brass", "Pluck"),
            "bass": ("Bass",)}
BANKS = {
    "lead": ("lead|arp|synths?", "piano|rhodes|keys", "guitar|harp|pluck", "violin|vl|strings?",
             "bell|mallets?|flute|sax|trumpet|horn"),
    "pad": ("pad|strings?|violin|vl", "synths?|ambient", "rhodes|piano|keys",
            "organ|choir|brass|cello|vc"),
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


def _usable(row):
    return (row.get("available", True) and not row.get("blocked")
            and row.get("playback", {}).get("sounded") is not False)


def _kit(name, folder, source, notes, required=None):
    """Split a kit into role tracks. Only full kits get a shared identity."""
    parts = {}
    keys_by_role=KIT_KEYS if required is None else required
    for role, keys in keys_by_role.items():
        if all(k in notes for k in keys):
            sampler = dict(kit={str(k):str(notes[k]) for k in keys}, oneShot=True, retrigger="cut")
            parts[role] = dict(name=f"{name} / {role}", kind="kit", kitSource=source,
                               sound=dict(plugin="builtin:sampler", sampler=sampler))
    if len(parts) == len(keys_by_role):
        identity = sha256(f"{folder}\n{name}".encode("utf8")).hexdigest()[:16]
        for part in parts.values():
            part["kitId"] = f"{source}:{identity}"
    else:
        for part in parts.values():
            part["name"] += " (partial kit)"
    return parts


def _mapped_kits(rows, files, roots, required=None):
    """Keep exact MIDI assignments. In particular, never manufacture a missing hat."""
    by_key = {key:role for role, keys in KIT_KEYS.items() for key in keys}
    for row in rows:
        folder = Path(row["path"])
        indexed = any(folder.is_relative_to(root) for root in roots)
        notes = {}
        for zone in row.get("keyMap", []):
            key = zone.get("key")
            if (key not in by_key or zone.get("extraTake") or zone.get("recognised") is False
                    or not zone.get("file")):
                continue
            path = folder / zone["file"]
            if ".." in path.parts or not path.is_relative_to(folder) or path.suffix.lower() not in AUDIO:
                continue
            file = files.get(path)
            if file is None and indexed:
                continue
            if file and (not _usable(file) or file.get("role", by_key[key]) != by_key[key]):
                continue
            notes.setdefault(key, path)
        yield _kit(row["name"], folder, "mapped", notes, required)


def _family_kits(hits, kit_folders):
    """Group like-named one-shots in one folder or sibling instrument folders."""
    groups = defaultdict(lambda: defaultdict(list))
    for role, items in hits.items():
        for (family, folder), paths in items.items():
            base = folder.parent if HIT.search(_words(folder.name)) else folder
            # Never rebuild an incomplete mapped kit using its own raw files.
            if base in kit_folders:
                continue
            for path in paths:
                text = _words(path.stem)
                if "combo" in text.split():
                    continue
                label = HIT.sub(" ", text)
                label = " ".join(re.sub(r"\b(closed?|open|foot|pedal)\b", " ", label).split())
                # Keep machine numbers. A take number alone is not a family name.
                label = re.sub(r" [0-9]{1,2}$", "", label)
                if re.fullmatch(r"[0-9]{1,2}", label):
                    continue
                if role == "hats":
                    if re.search(r"\b(foot|pedal)\b", text):
                        family_key = "pedal"
                    elif "open" in _words(folder.name).split():
                        family_key = "open"
                    else:
                        family_key = family
                else:
                    family_key = family
                groups[base, label][family_key].append(path)
    by_folder = defaultdict(list)
    for (folder, label), samples in groups.items():
        if not {"kick", "snare", "closed", "open"} <= samples.keys():
            continue
        for paths in samples.values():
            paths.sort(key=lambda p: (len(p.name), p.name.casefold(), p.name))
        notes = {36:samples["kick"][0], 38:samples["snare"][0],
                 42:samples["closed"][0], 46:samples["open"][0]}
        # These are new performance maps. Label repeated hits, never claim
        # a distinct pedal or alternate take when the library lacks one.
        notes[35] = next(iter(samples["kick"][1:]), notes[36])
        notes[40] = next(iter(samples["snare"][1:]), notes[38])
        notes[44] = next(iter(samples["pedal"]), notes[42])
        kit = _kit(label or folder.name, folder, "family", notes)
        for role, key in (("kick", 35), ("snare", 40), ("hats", 44)):
            if notes[key] == notes[KEYS[role]]:
                kit[role]["aliases"] = {str(key):KEYS[role]}
        by_folder[folder].append(kit)
    yield from _round_robin(by_folder.values())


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


def shortlist(catalog, requirements=None):
    """Build bounded candidate lists from a saved inventory without accessing the machine."""
    disabled = set()
    for p in catalog.get("plugins", []):
        if not _usable(p):
            disabled.add(p.get("id"))
            if p.get("format") and p.get("name"):
                disabled.add(p["format"]+":"+p["name"])
    sampler = "builtin:sampler" not in disabled
    files = {Path(row["path"]):row for row in catalog["files"]}
    hits = {role: defaultdict(list) for role in KEYS}
    for path, row in files.items():
        if sampler and row.get("role") in KEYS and _usable(row):
            hits[row["role"]][row["family"], path.parent].append(path)
    bank_types = defaultdict(list)
    for row in sorted(catalog["samples"], key=lambda x: x["name"].casefold()):
        kind = row["kind"]
        if sampler and kind in ("multisample", "sfz", "kit") and row.get("path") and _usable(row):
            bank_types[kind].append(row)

    presets = [p for p in catalog["presets"] if _usable(p) and "builtin:synth" not in disabled]
    states = [p for p in catalog["states"] if _usable(p) and p["sound"]["plugin"] not in disabled]
    candidates = {}
    for role in PITCHED:
        # Prioritize an explicit patch, then audition at least one sound from
        # each available source before giving more slots to the synthesizer.
        synth = _patches(presets, role)
        streams = [deepcopy(states[:2]), synth, _banks(bank_types["multisample"], role),
                   synth, _banks(bank_types["sfz"], role), synth]
        candidates[role] = _bound(_round_robin(streams))

    complete, partial = [], defaultdict(list)
    # A map may lack alternate articulations which the current score never requests.
    required=KIT_KEYS if requirements is None else {
        k:requirements[k]['requiredKeys'] for k in KIT_KEYS if k in requirements}
    for kit in _mapped_kits(bank_types["kit"], files, catalog.get("roots", []), required):
        if kit and len(kit) == len(required):
            complete.append(kit)
        else:
            for role, part in kit.items():
                partial[role].append(part)
    folders = {Path(r["path"]) for r in catalog["samples"] if r["kind"] == "kit" and r.get("path")}
    kits = list(_round_robin([complete, _family_kits(hits, folders)]))
    for role, key in KEYS.items():
        drum = dict(name="Built-in "+role, kind="drums", kitId="builtin:drums",
                    sound={"plugin":"builtin:drums"})
        builtin = [] if "builtin:drums" in disabled else [drum]
        individual = _round_robin([_percussion(hits[role], key), partial[role]])
        candidates[role] = _bound(_round_robin([builtin, (kit[role] for kit in kits if role in kit), individual]))

    return candidates


def discover(wl: Path, roots: list[Path], states: list[str], scratch: Path):
    """Compatibility wrapper for callers requesting both inventory and candidates."""
    catalog = scan(wl, roots, states, scratch)
    return dict(catalog, candidates=shortlist(catalog))
