"""Inspect the installed Wavelength controls without rendering or changing a run.

The default command reads the engine manuals and saved plug-in index only.
--plugin may load the indicated trusted plug-in. No rescans, state writes or
calls to the reproduction loop are made.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from common import digest, executable, load, require
from studio_catalog import studio_environment


def _query(wl, *args, text=False):
    with TemporaryDirectory() as temp:
        cmd = [str(Path(wl).resolve()), *args]
        if not text:
            cmd.append('--json')
        proc = subprocess.run(cmd, cwd=temp, env=studio_environment(temp),
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    output = proc.stdout.decode('utf-8-sig', 'replace')
    if proc.returncode:
        raise ValueError((output or proc.stderr.decode('utf8', 'replace'))[:900])
    if text:
        return output
    record = json.loads(output)
    require(isinstance(record, dict) and record.get('ok') is True, 'Invalid Wavelength response')
    return record


def _section(doc, name):
    """Select a heading and all its children. Prefer exact to substring matches."""
    headings = list(re.finditer(r'^(#{1,6}) +(.+?)\s*$', doc, re.M))
    search = name.casefold()
    hits = [h for h in headings if h[2].casefold() == search]
    if not hits:
        hits = [h for h in headings if search in h[2].casefold()]
    require(len(hits) == 1, 'Missing or ambiguous section ' + name)
    start = hits[0]
    end = next((h.start() for h in headings if h.start() > start.start()
                and len(h[1]) <= len(start[1])), len(doc))
    return doc[start.start():end].strip()


def _fields(section, header='Field'):
    """Read only the named table, including grouped keys in the first column."""
    collecting = False
    rows = {}
    for line in section.splitlines():
        if not line.startswith('|'):
            if collecting:
                break
            continue
        key, _, detail = line[1:].partition('|')
        if key.strip() == header:
            collecting = True
        elif collecting:
            for name in re.findall(r'`([\w-]+)`', key):
                rows[name] = detail.strip().removesuffix('|').strip()
    require(rows, 'No ' + header + ' table in ' + section.splitlines()[0])
    return rows


def _parse(job, effects):
    top = _fields(_section(job, 'Top level'))
    top.update(_fields(_section(job, 'Buses, master, markers')))
    top['tracks'] = 'List of track objects'
    tracks = _fields(_section(job, 'Tracks'))
    # These keys appear in prose and instrument examples rather than the track table.
    if 'groove' in top:
        tracks['groove'] = top['groove']
    builtin = {}
    for plugin in re.findall(r'^### (builtin:[\w-]+)', job, re.M):
        section = _section(job, plugin)
        key = 'clips' if plugin == 'builtin:audio' else plugin.split(':')[1]
        tracks[key] = 'See ' + plugin
        builtin[plugin] = _fields(section, 'Setting')
    for plugin, info in re.findall(r'^- `(builtin:[\w-]+)`, (.+)$', effects, re.M):
        builtin.setdefault(plugin, {})['description'] = info
    if 'builtin:drums' in builtin:
        tracks['drum'] = builtin['builtin:drums']['description']
    require({'tempo', 'master'} <= top.keys() and {'plugin', 'notes', 'fx'} <= tracks.keys(),
            'Incomplete Wavelength documentation')
    return dict(job=top, track=tracks, note=_fields(_section(job, 'Notes')),
                effects=_fields(_section(effects, 'Built-in effects'), 'type'), builtin=builtin)


@lru_cache(maxsize=4)
def _manual(wl, modified):
    return _parse(_query(wl, 'docs', 'job-format', text=True),
                  _query(wl, 'docs', 'effects', text=True))


def discover(wl):
    """Installed field descriptions, including defaults and effect settings."""
    path = Path(wl).resolve()
    return dict(version=_query(path, 'version')['version'],
                **deepcopy(_manual(path, path.stat().st_mtime_ns)))


def job_fields(wl):
    """Native field names for rejection of unknown job/track overrides."""
    path = Path(wl).resolve()
    schema = _manual(path, path.stat().st_mtime_ns)
    return set(schema['job']), set(schema['track'])


def _catalog(folder, wl):
    """Trust only an unchanged setup snapshot or run inventory."""
    folder = Path(folder)
    if (folder/'inventory.json').is_file():
        path = folder/'inventory.json'
        expected = load(folder/'inputs.json').get('inventoryHash')
    else:
        path = folder/'catalog.json'
        state = load(folder/'status.json')
        require(state.get('mode') == 'inventory' and state.get('finished'), 'Incomplete inventory')
        expected = state.get('catalogHash')
    require(expected == digest(path), 'Inventory changed')
    catalog = load(path)
    if 'engineHash' in catalog:
        require(catalog['engineHash'] == digest(wl), 'Wavelength binary changed')
    return catalog


def _cached():
    """Read the plug-in cache directly. Running plugins can load unindexed bundles."""
    home = Path.home()
    if os.name == 'nt':
        roots = [Path(os.environ.get('LOCALAPPDATA', home/'AppData/Local')), home/'AppData/Local']
    elif sys.platform == 'darwin':
        roots = [home/'Library/Caches', home/'Library/Application Support']
    else:
        roots = [Path(os.environ.get('XDG_CACHE_HOME', home/'.cache'))]
    for root in roots:
        for relative in ('wavelength/cache/plugins.json', 'wavelength/plugins.json'):
            path = root/relative
            if path.is_file():
                entries = load(path).get('bundles', {})
                return [p for b in entries.values() for p in b.get('plugins', [])]
    return []


def _registry(schema, catalog):
    plugins = list(catalog['plugins'] if catalog is not None else _cached())
    known = {p['id'] for p in plugins}
    plugins.extend(dict(id=k, name=k, format='builtin') for k in schema['builtin'] if k not in known)
    return plugins


def _aliases(row):
    return {str(v).casefold() for v in (row['id'], row['name'], row['format'] + ':' + row['name'])}


def _public(row):
    return {k: row[k] for k in ('name', 'id', 'format', 'version', 'features', 'blocked') if k in row}


def inspect_plugin(wl, plugin, catalog=None, search=None):
    """Inspect one explicit, trusted registry entry. No arbitrary path arguments."""
    schema = discover(wl)
    matches = [p for p in _registry(schema, catalog) if plugin.casefold() in _aliases(p)]
    require(len(matches) == 1, 'Unknown or ambiguous plug-in. Use a listed ID or format:name.')
    row = matches[0]
    require(not row.get('blocked') and row.get('available', True), 'Blocked or unavailable plug-in')
    identifier = row['id']
    builtin = identifier in schema['builtin']
    result = dict(plugin=_public(row), params=[], presets=[], warnings=[],
                  settings=schema['builtin'].get(identifier, {}),
                  states=[r['name'] for r in (catalog or {}).get('states', [])
                          if r['sound']['plugin'].casefold() in _aliases(row)])
    if builtin and identifier != 'builtin:synth':
        # These instruments use job objects and note mappings, not plug-in params.
        return result
    target = identifier
    if not builtin:
        path = Path(row.get('bundle') or '')
        require(path.is_absolute() and not str(path).startswith(('//', '\\\\')) and path.exists(),
                'Missing local plug-in bundle')
        target = str(path)
    for kind in ('params', 'presets'):
        try:
            response = _query(wl, kind, target)
        except ValueError as error:
            if kind != 'presets' or 'no presets' not in str(error).casefold():
                raise
            result['warnings'].append('No discoverable presets. Check registered states.')
            continue
        if not builtin:
            require(str(response.get('plugin', '')).casefold() in _aliases(row),
                    'Plug-in identity mismatch')
        entries = response.get(kind)
        require(isinstance(entries, list) and all(isinstance(r, dict) for r in entries),
                'Invalid ' + kind + ' response')
        result['warnings'].extend(response.get('warnings') or [])
        result[kind] = [r for r in entries if not search or any(
            search.casefold() in str(r.get(k, '')).casefold()
            for k in ('name', 'id', 'description', 'module', 'category'))]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--wavelength', type=Path)
    parser.add_argument('--run', type=Path, help='Use a setup or production inventory instead of the cache')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plugin', help='Load one trusted plug-in by ID, name or format:name')
    mode.add_argument('--docs', choices=('job-format', 'effects'), help='Read the installed manual')
    mode.add_argument('--detail', action='store_true', help='Include the full field tables')
    parser.add_argument('--section', help='Heading within --docs')
    parser.add_argument('--search', help='Filter --plugin parameters and presets')
    args = parser.parse_args(argv)
    if args.search and not args.plugin:
        parser.error('--search requires --plugin')
    if args.section and not args.docs:
        parser.error('--section requires --docs')
    wl = executable('wavelength', args.wavelength)
    if args.docs:
        doc = _query(wl, 'docs', args.docs, text=True)
        return dict(document=args.docs, text=_section(doc, args.section) if args.section else doc)
    catalog = _catalog(args.run, wl) if args.run else None
    if args.plugin:
        return inspect_plugin(wl, args.plugin, catalog, args.search)
    schema = discover(wl)
    plugins = _registry(schema, catalog)
    if not args.detail:
        schema = {k: sorted(v) if isinstance(v, dict) else v for k, v in schema.items()}
    from studio_controls import FIXED_JOB, FIXED_TRACK
    schema['protected'] = dict(job=sorted(FIXED_JOB),track=sorted(FIXED_TRACK))
    return dict(**schema, registry='inventory' if catalog else 'cache',
                plugins=[_public(p) for p in plugins])


if __name__ == '__main__':
    try:
        print(json.dumps(main(), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(error=str(exc))), file=sys.stderr)
        raise SystemExit(1)
