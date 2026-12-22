#!/usr/bin/env python3
"""Installs a KVX voxel pack (Doom Voxel Project and the like) for DERP.

    py scripts/install-voxels.py [pack.zip|pack.pk3|unpacked-dir] [--dest DIR]

Without a path it takes the newest *.pk3, *.zip or *.7z with "voxel" in its name
from ~/Downloads. Every *.kvx goes to the destination flattened to lower-case
basenames, and every VOXELDEF lump or file is written as VOXELDEF.txt (several
are concatenated). The pack itself is never copied, so nothing is committed.

The default destination on Linux is ~/.local/share/derp/voxels (in XDG_DATA_HOME),
which the game and its Flatpak both read; on Windows and macOS it is the save folder,
Local Games/DOOM/voxels under the platform's pref dir. --dest overrides it.
Archives other than zip and pk3 (7z, rar) are not read here: unpack them first
and pass the folder. The pack is optional; DERP runs without it."""
import argparse
import io
import os
import pathlib
import sys
import zipfile

DOWNLOADS = pathlib.Path.home() / 'Downloads'
ARCHIVES = ('.pk3', '.zip', '.7z', '.rar')


def default_dest():
    """On Linux the shared derp/voxels in the XDG data dir, which the Flatpak can read too; elsewhere the voxels
    folder under the game's save folder (SDL_GetPrefPath("Local Games", "DOOM"))."""
    if sys.platform == 'win32':
        return pathlib.Path(os.environ.get('APPDATA', str(pathlib.Path.home()))) / 'Local Games' / 'DOOM' / 'voxels'
    if sys.platform == 'darwin':
        return pathlib.Path.home() / 'Library' / 'Application Support' / 'Local Games' / 'DOOM' / 'voxels'
    return pathlib.Path(os.environ.get('XDG_DATA_HOME') or pathlib.Path.home() / '.local' / 'share') / 'derp' / 'voxels'


def newest_pack():
    """The newest archive in ~/Downloads with "voxel" in its name, or None."""
    found = [p for p in DOWNLOADS.iterdir() if p.is_file() and 'voxel' in p.name.lower() and p.suffix.lower() in ARCHIVES] if DOWNLOADS.is_dir() else []
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def collect_zip(path):
    """(lower-case kvx name, bytes) pairs and VOXELDEF texts from a zip or pk3, and from the zips and pk3s
    inside it (the Zandronum version of Cheello's pack is a pk3 in a zip)."""
    kvx, defs = [], []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = pathlib.PurePosixPath(info.filename).name
            low = name.lower()
            if low.endswith('.kvx'):
                kvx.append((low, z.read(info)))
            elif low.startswith('voxeldef'):
                defs.append(z.read(info))
            elif low.endswith(('.pk3', '.zip')):
                inner_kvx, inner_defs = collect_zip(io.BytesIO(z.read(info)))
                kvx += inner_kvx
                defs += inner_defs
    return kvx, defs


def collect_dir(path):
    """The same as collect_zip, for an unpacked folder."""
    kvx, defs = [], []
    for p in sorted(path.rglob('*')):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith('.kvx'):
            kvx.append((low, p.read_bytes()))
        elif low.startswith('voxeldef'):
            defs.append(p.read_bytes())
    return kvx, defs


def main():
    ap = argparse.ArgumentParser(description='Install a KVX voxel pack for DERP.')
    ap.add_argument('pack', nargs='?', help='zip, pk3 or unpacked folder (default: newest "voxel" archive in ~/Downloads)')
    ap.add_argument('--dest', help='destination folder (default: the game save folder)')
    args = ap.parse_args()

    if args.pack:
        src = pathlib.Path(args.pack).expanduser()
    else:
        src = newest_pack()
        if src is None:
            sys.exit('No archive with "voxel" in its name in %s. Download the pack there or pass its path.' % DOWNLOADS)
        print('Using %s' % src)

    if src.is_dir():
        kvx, defs = collect_dir(src)
    elif src.suffix.lower() in ('.zip', '.pk3'):
        kvx, defs = collect_zip(src)
    elif src.suffix.lower() in ('.7z', '.rar'):
        sys.exit('%s is a %s archive, which this script does not read. Unpack it first, e.g.\n'
                 '  7z x "%s" -o"%s"     (or: unrar x "%s")\n'
                 'then run: py scripts/install-voxels.py <unpacked folder>'
                 % (src, src.suffix[1:], src, src.with_suffix(''), src))
    else:
        sys.exit('%s is not a zip, pk3 or folder.' % src)

    if not kvx:
        sys.exit('No *.kvx files found in %s.' % src)

    dest = pathlib.Path(args.dest).expanduser() if args.dest else default_dest()
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in kvx:
        (dest / name).write_bytes(data)
    if defs:
        (dest / 'VOXELDEF.txt').write_bytes(b'\n'.join(d.rstrip(b'\r\n') + b'\n' for d in defs))

    names = sorted(n for n, _ in kvx)
    print('Installed %d KVX models%s into %s' % (len(names), ' and %d VOXELDEF file(s)' % len(defs) if defs else '', dest))
    print('First names: ' + ', '.join(names[:10]) + (' ...' if len(names) > 10 else ''))


if __name__ == '__main__':
    main()
