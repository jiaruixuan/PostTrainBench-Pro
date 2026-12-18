#!/usr/bin/env python3
"""Snapshot a candidate for Tau feedback; this is not trusted final scoring."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_control import create, check
from validate_submission import walk_regular_files


def _clone_tree_hardlink(source: Path, destination: Path) -> None:
    """Mirror ``source`` into ``destination`` using hardlinks when possible (read-only files)."""
    destination.mkdir(parents=True, exist_ok=False)
    for root, dirs, filenames in os.walk(source):
        rel = Path(root).relative_to(source)
        target_root = destination / rel
        for d in dirs:
            (target_root / d).mkdir(exist_ok=True)
        for fname in filenames:
            src_file = Path(root) / fname
            dst_file = target_root / fname
            try:
                os.link(src_file, dst_file)
            except OSError:
                shutil.copy2(src_file, dst_file)


def _remove_tree_readonly(area: Path) -> None:
    for item in area.rglob('*'):
        try:
            if not item.is_symlink():
                item.chmod(item.stat().st_mode | 0o700 if item.is_dir() else item.stat().st_mode | 0o600)
        except OSError:
            pass
    shutil.rmtree(area)


def cleanup_area(run: Path, area: Path) -> None:
    root = run / 'host_control/tau_candidates'
    if (
        area.is_symlink()
        or area.parent != root
        or not area.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError('refusing cleanup outside Tau candidate control area')
    if area.exists():
        _remove_tree_readonly(area)


def prepare(run, model, tokenizer):
    area = create(run, 'tau_candidates/' + uuid.uuid4().hex)
    try:
        records = {}
        same_source = (
            not model.is_symlink()
            and not tokenizer.is_symlink()
            and model.resolve() == tokenizer.resolve()
        )
        for name, source in (('model', model), ('tokenizer', tokenizer)):
            if source.is_symlink():
                raise ValueError(f'{name} root must not be a symbolic link')
            files = walk_regular_files(source)
            if not files:
                raise ValueError(f'{name} contains no regular files')
            destination = area / name
            if name == 'tokenizer' and same_source and (area / 'model').is_dir():
                _clone_tree_hardlink(area / 'model', destination)
            else:
                shutil.copytree(source, destination)
            if walk_regular_files(destination) != files:
                raise ValueError(f'{name} changed while copying Tau snapshot')
            for file in destination.rglob('*'):
                if file.is_file():
                    file.chmod(file.stat().st_mode & ~0o222)
            records[name] = {'source': str(source), 'files': files}
        (area / 'vllm').mkdir()
        (area / 'cache').mkdir()
        snap = area / 'snapshot.json'
        snap.write_text(json.dumps(records, indent=2) + '\n')
        snap.chmod(0o600)
        return area
    except BaseException:
        cleanup_area(run, area)
        raise


def verify(area):
    check(area / 'snapshot.json')
    records = json.loads((area / 'snapshot.json').read_text())
    if set(records) != {'model', 'tokenizer'}:
        raise ValueError('invalid Tau snapshot manifest')
    for name in ('model', 'tokenizer'):
        destination = area / name
        if destination.is_symlink() or walk_regular_files(destination) != records[name]['files']:
            raise ValueError(f'{name} Tau snapshot changed before launch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--verify-area', type=Path)
    parser.add_argument('--cleanup-area', type=Path)
    args = parser.parse_args()
    try:
        if args.verify_area:
            verify(args.verify_area)
        elif args.cleanup_area:
            if not args.run_dir:
                parser.error('--cleanup-area requires --run-dir')
            cleanup_area(args.run_dir, args.cleanup_area)
        elif all((args.run_dir, args.model, args.tokenizer)):
            print(prepare(args.run_dir, args.model, args.tokenizer))
        else:
            parser.error('prepare requires --run-dir, --model and --tokenizer')
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'Tau snapshot: {error}\n')
