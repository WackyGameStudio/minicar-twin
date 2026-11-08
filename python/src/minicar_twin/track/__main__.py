"""Command line: validate layouts and bake mat textures.

    uv run python -m minicar_twin.track check
    uv run python -m minicar_twin.track bake --layout ring --style default
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ..paths import LAYOUTS_DIR, STYLES_DIR, repo_relative
from .bake import bake, default_output_dir, write_bake
from .schema import TrackFormatError, load_layout, load_style


def _resolve(value: str, folder: Path) -> Path:
    path = Path(value)
    if path.suffix == ".json" or path.exists():
        return path
    return folder / f"{value}.json"


def _paths(values: list[str] | None, folder: Path) -> list[Path]:
    if not values:
        return sorted(folder.glob("*.json"))
    return [_resolve(v, folder) for v in values]


def cmd_check(args) -> int:
    ok = True
    for path in _paths(args.layout, LAYOUTS_DIR):
        try:
            layout = load_layout(path)
        except (OSError, TrackFormatError) as exc:
            print(f"FAIL {path}: {exc}")
            ok = False
            continue
        lengths = ", ".join(f"{spec.road.id} {spec.road.length:.3f} m" for spec in layout.roads)
        print(f"ok   {repo_relative(path)}: layout '{layout.id}', roads: {lengths}, props: {len(layout.props)}")
    for path in _paths(args.style, STYLES_DIR):
        try:
            style = load_style(path)
        except (OSError, TrackFormatError) as exc:
            print(f"FAIL {path}: {exc}")
            ok = False
            continue
        print(f"ok   {repo_relative(path)}: style '{style.id}'")
    return 0 if ok else 1


def cmd_bake(args) -> int:
    layouts = [load_layout(p) for p in _paths(args.layout or ["ring"], LAYOUTS_DIR)]
    styles = [load_style(p) for p in _paths(args.style or ["default"], STYLES_DIR)]
    if args.out and len(layouts) * len(styles) > 1:
        print("--out needs exactly one layout and one style", file=sys.stderr)
        return 2
    for layout in layouts:
        for style in styles:
            started = time.perf_counter()
            result = bake(layout, style, px_per_m=args.px_per_m)
            out_dir = Path(args.out) if args.out else default_output_dir(layout, style)
            meta = write_bake(layout, style, result, out_dir)
            width, height = meta["mat"]["size_px"]
            elapsed = time.perf_counter() - started
            print(f"baked {layout.id}/{style.id}: {width}x{height} px -> {repo_relative(out_dir)} ({elapsed:.1f} s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m minicar_twin.track", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="validate layout and style files (all by default)")
    check.add_argument("--layout", action="append", help="layout id or path (repeatable)")
    check.add_argument("--style", action="append", help="style id or path (repeatable)")
    check.set_defaults(func=cmd_check)

    bake_cmd = sub.add_parser("bake", help="bake mat textures (default: ring x default)")
    bake_cmd.add_argument("--layout", action="append", help="layout id or path (repeatable)")
    bake_cmd.add_argument("--style", action="append", help="style id or path (repeatable)")
    bake_cmd.add_argument("--out", help="output folder (default: data/tracks/<layout>/<style>)")
    bake_cmd.add_argument("--px-per-m", type=int, help="override the layout texture resolution")
    bake_cmd.set_defaults(func=cmd_bake)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
