"""Command-line tools for Agent-Driven Virtual-World Simulation."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from . import godot, simulators
from .common import read_json, write_json


def godot_version(executable):
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True,
                                errors="replace", check=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def godot_version_supported(version):
    match = re.match(r"([0-9]+)\.([0-9]+)\b", version or "")
    return match is not None and (int(match[1]), int(match[2])) >= (4, 3)


def doctor():
    from imageio_ffmpeg import get_ffmpeg_exe
    from . import depth
    from .segmentation import checkpoint_path

    sam3 = checkpoint_path()
    result = {name: shutil.which(name) for name in ("godot", "xvfb-run", "xauth", "vglrun")}
    try:
        result["ffmpeg"] = shutil.which(get_ffmpeg_exe())
    except (RuntimeError, OSError, subprocess.SubprocessError):
        result["ffmpeg"] = None
    version = godot_version(result["godot"])
    supported = godot_version_supported(version)
    software = supported and all(result[name] for name in ("godot", "xvfb-run", "xauth", "ffmpeg"))
    result.update({
        "godot_version": version,
        "godot_supported": supported,
        "ready": {"software": software, "gpu": software and bool(result["vglrun"])},
        "optional": {
            "simulators_dir": {"path": str(simulators.SIMULATORS), "exists": simulators.SIMULATORS.is_dir()},
            "vggt_omega": {"source": str(depth.SOURCE), "checkpoint": str(depth.CHECKPOINT),
                           "checkpoint_present": depth.CHECKPOINT.is_file()},
            "sam3": {"checkpoint": str(sam3), "checkpoint_present": sam3.is_file()},
        },
    })
    return result


def add_memory_commands(commands):
    group = commands.add_parser("memory", help="Inspect and maintain observed world memory")
    stages = group.add_subparsers(dest="memory_command", required=True)
    inspect = stages.add_parser("inspect", help="Write candidate images and contact sheets")
    update = stages.add_parser("update", help="Write a new memory snapshot")
    for command in (inspect, update):
        command.add_argument("--rollout", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--stage", choices=("init", "prepare", "update"),
                             type=lambda value: value.removeprefix("memory_"),
                             help="Defaults to init without previous memory, update with a video, or prepare")
        command.add_argument("--previous", type=Path)
        command.add_argument("--first-frame", type=Path)
        command.add_argument("--video", type=Path)
        command.add_argument("--chunk", type=int)
        command.add_argument("--final-depth", type=Path)
    inspect.add_argument("--extra-frames", type=int, nargs="+", default=[])
    update.add_argument("--options", help="JSON object or path to a JSON file")

    retrieve = stages.add_parser("retrieve", help="Inspect or assemble multimodal references")
    retrieve.add_argument("--rollout", type=Path, required=True)
    retrieve.add_argument("--memory", type=Path, required=True)
    retrieve.add_argument("--out", type=Path, help="New output directory when building references")
    retrieve.add_argument("--inspect", action="store_true", help="Print the dynamic inventory")
    anchors = retrieve.add_mutually_exclusive_group()
    anchors.add_argument("--first-frame", type=Path)
    anchors.add_argument("--last-second", type=Path)
    retrieve.add_argument("--chunk", type=int)
    retrieve.add_argument("--options", help="JSON object or path to a JSON file")
    stages.add_parser("validate", help="Verify Memory and summarize its contents").add_argument("directory", type=Path)


def memory_options(value, allowed):
    if value is None:
        return {}
    options = json.loads(value) if value.lstrip().startswith(("{", "[")) else read_json(Path(value).expanduser())
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError(f"Expected a JSON object with optional keys {', '.join(sorted(allowed))}.")
    return options


def run_memory(args):
    from . import memory

    if args.memory_command == "validate":
        return memory.summarize(args.directory)
    if args.memory_command == "retrieve":
        from . import references
        if args.inspect:
            return references.inspect_inputs(args.rollout, args.memory)
        if args.out is None:
            raise ValueError("Memory retrieve requires --out unless --inspect is set.")
        options = memory_options(args.options, {"object_views", "exclude_history"})
        return references.build(args.rollout, args.memory, args.out, first_frame=args.first_frame,
                                last_second=args.last_second, chunk=args.chunk, **options)
    options = ({"extra_frames": args.extra_frames} if args.memory_command == "inspect" else
               memory_options(args.options, {"extra_frames", "view_updates", "appearance_updates"}))
    request = memory.make_request(args.rollout, stage=args.stage, previous=args.previous, first_frame=args.first_frame,
                                  video=args.video, chunk=args.chunk, final_depth=args.final_depth, **options)
    if args.memory_command == "inspect":
        return memory.inspect_request(request, args.out)
    return memory.generate(request, args.out)


def main():
    parser = argparse.ArgumentParser(prog="wa", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("project-new", help="Create an editable Godot world")
    build.add_argument("directory", type=Path)
    solve = commands.add_parser("physics-new", help="Create a world with a physical solver")
    solve.add_argument("directory", type=Path)
    solve.add_argument("--profile", choices=simulators.PROFILES, required=True)
    listing = commands.add_parser("simulators", help="Show solver capabilities and local entry points")
    listing.add_argument("backend", nargs="?", choices=simulators.BACKENDS)
    depth = commands.add_parser("image-depth", help="Estimate depth and camera intrinsics for Virtual World Building")
    depth.add_argument("image", type=Path)
    depth.add_argument("directory", type=Path)
    roll = commands.add_parser("rollout", help="Execute a world and render semantic observations and native depth")
    roll.add_argument("project", type=Path)
    roll.add_argument("directory", type=Path, help="New directory for this interaction")
    roll.add_argument("--frames", type=int, default=24, help="1–336 samples at 24 fps")
    roll.add_argument("--action", type=Path, help="JSON input passed to scene.build")
    roll.add_argument("--state", type=Path, help="Restore an earlier world_state.json before execution")
    roll.add_argument("--software", action="store_true", help="Use Xvfb and Mesa software OpenGL")
    frame = commands.add_parser("frame", help="Extract a frame from a video to PNG")
    frame.add_argument("video", type=Path)
    frame.add_argument("index", type=int)
    frame.add_argument("output", type=Path)
    add_memory_commands(commands)
    commands.add_parser("doctor", help="Locate the executables used by the modeling harness")
    args = parser.parse_args()
    try:
        if args.command == "project-new":
            result = godot.scaffold(args.directory)
        elif args.command == "physics-new":
            result = simulators.scaffold(args.directory, args.profile)
        elif args.command == "simulators":
            result = simulators.describe(args.backend)
        elif args.command == "image-depth":
            from .depth import estimate_images
            image = args.image.resolve(strict=True)
            directory = args.directory.resolve()
            directory.mkdir(parents=True, exist_ok=False)
            items = estimate_images([(0, {"path": str(image), "role": "input image"})], directory)
            write_json(directory / "manifest.json", {"items": [items[0]]})
            result = {"depth": str(directory)}
        elif args.command == "rollout":
            request = {"project": args.project, "frames": args.frames, "software": args.software}
            for name in ("action", "state"):
                path = getattr(args, name)
                if path is not None:
                    request[name] = str(path.resolve(strict=True))
            result = godot.render(request, args.directory)
        elif args.command == "frame":
            from .media import image_frame
            result = {"frame": image_frame(args.video, args.index, args.output)}
        elif args.command == "memory":
            try:
                result = run_memory(args)
            except (KeyError, IndexError, TypeError, RuntimeError) as error:
                raise ValueError(f"Unable to process Memory: {error}") from error
        else:
            result = doctor()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"wa: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
