import argparse
import json
import logging
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text

from dv2hdr10plus import __version__, core, films
from dv2hdr10plus.convert import SUFFIX, convert, default_output
from dv2hdr10plus.core import ConversionError
from dv2hdr10plus.places import Here, Remote
from dv2hdr10plus.task import Task

COMMANDS = ("convert", "info", "doctor")
EXPECTED_ERRORS = (ConversionError, OSError, ValueError, subprocess.CalledProcessError)
PROGRAMS = {
    "ffmpeg": ("ffmpeg", "-version"), "ffprobe": ("ffmpeg", "-version"),
    "mkvmerge": ("mkvtoolnix", "--version"), "mkvextract": ("mkvtoolnix", "--version"), "mkvpropedit": ("mkvtoolnix", "--version"),
    "dovi_tool": ("dovi_tool", "--version"), "hdr10plus_tool": ("hdr10plus_tool", "--version"),
}
EPILOG = """examples:
  dv2hdr10plus film.mkv                   write film.HDR10plus.mkv next to the film
  dv2hdr10plus convert season/ -o out/    convert every Dolby Vision film of a folder
  dv2hdr10plus info film.mkv              show what is inside and what would happen
  dv2hdr10plus doctor                     check that everything needed is installed
"""

console = Console(highlight=False, emoji=False)


def gigabytes(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def clock(seconds):
    return str(timedelta(seconds=round(seconds)))


class Details(logging.Handler):
    def emit(self, record):
        console.print(self.format(record), style="dim", markup=False, soft_wrap=True)


class Bar:
    def __init__(self, progress, line):
        self.progress, self.line = progress, line

    def add(self, amount):
        self.progress.advance(self.line, amount)

    def at(self, position):
        self.progress.update(self.line, completed=position)


@contextmanager
def stage(label, total, _unit="bytes"):
    started = time.monotonic()
    columns = [TextColumn("  {task.description:<17}"), BarColumn(40), TaskProgressColumn(), TimeRemainingColumn(compact=True)]
    if total is None:
        columns = [TextColumn("  {task.description:<17}"), SpinnerColumn("line")]
    with Progress(*columns, console=console, transient=True, disable=not console.is_terminal) as progress:
        yield Bar(progress, progress.add_task(label, total=total))
    console.print(f"  {label:<17}[dim]{clock(time.monotonic() - started)}[/]")


def described(film):
    dolby = f"Dolby Vision {film.dolby_name}" if film.dovi else "no Dolby Vision"
    return f"{dolby}, {film.width}x{film.height}, {clock(film.seconds)}, {gigabytes(film.size)}"


def line(mark, colour, text):
    console.print(f"[{colour}]{mark}[/] ", end="")
    console.print(text, markup=False, soft_wrap=True)


def planned(arguments):
    folders = [path for path in arguments.input if path.is_dir()]
    sources = [(path, False) for path in arguments.input if not path.is_dir()]
    sources += [(path, True) for folder in folders for path in films.found_in(folder) if not path.name.endswith(SUFFIX)]
    several, output = len(sources) > 1 or bool(folders), arguments.output
    if output is not None and not output.is_dir():
        if several:
            raise ConversionError(f"{output} has to be an existing folder, because there is more than one film")
        if output.suffix.lower() != ".mkv":
            raise ConversionError(f"The output has to be an MKV file or an existing folder: {output}")
        return [(path, output, found) for path, found in sources]
    outputs = [default_output(path, output) for path, _ in sources]
    repeated = {path.name for path in outputs if outputs.count(path) > 1}
    if repeated:
        raise ConversionError(f"Several films would become the same file: {', '.join(sorted(repeated))}")
    return [(path, target, found) for (path, found), target in zip(sources, outputs)]


def reason_to_skip(path, output):
    if output.exists():
        return f"{output.name} already exists"
    return films.examine(path).refusal


def report_to(path, reports):
    if path is not None:
        path.write_text(json.dumps(reports, indent=2, default=lambda value: value.item()) + "\n")


def convert_command(arguments):
    if (arguments.remote is None) != (arguments.share is None):
        raise ConversionError("--remote and --share go together")
    place = Remote(arguments.remote, arguments.share) if arguments.remote else Here()
    work, reports, failed = planned(arguments), [], 0
    if not work:
        raise ConversionError("There are no films here")
    for number, (path, output, found) in enumerate(work, 1):
        console.print(f"[bold]{f'{number}/{len(work)} ' if len(work) > 1 else ''}[/]", end="")
        console.print(path.name, style="bold", markup=False, soft_wrap=True)
        started = time.monotonic()
        try:
            skipped = reason_to_skip(path, output) if found else None
            if skipped:
                line("-", "yellow", f"skipped: {skipped}")
                continue
            console.print(f"  {described(films.examine(path))}")
            task = Task(path, output, arguments.mode, arguments.profile7, arguments.encoder, arguments.bitrate,
                        arguments.quality, stage)
            report = convert(task, place, arguments.keep_work)
        except Exception as error:
            failed += 1
            line("x", "red", str(error) if isinstance(error, EXPECTED_ERRORS) else f"{type(error).__name__}: {error}")
            reports.append({"input": str(path), "error": str(error)})
            logging.getLogger("dv2hdr10plus").info("what happened", exc_info=error)
        else:
            seconds = round(time.monotonic() - started)
            reports.append({**report, "seconds": seconds})
            line("+", "green", f"{output.name}: {report['result']}")
            console.print(f"  [dim]{report['frames']:,} frames, {report['shots']:,} scenes, "
                          f"{len(report['checks'])} checks passed, {clock(seconds)}[/]")
        finally:
            report_to(arguments.report, reports)
    if len(work) > 1:
        done = sum("error" not in report for report in reports)
        console.print(f"[bold]{done} converted, {len(work) - done - failed} skipped, {failed} failed[/]")
    return 1 if failed else 0


def info_command(arguments):
    paths = [path for given in arguments.input for path in (films.found_in(given) if given.is_dir() else [given])]
    table, failed = Table(box=None, pad_edge=False), 0
    for title in ("Film", "Video", "Dolby Vision", "HDR10+", "What convert does"):
        table.add_column(title, overflow="fold")
    for path in paths:
        try:
            film = films.examine(path)
            kind = films.layers_of(film) if film.dovi and film.profile[0] == 7 else film.dolby_name
            table.add_row(Text(path.name), f"{film.width}x{film.height} {film.codec}, {clock(film.seconds)}, {gigabytes(film.size)}",
                          kind, "yes" if film.hdr10plus else "no", films.outcome(film, kind))
        except EXPECTED_ERRORS as error:
            failed += 1
            table.add_row(Text(path.name), "", "", "", Text(str(error)))
    console.print(table)
    return 1 if failed else 0


def installed_version(program, flag):
    said = subprocess.run([program, flag], capture_output=True, text=True).stdout
    found = re.search(r"v?(\d+(?:\.\d+)+)", said)
    return found[1] if found else "installed"


def doctor_command(_arguments):
    missing, good = [], True

    def tell(name, passed, text):
        nonlocal good
        good &= passed
        line("+" if passed else "x", "green" if passed else "red", f"{name:<15} {text}")

    silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    tell("computer", silicon, "Mac with Apple silicon" if silicon else "a Mac with Apple silicon is needed")
    for program, (package, flag) in PROGRAMS.items():
        found = shutil.which(program) is not None
        tell(program, found, installed_version(program, flag) if found else "not found")
        if not found and package not in missing:
            missing.append(package)
    try:
        usable = subprocess.run([core.gpu_tool()], capture_output=True, text=True)
        tell("dvgpu", "usage" in usable.stderr, "works" if "usage" in usable.stderr else
             f"does not start, reinstall dv2hdr10plus: {usable.stderr.strip().splitlines()[0] if usable.stderr.strip() else ''}")
    except ConversionError:
        tell("dvgpu", False, "not found, reinstall dv2hdr10plus")
    if missing:
        console.print(f"\nInstall what is missing:\n\n  brew install {' '.join(missing)}\n")
    elif good:
        console.print("Everything is ready.")
    return 0 if good else 1


def parser():
    top = argparse.ArgumentParser(prog="dv2hdr10plus", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG,
                                  description="Adds HDR10+ to Dolby Vision films, measured from the picture itself.")
    top.add_argument("--version", action="version", version=f"dv2hdr10plus {__version__}")
    commands = top.add_subparsers(dest="command", metavar="command", required=True)

    make = commands.add_parser("convert", help="add HDR10+ to films (the default command)",
                               description="Writes a new MKV with HDR10+ next to each film. The film itself is never changed.")
    make.add_argument("input", nargs="+", type=Path, metavar="FILM", help="MKV or MP4 file, or a folder with films")
    make.add_argument("-o", "--output", type=Path, metavar="PATH", help="MKV file or folder for the result (default: next to the film)")
    make.add_argument("--mode", choices=["strict", "studio", "experimental"], default="strict",
                      help="strict: HDR10+ Profile A, exactly by the standard (default); studio: Profile B with a tone curve, counted "
                           "the way studio files are; experimental: Profile A with the peak brightness in the distribution")
    make.add_argument("--report", type=Path, metavar="JSON", help="write measurements and checks to a file")
    make.add_argument("--keep-work", action="store_true", help="keep the temporary folder, for investigating a problem")
    make.add_argument("-v", "--verbose", action="store_true", help="show the programs that run and what they say")

    layers = make.add_argument_group("Dolby Vision 7 (UHD Blu-ray)")
    layers.add_argument("--profile7", choices=["auto", "keep", "compose"], default="auto",
                        help="auto: an empty second layer is dropped (profile 8.1), a real one is kept, or merged into the picture if "
                             "that looks closer to the original (default); keep: leave both layers as they are; compose: always "
                             "merge a real second layer and encode again")

    encoding = make.add_argument_group("films that have to be encoded again (profiles 5, 8.4, 10.0, 10.4, some 7)")
    encoding.add_argument("--encoder", choices=["vt-quality", "vt-speed", "x265"], default="vt-quality",
                          help="vt-quality and vt-speed use the media engine of the Mac (default: vt-quality); x265 is slow")
    rate = encoding.add_mutually_exclusive_group()
    rate.add_argument("--bitrate", type=float, metavar="MBIT", help="target bitrate in Mbit/s (default: that of the film)")
    rate.add_argument("--quality", type=float, metavar="Q", help="constant quality: 0 to 1 for vt, CRF for x265")

    other = make.add_argument_group("film on another computer (Raspberry Pi, NAS)")
    other.add_argument("--remote", metavar="USER@HOST", help="let this computer write the result, so the film is not sent back and "
                                                             "forth; needs ssh with a key and python3 there")
    other.add_argument("--share", metavar="LOCAL=REMOTE", help="the shared folder here and there, such as /Volumes/media=/srv/media")
    make.set_defaults(run=convert_command)

    show = commands.add_parser("info", help="show what is inside a film and what convert would do")
    show.add_argument("input", nargs="+", type=Path, metavar="FILM")
    show.add_argument("-v", "--verbose", action="store_true", help="show the programs that run and what they say")
    show.set_defaults(run=info_command)

    check = commands.add_parser("doctor", help="check that everything needed is installed")
    check.set_defaults(run=doctor_command, verbose=False)
    return top


def with_default_command(words):
    return words if not words or words[0] in (*COMMANDS, "-h", "--help", "--version") else ["convert", *words]


def main(words=None):
    words = sys.argv[1:] if words is None else words
    if not words:
        parser().print_help()
        return 0
    arguments = parser().parse_args(with_default_command(words))
    if arguments.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[Details()])
    try:
        return arguments.run(arguments)
    except EXPECTED_ERRORS as error:
        line("x", "red", str(error))
        return 1
    except KeyboardInterrupt:
        line("x", "red", "stopped, nothing was left behind")
        return 130
