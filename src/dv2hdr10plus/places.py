import json
import os
import shlex
import subprocess
import time
import unicodedata
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

from dv2hdr10plus import core, splice
from dv2hdr10plus.core import ConversionError, is_matroska

WORKSPACE = ".dv2hdr10plus"
PROGRAMS = ("splice.py", "mkv_insert.py")
ROOM_TO_INSERT, ROOM_TO_REBUILD = 1.05, 2.2
GROWING = (".hevc", ".mkv")


def empty(folder):
    for file in folder.iterdir():
        empty(file) if file.is_dir() else file.unlink()
    folder.rmdir()


def require_room(folder, needed):
    disk = os.statvfs(folder)
    if disk.f_bavail * disk.f_frsize < needed:
        raise ConversionError(f"Not enough free space next to the output: this film needs {needed / 1e9:.0f} GB")


class Here:
    speaks_of = "this Mac"

    def __init__(self):
        self.kept = None

    def path(self, path):
        return path

    def check(self, task):
        if task.output.exists():
            raise ConversionError(f"{task.output} already exists")
        if not task.output.parent.is_dir():
            raise ConversionError(f"There is no folder {task.output.parent}")

    def root(self, task):
        return task.output.parent

    @contextmanager
    def workspace(self, task, keep):
        folder = self.root(task) / WORKSPACE / uuid.uuid4().hex[:12]
        folder.mkdir(parents=True)
        try:
            yield folder
        finally:
            if keep:
                self.kept = folder
            else:
                empty(folder)
                if not any(folder.parent.iterdir()):
                    folder.parent.rmdir()

    def assemble(self, job, source, stage):
        plan = json.loads((job / "plan.json").read_text())
        with stage("Writing", source.stat().st_size) as progress:
            rebuilt = job / "source.mkv"
            if is_matroska(source):
                try:
                    return splice.assemble(plan, job, progress.at)
                except (ValueError, IndexError) as refusal:
                    core.log(f"the container has to be rebuilt first: {refusal}")
                core.run(["mkvmerge", "-q", "-o", rebuilt, source], allowed=(0, 1))
            else:
                core.as_matroska(source, rebuilt, ("video", "audio", "subtitle"))
            plan |= {"source": str(rebuilt), "video_track": core.video_track(rebuilt)}
            counts = splice.assemble(plan, job, progress.at)
            rebuilt.unlink()
            return {**counts, "container": "rebuilt"}

    def publish(self, film, output):
        if output.exists():
            raise ConversionError(f"{output} appeared while the film was being converted; the new one is {film}")
        film.rename(output)


class Remote(Here):
    def __init__(self, host, share):
        super().__init__()
        mounted, separator, remote = share.partition("=")
        if not separator:
            raise ConversionError("--share is LOCAL=REMOTE: the same folder as it is mounted here and as the other computer sees it")
        self.host, self.mounted, self.remote, self.speaks_of = host, Path(mounted), Path(remote), host

    def path(self, mounted):
        try:
            inside = Path(mounted).absolute().relative_to(self.mounted)
        except ValueError:
            raise ConversionError(f"{mounted} is not inside the shared folder {self.mounted}")
        return self.remote / unicodedata.normalize("NFC", str(inside))

    def ssh(self, command, attempts):
        line = " ".join(shlex.quote(str(part)) for part in command)
        for attempt in range(1, attempts + 1):
            result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.host, line],
                                    capture_output=True, text=True)
            if result.returncode != 255:
                return result
            if attempt < attempts:
                time.sleep(15)
        raise ConversionError(f"No connection to {self.host}: {result.stderr.strip()}")

    def ask(self, *command, attempts=1):
        result = self.ssh(command, attempts)
        if result.returncode != 0:
            raise ConversionError(f"{self.host}: {result.stderr.strip()}")
        return result.stdout

    def refuses(self, *command):
        return self.ssh(command, 1).returncode != 0

    def check(self, task):
        if self.refuses("test", "-f", self.path(task.input)):
            raise ConversionError(f"{self.host} does not see {self.path(task.input)}")
        if self.refuses("test", "-d", self.path(task.output).parent):
            raise ConversionError(f"{self.host} has no folder {self.path(task.output).parent}")
        if not self.refuses("test", "-e", self.path(task.output)):
            raise ConversionError(f"{task.output} already exists")
        if not is_matroska(task.input):
            raise ConversionError(f"Only MKV files can be assembled on {self.host}")
        if self.refuses("python3", "-c", "pass"):
            raise ConversionError(f"{self.host} needs python3")

    def root(self, _task):
        return self.mounted

    def assemble(self, job, source, stage):
        for name in PROGRAMS:
            (job / name).write_bytes(Path(__file__).with_name(name).read_bytes())
        here = shlex.quote(str(self.path(job)))
        self.ask("sh", "-c", f"cd {here} && PATH=$PATH:/usr/sbin nohup $(command -v ionice > /dev/null && echo ionice -c3) "
                             f"nice -n19 python3 -B splice.py {here} > splice.log 2>&1 < /dev/null &")
        try:
            with stage("Writing", source.stat().st_size) as progress:
                status = self.wait(job, progress)
        except BaseException:
            with suppress(ConversionError):
                self.ssh(["pkill", "-f", f"[s]plice.py.*{job.name}"], 1)
            raise
        if not status.pop("ok"):
            raise ConversionError(f"{self.host} could not write the film:\n{status['error']}")
        return status

    def wait(self, job, progress):
        here, report = (shlex.quote(str(path)) for path in (self.path(job), self.path(job) / "status.json"))
        while True:
            answer = self.ask("sh", "-c", f"cat {report} 2>/dev/null || {{ pgrep -f '[s]plice.py.*{job.name}' > /dev/null "
                                          f"&& ls -l {here}; }} || cat {report} 2>/dev/null || echo stopped", attempts=40)
            if answer.strip() == "stopped":
                raise ConversionError(f"The work on {self.host} stopped without a result")
            if answer.startswith("{"):
                return json.loads(answer)
            sizes = [int(line.split()[4]) for line in answer.splitlines() if line.endswith(GROWING)]
            progress.at(max(sizes, default=0))
            time.sleep(3)

    def publish(self, film, output):
        old, new = (shlex.quote(str(self.path(path))) for path in (film, output))
        self.ask("sh", "-c", f"mv -n {old} {new} && test ! -e {old}", attempts=5)
