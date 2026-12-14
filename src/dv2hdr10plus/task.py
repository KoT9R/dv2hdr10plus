from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class SilentStage:
    def add(self, _amount):
        pass

    def at(self, _position):
        pass


@contextmanager
def silent_stage(_label, _total, _unit="bytes"):
    yield SilentStage()


@dataclass(frozen=True)
class Task:
    input: Path
    output: Path
    mode: str = "strict"
    profile7: str = "auto"
    encoder: str = "vt-quality"
    bitrate: float | None = None
    quality: float | None = None
    stage: Callable = silent_stage
