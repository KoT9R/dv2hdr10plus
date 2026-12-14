from pathlib import Path

from dv2hdr10plus import av1_hdr10plus, core, fel, films, stream, transcode
from dv2hdr10plus.core import ConversionError, is_matroska
from dv2hdr10plus.places import ROOM_TO_INSERT, ROOM_TO_REBUILD, Here, require_room

SUFFIX = ".HDR10plus.mkv"


def default_output(source, folder=None):
    return Path(folder or source.parent) / f"{source.stem}{SUFFIX}"


def layer_plan(task, film, st):
    if film.profile[0] != 7 or task.profile7 == "keep":
        return {"choice": "keep"}
    return fel.choose(task, st)


def convert(task, place, keep_work=False):
    place.check(task)
    film = films.examine(task.input)
    if film.refusal:
        raise ConversionError(f"{film.path.name}: {film.refusal}")
    if films.is_cut_short(task.input):
        raise ConversionError(f"{film.path.name} is cut short: is it still being copied?")
    st, dovi = core.probe(task.input)
    if film.encoded_again or film.av1:
        place = Here()
    rebuilds = film.encoded_again or film.av1 or film.profile[0] == 7 or not is_matroska(task.input)
    require_room(place.root(task), film.size * (ROOM_TO_REBUILD if rebuilds else ROOM_TO_INSERT))
    with place.workspace(task, keep_work) as work:
        if film.encoded_again:
            made, report = transcode.run(task, st, film.encoded_again, work)
        elif film.av1:
            made, report = av1_hdr10plus.run(task, st, dovi, film.av1, work)
        else:
            layers = layer_plan(task, film, st)
            if layers["choice"] == "compose":
                made, report = transcode.run(task, st, "7 FEL", work, layers)
            else:
                made, report = stream.run(task, st, dovi, place, work, layers["choice"])
                report["layer_choice"] = layers if film.profile[0] == 7 else None
        failed = [name for name, passed in report["checks"].items() if not passed]
        if failed:
            raise ConversionError(f"The new file did not pass its checks and was not kept: {', '.join(failed)}")
        place.publish(made, task.output)
    return {"input": str(task.input), "output": str(task.output), "mode": task.mode, **report}
