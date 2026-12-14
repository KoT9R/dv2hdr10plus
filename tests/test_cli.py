import json
import os
import shutil
from pathlib import Path

import pytest

from dv2hdr10plus import cli
from dv2hdr10plus.places import WORKSPACE

FAKE_SSH = """#!/bin/sh
for last; do :; done
echo "$last" >> "{log}"
exec sh -c "$last"
"""


@pytest.fixture
def folder(film, tmp_path):
    copy = tmp_path / "films"
    copy.mkdir()
    shutil.copyfile(film, copy / "film.mkv")
    return copy


def test_a_bare_file_is_converted_next_to_itself(folder, capsys):
    assert cli.main([str(folder / "film.mkv")]) == 0
    assert (folder / "film.HDR10plus.mkv").is_file()
    said = capsys.readouterr().out
    assert "film.HDR10plus.mkv: Dolby Vision 8.1 + HDR10+" in said and "13 checks passed" in said


def test_names_are_shown_as_they_are(folder, capsys, monkeypatch):
    monkeypatch.setattr(cli.console, "width", 200)
    assert cli.main(["info", str((folder / "film.mkv").rename(folder / "a [b] :v: c.mkv"))]) == 0
    assert "a [b] :v: c.mkv" in capsys.readouterr().out


def test_second_run_over_a_folder_skips_what_is_done(folder, capsys):
    report = folder / "report.json"
    assert cli.main(["convert", str(folder), "--report", str(report)]) == 0
    assert json.loads(report.read_text())[0]["checks"]["picture slices identical"] is True
    capsys.readouterr()
    assert cli.main(["convert", str(folder)]) == 0
    assert "skipped: film.HDR10plus.mkv already exists" in capsys.readouterr().out


def test_one_bad_film_does_not_stop_the_others(folder, capsys):
    (folder / "a.mkv").write_bytes(b"not a film")
    assert cli.main([str(folder / "a.mkv"), str(folder / "film.mkv")]) == 1
    said = capsys.readouterr().out
    assert "1 converted, 0 skipped, 1 failed" in said and "Traceback" not in said


@pytest.mark.parametrize("words, complaint", [
    (["missing.mkv"], "There is no file missing.mkv"),
    (["a.mkv", "b.mkv", "-o", "one.mkv"], "has to be an existing folder"),
    (["a.mkv", "-o", "a.mp4"], "has to be an MKV file"),
    (["x/a.mkv", "x/a.mp4"], "would become the same file"),
    (["a.mkv", "--remote", "nas"], "--remote and --share go together"),
])
def test_mistakes_are_explained(words, complaint, capsys):
    assert cli.main(words) == 1
    assert complaint in " ".join(capsys.readouterr().out.split())


def test_info_tells_what_would_happen(film, hlg_film, capsys, monkeypatch):
    monkeypatch.setattr(cli.console, "width", 200)
    assert cli.main(["info", str(film), str(hlg_film)]) == 0
    said = capsys.readouterr().out
    assert "HDR10+ added, picture untouched" in said and "Dolby Vision is lost" in said


def test_doctor_names_what_to_install(capsys, monkeypatch):
    assert cli.main(["doctor"]) == 0
    monkeypatch.setattr(cli.shutil, "which", lambda name: None if name.startswith("mkv") else f"/bin/{name}")
    assert cli.main(["doctor"]) == 1
    assert "brew install mkvtoolnix" in capsys.readouterr().out


def test_another_computer_writes_the_film(folder, tmp_path, monkeypatch, capsys):
    tools, log = tmp_path / "tools", tmp_path / "commands.txt"
    tools.mkdir()
    ssh = tools / "ssh"
    ssh.write_text(FAKE_SSH.format(log=log))
    ssh.chmod(0o755)
    there = tmp_path / "there"
    there.symlink_to(folder)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    assert cli.main([str(folder / "film.mkv"), "--remote", "nas", "--share", f"{folder}={there}"]) == 0
    assert (folder / "film.HDR10plus.mkv").is_file() and not (folder / WORKSPACE).exists()
    commands = log.read_text()
    assert "splice.py" in commands and str(there) in commands and str(folder / "film.mkv") not in commands
    assert "13 checks passed" in capsys.readouterr().out


def test_remote_film_has_to_be_in_the_shared_folder(film, tmp_path, capsys):
    share = tmp_path / "share"
    share.mkdir()
    assert cli.main([str(film), "-o", str(share), "--remote", "nas", "--share", f"{share}=/srv"]) == 1
    assert "is not inside the shared folder" in " ".join(capsys.readouterr().out.split())
