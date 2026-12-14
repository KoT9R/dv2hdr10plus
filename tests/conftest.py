import pytest

import clip


@pytest.fixture(scope="session")
def film(tmp_path_factory):
    return clip.make(tmp_path_factory.mktemp("film"))


@pytest.fixture(scope="session")
def hlg_film(tmp_path_factory):
    return clip.make(tmp_path_factory.mktemp("hlg"), "8.4")


@pytest.fixture(scope="session")
def profile5_film(tmp_path_factory):
    return clip.make(tmp_path_factory.mktemp("profile5"), "5")
