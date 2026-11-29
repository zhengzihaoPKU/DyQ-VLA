from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import setuptools


@pytest.fixture
def build_config(monkeypatch):
    monkeypatch.delenv("DYQ_BUILD_CUDA", raising=False)
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    return runpy.run_path(str(Path(__file__).parents[1] / "setup.py"))


def test_cublas_discovery_uses_active_python_package(build_config, tmp_path, monkeypatch):
    package = tmp_path / "custom-environment" / "nvidia" / "cublas"
    (package / "include").mkdir(parents=True)
    (package / "lib").mkdir()
    (package / "lib" / "libcublas.so.13").touch()
    discover = build_config["cuda_dependency_paths"]
    monkeypatch.setitem(
        discover.__globals__, "find_spec",
        lambda name: SimpleNamespace(submodule_search_locations=[str(package)]),
    )
    includes, libraries = discover(str(tmp_path / "cuda"))
    assert includes == [str(package / "include")]
    assert libraries == [str(package / "lib")]
    assert build_config["cublas_link_library"](libraries) == ":libcublas.so.13"


def test_cublas_discovery_falls_back_to_cuda_toolkit(build_config, tmp_path, monkeypatch):
    toolkit = tmp_path / "cuda"
    library = toolkit / "targets" / "x86_64-linux" / "lib"
    library.mkdir(parents=True)
    (library / "libcublas.so").touch()
    discover = build_config["cuda_dependency_paths"]

    def package_missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setitem(discover.__globals__, "find_spec", package_missing)
    includes, libraries = discover(str(toolkit))
    assert includes == []
    assert libraries == [str(library)]
    assert build_config["cublas_link_library"](libraries) == "cublas"


def test_missing_cublas_has_actionable_error(build_config):
    with pytest.raises(RuntimeError, match="active Python environment or CUDA_HOME"):
        build_config["cublas_link_library"]([])
