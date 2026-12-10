"""Checks for the library command line the native game runs (app/boom/library_cli.py); no network: download and prepare
are fakes. Run: python -m tests.test_boom_library_cli (also pytest-compatible)."""
from app.boom import library_cli


class Fakes:
    def __init__(self, in_catalog=True, download_error=None, appears=True, prepare_error=None):
        self.in_catalog, self.download_error, self.appears, self.prepare_error = in_catalog, download_error, appears, prepare_error
        self.calls: list[str] = []

    def install(self):
        library_cli.in_catalog = lambda n: self.in_catalog
        library_cli.asset_available = lambda n: self.appears
        library_cli.download_asset = self._download
        library_cli.prepare = self._prepare
        library_cli.sync_catalog = lambda: 7

    def _download(self, name):
        self.calls.append(f"download {name}")
        if self.download_error:
            raise ConnectionError(self.download_error)

    def _prepare(self, name):
        self.calls.append(f"prepare {name}")
        if self.prepare_error:
            raise ValueError(self.prepare_error)


def lines_of(capfd_out: str) -> list[str]:
    return [ln for ln in capfd_out.splitlines() if ln]


def check(capsys, fakes, argv, status, expected_lines, calls):
    fakes.install()
    assert library_cli.main(argv) == status
    assert lines_of(capsys.readouterr().out) == expected_lines
    assert fakes.calls == calls


def test_download_flow(capsys):
    check(capsys, Fakes(), ["download", "x_a01"], 0, ["state downloading", "state preparing", "done ready to play"], ["download x_a01", "prepare x_a01"])


def test_unknown_name_is_refused_before_any_download(capsys):
    check(capsys, Fakes(in_catalog=False), ["download", "../evil"], 1, ["error ../evil is not in the catalog (sync it first?)"], [])


def test_download_failure_and_missing_files(capsys):
    check(capsys, Fakes(download_error="offline"), ["download", "x_a01"], 1, ["state downloading", "error ConnectionError: offline"], ["download x_a01"])
    out = Fakes(appears=False)
    check(capsys, out, ["download", "x_a01"], 1, ["state downloading", "error RuntimeError: the download finished but no asset files appeared under data/"], ["download x_a01"])


def test_prepare_failure_is_reported_as_not_playable(capsys):
    check(capsys, Fakes(prepare_error="only Z-up stages are supported"), ["download", "x_a01"], 1,
          ["state downloading", "state preparing", "error downloaded, but not playable: only Z-up stages are supported"], ["download x_a01", "prepare x_a01"])


def test_sync_and_usage(capsys):
    Fakes().install()
    assert library_cli.main(["sync"]) == 0
    assert lines_of(capsys.readouterr().out) == ["state syncing", "done 7 assets in the catalog"]
    assert library_cli.main(["nonsense"]) == 2


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
