import pytest

from douyin_style_profiler import __version__
from douyin_style_profiler.cli import main


def test_cli_version_prints_package_version(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["douyin-style-profiler", "--version"])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 0
    assert f"douyin-style-profiler {__version__}" in capsys.readouterr().out
