import pytest

from douyin_style_profiler import __version__
from douyin_style_profiler.cli import main


def test_cli_version_prints_package_version(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["douyin-style-profiler", "--version"])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 0
    assert f"douyin-style-profiler {__version__}" in capsys.readouterr().out


def test_cli_verify_run_can_allow_quality_review(monkeypatch, capsys):
    captured = {}

    def fake_verify(path, *, require_quality_pass):
        captured["path"] = path
        captured["require_quality_pass"] = require_quality_pass
        return {"passed": True}

    monkeypatch.setattr("douyin_style_profiler.cli.verify_run_manifest", fake_verify)
    monkeypatch.setattr(
        "sys.argv",
        [
            "douyin-style-profiler",
            "verify-run",
            "--manifest",
            "custom/run_manifest.json",
            "--allow-quality-review",
        ],
    )

    main()

    assert captured == {
        "path": "custom/run_manifest.json",
        "require_quality_pass": False,
    }
    assert '"passed": true' in capsys.readouterr().out
