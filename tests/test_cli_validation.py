from nexus16.cli import main
from nexus16.validation import run_smoke_validation


def test_smoke_validation_runs(tmp_path):
    report = run_smoke_validation(tmp_path)

    assert report["profile"] == "smoke"
    assert report["orthogonal_error"] < 1e-4
    assert report["scan_error"] < 1e-4


def test_doctor_cli_runs(capsys):
    code = main(["doctor"])
    captured = capsys.readouterr()

    assert code == 0
    assert "gemini-2.5-flash-lite" in captured.out
