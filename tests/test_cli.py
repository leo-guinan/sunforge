import json
from pathlib import Path

from sunforge.cli import main


def test_cli_build_writes_static_sun_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("SUNFORGE_DISABLE_UMAP", "1")
    source = Path(__file__).parents[1] / "examples" / "plus3happiness.jsonl"
    out = tmp_path / "sun"

    main(["build", str(source), "--user", "@Plus3Happiness", "--out", str(out), "--max-planets", "2"])

    manifest = json.loads((out / "sun.json").read_text())
    assert (out / "index.html").exists()
    html = (out / "index.html").read_text()
    assert "Safe Sun Viewer" in html
    assert "visible spectrum instrument" in html
    assert (out / "README.md").exists()
    assert manifest["sun"]["display_name"] == "Plus3Happiness"
    assert manifest["planets"]
