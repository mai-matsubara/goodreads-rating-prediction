import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_page_numbers_match_the_results():
    build = runpy.run_path(str(ROOT / "scripts/make_space_data.py"))["build"]
    text = (ROOT / "space/data.js").read_text()
    assert json.loads(text.removeprefix("window.DATA = ").rstrip().rstrip(";")) == build()
