"""Regression checks for the local web launcher."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from run_web import check_examples, check_frontend


def write_bundle(dist):
    hashes = {}
    for filename in ("index.html", "main.js", "main.css"):
        (dist / filename).write_bytes(b"bundle")
        hashes[filename] = hashlib.sha256(b"bundle").hexdigest()
    (dist / "bundle.json").write_text(json.dumps(hashes))



def test_frontend_fingerprint_detects_changes_regardless_of_mtime(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    with pytest.raises(ValueError, match="не собран"):
        check_frontend(tmp_path)
    (dist / "index.html").write_text("bundle")
    with pytest.raises(ValueError, match="версию"):
        check_frontend(tmp_path)
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "Forms.tsx"
    source.write_bytes(b"first")
    hashes = {"src/Forms.tsx": hashlib.sha256(b"first").hexdigest()}
    (dist / "sources.json").write_text(json.dumps(hashes))
    write_bundle(dist)
    check_frontend(tmp_path)
    source.write_bytes(b"other")
    with pytest.raises(ValueError, match="исходным"):
        check_frontend(tmp_path)
    source.write_bytes(b"first")
    (tmp_path / "src" / "extra.ts").write_text("extra")
    with pytest.raises(ValueError, match="исходным"):
        check_frontend(tmp_path)
    source.unlink()
    with pytest.raises(ValueError, match="исходным"):
        check_frontend(tmp_path)

@pytest.mark.parametrize("filename", ["main.js", "main.css", "font.ttf", "index.html"])
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_check_frontend_checks_deployed_bytes(tmp_path, filename, damage):
    dist = tmp_path / "dist"
    dist.mkdir()
    write_bundle(dist)
    (tmp_path / "public").mkdir()
    (tmp_path / "public/font.ttf").write_bytes(b"font")
    (dist / "font.ttf").write_bytes(b"font")
    hashes = {"public/font.ttf": hashlib.sha256(b"font").hexdigest()}
    (dist / "sources.json").write_text(json.dumps(hashes))
    check_frontend(tmp_path)
    if damage == "missing":
        (dist / filename).unlink()
    else:
        (dist / filename).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match=filename):
        check_frontend(tmp_path)


@pytest.mark.parametrize("variant", ["minimal", "extended"])
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_check_examples_identifies_missing_or_modified_file(tmp_path, variant, damage):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "artifacts/sepsis", tmp_path / "artifacts/sepsis")
    shutil.copytree(root / "demo_cases", tmp_path / "demo_cases")
    filename = f"sepsis_{variant}.json"
    path = tmp_path / "demo_cases" / filename
    if damage == "missing":
        path.unlink()
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["Возраст"] = 123
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=filename):
        check_examples(tmp_path, "sepsis")
