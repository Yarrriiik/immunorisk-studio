"""Regression checks for the local web launcher."""
import hashlib
import json

import pytest

from run_web import check_frontend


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
