from pathlib import Path

import pytest


def test_download_aalto_extract_returns_files_dir(tmp_path: Path):
    """extract_aalto_zip points to the directory holding per-user TSVs."""
    from scripts.download_aalto import extract_aalto_zip

    zip_path = tmp_path / "Keystrokes.zip"
    out_dir = tmp_path / "aalto"
    # Create a fake zip with the expected internal layout
    import zipfile
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Keystrokes/files_ids.txt", "1\t1.txt\n2\t2.txt\n")
        zf.writestr(
            "Keystrokes/files/1.txt",
            "PARTICIPANT_ID\tTEST_SECTION_ID\tSENTENCE\tUSER_INPUT\t"
            "KEYSTROKE_ID\tPRESS_TIME\tRELEASE_TIME\tLETTER\tKEYCODE\n",
        )

    files_dir = extract_aalto_zip(zip_path, out_dir)

    assert files_dir == out_dir / "Keystrokes" / "files"
    assert (out_dir / "Keystrokes" / "files_ids.txt").exists()
    assert (files_dir / "1.txt").exists()


def test_download_aalto_skips_redownload_when_present(tmp_path: Path, monkeypatch):
    """If the zip already exists with non-zero size, do not re-download."""
    from scripts import download_aalto

    zip_path = tmp_path / "Keystrokes.zip"
    zip_path.write_bytes(b"\x00" * 1024)

    download_count = {"n": 0}

    def fake_download(url, out):
        download_count["n"] += 1
        out.write_bytes(b"\x00" * 1024)

    monkeypatch.setattr(download_aalto, "_download_with_progress", fake_download)
    download_aalto.fetch_aalto_zip(zip_path)

    assert download_count["n"] == 0
