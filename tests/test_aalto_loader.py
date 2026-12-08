from pathlib import Path

import numpy as np
import pytest


def _make_tsv(rows: list[dict]) -> str:
    header = (
        "PARTICIPANT_ID\tTEST_SECTION_ID\tSENTENCE\tUSER_INPUT\t"
        "KEYSTROKE_ID\tPRESS_TIME\tRELEASE_TIME\tLETTER\tKEYCODE\n"
    )
    body = "\n".join(
        "\t".join(str(r[k]) for k in [
            "PARTICIPANT_ID", "TEST_SECTION_ID", "SENTENCE", "USER_INPUT",
            "KEYSTROKE_ID", "PRESS_TIME", "RELEASE_TIME", "LETTER", "KEYCODE",
        ])
        for r in rows
    )
    return header + body + "\n"


def test_load_user_file_extracts_features(tmp_path: Path):
    from src.data.aalto_loader import load_user_file

    rows = [
        # test_section 1: "ab"
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="ab", USER_INPUT="ab",
             KEYSTROKE_ID=1, PRESS_TIME=100, RELEASE_TIME=180, LETTER="a", KEYCODE=65),
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="ab", USER_INPUT="ab",
             KEYSTROKE_ID=2, PRESS_TIME=300, RELEASE_TIME=400, LETTER="b", KEYCODE=66),
        # test_section 2: "c"
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=2, SENTENCE="c", USER_INPUT="c",
             KEYSTROKE_ID=1, PRESS_TIME=1000, RELEASE_TIME=1090, LETTER="c", KEYCODE=67),
    ]
    path = tmp_path / "1.txt"
    path.write_text(_make_tsv(rows))

    sections = load_user_file(path)

    assert len(sections) == 2
    assert sections[0].shape == (2, 5)
    assert sections[1].shape == (1, 5)

    # First event of section 1: a, hold=80ms, inter/press/release=0 (no prev)
    a = sections[0][0]
    assert a[0] == pytest.approx(0.080)   # hold seconds
    assert a[1] == 0.0
    assert a[2] == 0.0
    assert a[3] == 0.0
    assert a[4] == pytest.approx((ord("a") - 32) / 94)

    # Second event: b, hold=100ms, inter = press_b - release_a = 300 - 180 = 120ms
    b = sections[0][1]
    assert b[0] == pytest.approx(0.100)
    assert b[1] == pytest.approx(0.120)
    assert b[2] == pytest.approx(0.200)   # press_b - press_a = 200ms
    assert b[3] == pytest.approx(b[0] + b[1])  # UU = H + UD


def test_load_user_file_skips_non_printable_letters(tmp_path: Path):
    from src.data.aalto_loader import load_user_file

    rows = [
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="a", USER_INPUT="a",
             KEYSTROKE_ID=1, PRESS_TIME=100, RELEASE_TIME=200, LETTER="a", KEYCODE=65),
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="a", USER_INPUT="a",
             KEYSTROKE_ID=2, PRESS_TIME=210, RELEASE_TIME=215, LETTER="SHIFT", KEYCODE=16),
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="a", USER_INPUT="a",
             KEYSTROKE_ID=3, PRESS_TIME=300, RELEASE_TIME=400, LETTER="b", KEYCODE=66),
    ]
    path = tmp_path / "1.txt"
    path.write_text(_make_tsv(rows))

    sections = load_user_file(path)

    assert len(sections) == 1
    assert sections[0].shape == (2, 5)


def test_load_user_file_drops_negative_or_zero_durations(tmp_path: Path):
    """Aalto data has occasional clock glitches where release < press."""
    from src.data.aalto_loader import load_user_file

    rows = [
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="a", USER_INPUT="a",
             KEYSTROKE_ID=1, PRESS_TIME=100, RELEASE_TIME=180, LETTER="a", KEYCODE=65),
        dict(PARTICIPANT_ID=1, TEST_SECTION_ID=1, SENTENCE="a", USER_INPUT="a",
             KEYSTROKE_ID=2, PRESS_TIME=300, RELEASE_TIME=290, LETTER="b", KEYCODE=66),
    ]
    path = tmp_path / "1.txt"
    path.write_text(_make_tsv(rows))

    sections = load_user_file(path)

    # The glitched 'b' is dropped, leaving only 'a'
    assert len(sections) == 1
    assert sections[0].shape == (1, 5)


def test_load_aalto_subsamples_users(tmp_path: Path):
    from src.data.aalto_loader import load_aalto

    files_dir = tmp_path / "files"
    files_dir.mkdir()
    for uid in range(1, 6):
        rows = [
            dict(PARTICIPANT_ID=uid, TEST_SECTION_ID=1, SENTENCE="a", USER_INPUT="a",
                 KEYSTROKE_ID=1, PRESS_TIME=100, RELEASE_TIME=200,
                 LETTER="a", KEYCODE=65),
        ]
        (files_dir / f"{uid}.txt").write_text(_make_tsv(rows))

    sessions = load_aalto(files_dir, max_users=3, seed=0)

    assert len(sessions) == 3
    for uid, sects in sessions.items():
        assert isinstance(uid, str)
        assert len(sects) >= 1
