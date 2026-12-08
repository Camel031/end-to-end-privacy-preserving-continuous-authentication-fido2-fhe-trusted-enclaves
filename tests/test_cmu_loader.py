import pytest
from pathlib import Path


def test_download_cmu_dataset(tmp_path: Path):
    from src.data.cmu_loader import download_cmu_dataset

    csv_path = download_cmu_dataset(cache_dir=tmp_path)
    assert csv_path.exists()
    assert csv_path.suffix == ".csv"
    assert csv_path.stat().st_size > 1_000_000  # >1MB


def test_parse_cmu_sessions(tmp_path: Path):
    from src.data.cmu_loader import download_cmu_dataset, parse_cmu_sessions

    csv_path = download_cmu_dataset(cache_dir=tmp_path)
    sessions = parse_cmu_sessions(csv_path)

    # sessions is dict: {subject_id: list of session arrays}
    assert isinstance(sessions, dict)
    assert len(sessions) == 51  # 51 subjects
    first_subject = list(sessions.keys())[0]
    assert len(sessions[first_subject]) >= 50  # at least 50 sessions per subject

    # Each session: array of shape (num_keystrokes, 5)
    session = sessions[first_subject][0]
    assert session.shape[1] == 5  # 5 features per keystroke
    assert session.shape[0] == 11  # 11 key events (.tie5Roanl + Return)


def test_parse_cmu_feature_names():
    from src.data.cmu_loader import CMU_FEATURE_NAMES

    assert CMU_FEATURE_NAMES == [
        "hold_latency",
        "inter_key_latency",
        "press_latency",
        "release_latency",
        "ascii_normalized",
    ]
