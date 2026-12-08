"""Download and verify CMU Keystroke dataset."""
from src.data.cmu_loader import download_cmu_dataset, parse_cmu_sessions

if __name__ == "__main__":
    csv_path = download_cmu_dataset()
    sessions = parse_cmu_sessions(csv_path)
    print(f"Downloaded to: {csv_path}")
    print(f"Subjects: {len(sessions)}")
    for subj, sess_list in list(sessions.items())[:3]:
        print(f"  {subj}: {len(sess_list)} sessions, shape={sess_list[0].shape}")
