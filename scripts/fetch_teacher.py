"""Download the teacher snapshot at the fixed protocol revision or verify its cached copy."""
import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from protocol import TEACHER_REPO, TEACHER_REVISION
from provenance import tracked


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()

    with tracked("fetch_teacher", sys.argv[1:]):
        path = Path(snapshot_download(TEACHER_REPO, revision=TEACHER_REVISION))
        files = [p for p in path.rglob("*") if p.is_file()]
        total = sum(p.resolve().stat().st_size for p in files)  # Snapshot files are links into blobs/.
        print(f"{TEACHER_REPO}@{TEACHER_REVISION}")
        print(f"snapshot: {path}")
        print(f"files: {len(files)}  bytes: {total}")


if __name__ == "__main__":
    main()
