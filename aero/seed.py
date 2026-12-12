"""Load fictional demo records only into an empty library."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from evaluation.corpus import build

from .lab import Lab


def main():
    load_dotenv()
    root = Path(os.getenv("AERO_ROOT", ".aero/demo"))
    lab = Lab(root)
    try:
        if lab.documents():
            print("Library already populated. Skipping demo seed.")
            return
        with TemporaryDirectory() as directory:
            build(Path(directory))
            for file in sorted(Path(directory).iterdir()):
                event = lab.ingest(file, source="synthetic")
                if event.error:
                    raise RuntimeError(event.error)
                print(event.stage, file.name)
    finally:
        lab.close()


if __name__ == "__main__":
    main()
