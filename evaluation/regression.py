"""Fail CI on missing cases, invalid answers or new synthetic benchmark failures."""

import argparse
import json
from pathlib import Path

from .cases import CASES

MODES = ("E7", "E8")
# The reviewed 23/26 baseline permits only these three abstentions, never wrong answers.
KNOWN_ABSTENTIONS = {"Q05", "Q06", "Q18"}


def check(rows):
    expected = {
        (mode, f"Q{number:02}"): (question, reference, bool(sources))
        for mode in MODES
        for number, (_, question, reference, sources) in enumerate(CASES, 1)
    }
    problems = []
    for row in rows:
        key = row["mode"], row["id"]
        label = "/".join(key)
        if key not in expected:
            problems.append(f"{label} unexpected or duplicate case")
            continue
        case = expected.pop(key)
        if (
            row["provider"] != "local"
            or (row["question"], row["reference"], row["answerable"]) != case
        ):
            problems.append(f"{label} mismatched case or provider")
            continue
        status = row["status"]
        if row["success"] is False and row["id"] in KNOWN_ABSTENTIONS and status == "abstained":
            continue
        if row["success"] is not True or status != (
            "answered" if row["answerable"] else "abstained"
        ):
            problems.append(f"{label} regression ({status})")
    problems.extend(f"{mode}/{case_id} missing" for mode, case_id in expected)
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    args = parser.parse_args()
    with args.queries.open(encoding="utf-8") as stream:
        problems = check(json.loads(line) for line in stream)
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Verified {len(CASES)} local cases per mode for {', '.join(MODES)}.")


if __name__ == "__main__":
    main()
