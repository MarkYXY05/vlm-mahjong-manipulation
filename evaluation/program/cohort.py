"""Enrollment for the two pure-VLM cohorts, kept outside the operator context."""
import csv
from pathlib import Path


SUFFIXES = {
    "validation": ("003-b", "006-a", "010-b", "013-a", "018-a", "023-b", "026-b", "032-a", "034-a"),
    "test": ("004-b", "005-b", "007-a", "009-a", "010-a", "013-b", "014-a", "020-a", "023-b",
             "024-a", "025-b", "026-a", "029-b", "032-b", "034-a"),
}


def case_ids(split):
    return tuple(f"org1-{split}-{suffix}" for suffix in SUFFIXES[split])


def check_enrollment(rows, split):
    if tuple(row["case_id"] for row in rows) != case_ids(split):
        raise ValueError(f"Unexpected {split} work orders")
    for row in rows:
        family = row["case_id"].rsplit("-", 1)[0]
        if (row["family_group"] != family or row["split"] != split or row["end_condition"] != "insert_withdraw"
                or row["reset"] != f"evaluation/fixtures/{split}/{family}/reset.npz"):
            raise ValueError(f"Unexpected enrollment for {row['case_id']}")


def read_locked(path, split):
    with Path(path).open() as file:
        rows = list(csv.DictReader(file))
    check_enrollment(rows, split)
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SUFFIXES)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    for row in read_locked(args.manifest, args.split):
        print(row["family_group"])
