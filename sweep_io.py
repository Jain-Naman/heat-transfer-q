# ===============================================================================================
# sweep_io.py -- command-line parsing and CSV recording shared by the run_*.py sweep scripts.
# ===============================================================================================

import csv
import os


def parse_mesh(text):
    """'16x32' -> (16, 32)."""
    n_theta, n_phi = text.lower().split("x")
    return int(n_theta), int(n_phi)


def parse_shots(text):
    """'exact' or 'none' -> None (exact probabilities), otherwise an integer number of shots."""
    return None if text.lower() in ("none", "exact") else int(text)


def append_row(path, row):
    """Append one dict as a CSV row; write the header if the file is new, refuse a column mismatch."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    if not new_file:
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if header != list(row):
            raise ValueError(f"{path} has different columns; use a new --out file")
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def print_row(row):
    print(", ".join(f"{k}={v:.8g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
          flush=True)
