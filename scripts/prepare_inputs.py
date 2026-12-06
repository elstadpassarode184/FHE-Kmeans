"""Convert one author-supplied original dataset to the format read by the application."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

def convert(name, source):
    rows = [row for row in csv.reader(io.StringIO(source)) if row]
    if name == "twodiamonds":
        if rows[0] != ["Class", "X1", "X2"]:
            raise ValueError("Expected the fixed TwoDiamonds CSV with Class, X1 and X2.")
        points = [(int(label), float(x), float(y)) for label, x, y in rows[1:]]
        dimensions = list(zip(*[(x, y) for _, x, y in points]))
        diagonal = math.hypot(*(max(col) - min(col) for col in dimensions))
        archived_diagonal = 4.552812317677942
        if not math.isclose(diagonal, archived_diagonal, abs_tol=5e-15, rel_tol=0):
            raise ValueError("The input bounding box differs from the archived input.")
        return "".join(f"{x/archived_diagonal:.17g},{y/archived_diagonal:.17g},{label}\n"
                       for label, x, y in points).encode("ascii")
    output = []
    for row in rows:
        if name == "iris":
            features = row[:-1]
            label = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"].index(row[-1])
        elif name == "wine":
            features = [format(float(x), ".15g") for x in row[1:]]
            label = int(row[0]) - 1
        else:
            features = row[2:]
            label = {"M": 0, "B": 1}[row[1]]
        output.append(",".join([*features, str(label)]))
    return "\n".join(output).encode("ascii")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["iris", "wine", "breast_cancer", "twodiamonds"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    payload = convert(args.dataset, args.source.read_text(encoding="utf-8-sig"))
    index = Path(__file__).resolve().parents[1] / "data" / "formal_runs.csv"
    with index.open(encoding="utf-8", newline="") as stream:
        hashes = {r["input_sha256"] for r in csv.DictReader(stream) if r["dataset"] == args.dataset}
    digest = hashlib.sha256(payload).hexdigest()
    if hashes != {digest}:
        raise SystemExit(f"Input does not match the recorded {args.dataset} fingerprint: {digest}")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    output = args.output_directory / (args.dataset + "_label.csv")
    if output.exists() and output.read_bytes() != payload:
        raise SystemExit(f"An existing file has different contents: {output}")
    output.write_bytes(payload)
    print(digest, output)

if __name__ == "__main__":
    main()
