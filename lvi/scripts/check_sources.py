"""Validate all recorded upstream comparisons and reject accidental private files."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
config = json.loads((root/"config.lock.json").read_text())
current = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in (root/"config").rglob("*") if p.is_file()}
if current != config:
    raise SystemExit("Unexpected change to the public synthetic configuration")
matrix = json.loads((root/"docs/upstream.json").read_text())["files"]
for name, item in matrix.items():
    path = root/name
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if item["status"] not in {"identical", "modified"}:
        raise SystemExit("Unknown upstream comparison status: "+name)
    if item["status"] == "modified" and not re.search(rb"\b20\d{2}-\d{2}-\d{2}\b", data):
        raise SystemExit("Missing modification date: "+name)
    if digest != item["local"] or (digest == item["upstream"]) != (item["status"] == "identical"):
        raise SystemExit("Update the source comparison: "+name)
print(f"Checked {len(matrix)} upstream records", flush=True)
subprocess.run([sys.executable, "-B", str(root/"scripts/release_check.py")], check=True)
