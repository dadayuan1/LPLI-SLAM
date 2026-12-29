"""Conservative inventory of a source tree. Never prints a suspected secret."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
EXT = set('.c .cc .cpp .h .hpp .py .sh .md .txt .xml .yaml .json .msg .srv'.split())
RULES = {
    'personal or mounted path': r'/(?:home|Users|media|mnt|root|run/user)/|[A-Za-z]:[\\/]Users[\\/]',
    'private LAN address': r'\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b',
    'credential pattern': r'-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY|\b(?:gh[pousr]_|github_pat_|sk-)[\w-]{20,}|AKIA[A-Z0-9]{16}|://[^/\s:]+:[^/\s]+@',
    'secret assignment': r"""\b(?:password|passwd|api[_-]?key|access[_-]?token|client[_-]?secret)\b['"]?\s*[:=]\s*['"]?[^\s'"]{4,}""",
}
issues = []
if (ROOT/"src/fast_lio/mapping_tree").exists():
    issues.append(("src/fast_lio/mapping_tree", "assembled dependency"))
for name in json.loads((ROOT/"sources.lock.json").read_text()):
    if (ROOT/name).exists():
        issues.append((name,"dependency belongs in a private build"))
for site in ("lab","uzh","oxford","indoor02"):
    profile = ROOT/"config"/"sensors"/(site+".json")
    cfg = json.loads(profile.read_text())["calibration"]
    if not cfg.get("example_only") or cfg.get("dataset") != "synthetic":
        issues.append((profile.name,"private calibration"))
files = size = 0
for path in sorted(ROOT.rglob('*')):
    rel = path.relative_to(ROOT)
    if rel.parts[0]=='.git':
        continue
    if path.is_symlink():
        issues.append((rel,'link'))
        continue
    if path.is_dir():
        continue
    if not path.is_file() or (path.suffix not in EXT and str(rel) not in (
            'loop/adapters/ikd/exact_five.inc',
            'loop/ruff.toml') and path.name not in ('LICENSE','.gitignore')):
        issues.append((rel,'unexpected file'))
        continue
    if path.stat().st_size>1024**2 or path.name.lower().startswith(('orbvoc.','.env')):
        issues.append((rel,'asset or oversized'))
        continue
    files += 1
    size += path.stat().st_size
    blob = path.read_bytes()
    if b'\0' in blob:
        issues.append((rel,'binary'))
        continue
    text = blob.decode('utf-8',errors='replace')
    for rule,pattern in RULES.items():
        match = re.search(pattern,text,re.I)
        if match:
            issues.append((rel,rule+' line '+str(text.count('\n',0,match.start())+1)))
for rel,reason in issues:
    print(rel,reason)
print(f'{files} files, {size} bytes, {len(issues)} findings')
sys.exit(bool(issues))
