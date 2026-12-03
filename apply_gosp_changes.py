"""Apply the explicit V30 overlay deletion list, preserving data and Git history."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'CHANGESET_MANIFEST.json').read_text())
if 'version = "30.0.0"' not in (ROOT/'pyproject.toml').read_text() or 'optimal_log_margins' not in (ROOT/'watermark_pipeline/revision/proposal.py').read_text():
    raise SystemExit('Overlay all GOSP changed files first.')
for rel in manifest['removed']:
    p=ROOT/rel
    if ROOT not in p.resolve().parents or p.is_symlink(): raise SystemExit('Unsafe deletion path: '+rel)
    if p.is_file(): p.unlink(); print('Removed:',rel)
    for parent in p.parents:
        if parent==ROOT: break
        try: parent.rmdir()
        except OSError: break
print('GOSP overlay applied. Use a fresh results directory; commit additions and deletions together.')
