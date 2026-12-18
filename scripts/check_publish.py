"""Conservative allowlist for the first GitHub code-only upload."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT = {"README.md", "AGENTS.md", "CHANGELOG.md", "pyproject.toml", ".gitignore", ".gitattributes", ".env.example"}
ALLOWED_DIRS = {"src", "tests", "scripts", "docs", "schemas"}
ALLOWED_SUFFIX = {".py", ".md", ".html", ".json", ".ps1", ".mjs"}
PATTERNS = [re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
            re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
            re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
            re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
            re.compile(r"[A-Za-z]:[\\/](?:Users|순천대)[^\s\"']*", re.I),
            re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")]


def check():
    result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                            cwd=ROOT, check=True, capture_output=True)
    files = sorted(set(result.stdout.decode("utf-8").split("\0")) - {""})
    issues = []
    for name in files:
        p = Path(name)
        allowed = name in ALLOWED_ROOT or name in {"config/project.json", "config/train.example.json", "config/age.example.json"} or (
            p.parts[0] in ALLOWED_DIRS and p.suffix in ALLOWED_SUFFIX)
        if not allowed:
            issues.append(f"not in publish allowlist: {name}")
            continue
        path = ROOT / p
        if path.is_symlink() or path.stat().st_size > 1024 * 1024:
            issues.append(f"symlink or file larger than 1 MiB: {name}")
            continue
        payloads = [path.read_text(encoding="utf-8")]
        # Inspect index contents as well as working files; staged secrets can differ.
        indexed = subprocess.run(["git", "show", f":{name}"], cwd=ROOT, capture_output=True)
        if indexed.returncode == 0:
            payloads.append(indexed.stdout.decode("utf-8"))
        if any(pattern.search(text) for text in payloads for pattern in PATTERNS):
            issues.append(f"possible secret, personal email, or local private path: {name}")
    for issue in issues:
        print(issue, file=sys.stderr)
    print(f"Reviewed {len(files)} code/config/document files; {len(issues)} blocking issues.")
    print("This check does not inspect Git history or prove that all sensitive data was removed.")
    return bool(issues)


if __name__ == "__main__":
    raise SystemExit(check())
