"""Claude Code PostToolUse hook: ruff-fix and format a Python file Claude just edited.

Runs through uv, so it needs nothing beyond the project's dev group. Problems
ruff cannot fix are sent back to Claude (exit code 2) so it can fix them.
"""

import json
import subprocess
import sys
from pathlib import Path


def ruff(*args: str) -> subprocess.CompletedProcess[str]:
    # --force-exclude keeps excluded paths (the template's participants/) untouched.
    return subprocess.run(["ruff", *args, "--force-exclude", file], capture_output=True, text=True)


payload = json.load(sys.stdin)
file = payload.get("tool_input", {}).get("file_path", "")
if not file.endswith(".py") or not Path(file).is_file():
    sys.exit(0)

ruff("check", "--fix", "--quiet")
ruff("format", "--quiet")
remaining = ruff("check", "--quiet", "--output-format=concise")
if remaining.returncode != 0:
    print(f"ruff found problems it could not fix in {file}:\n{remaining.stdout}", file=sys.stderr)
    sys.exit(2)
