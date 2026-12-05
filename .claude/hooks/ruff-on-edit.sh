#!/bin/sh
# PostToolUse hook: lint-fix and format a Python file Claude just edited.
# Never blocks the edit; remaining lint problems surface in CI.
file=$(jq -r '.tool_input.file_path // empty')
case "$file" in
  *.py) ;;
  *) exit 0 ;;
esac
[ -f "$file" ] || exit 0
cd "$CLAUDE_PROJECT_DIR" || exit 0
# --force-exclude keeps the template's participants/ untouched.
uv run --quiet ruff check --fix --force-exclude --quiet "$file" >/dev/null 2>&1
uv run --quiet ruff format --force-exclude --quiet "$file" >/dev/null 2>&1
exit 0
