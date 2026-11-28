"""List registered mjlab tasks (OP3 tasks from src/tasks plus mjlab's built-ins).

  python scripts/list_envs.py
  python scripts/list_envs.py --keyword OP3
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tyro  # noqa: E402
from prettytable import PrettyTable  # noqa: E402

import mjlab  # noqa: E402
import mjlab.tasks  # noqa: E402, F401
import src.tasks  # noqa: E402, F401
from mjlab.tasks.registry import list_tasks  # noqa: E402


def list_environments(keyword: str | None = None) -> int:
  """List all registered environments, optionally filtered by a keyword."""
  table = PrettyTable(["#", "Task ID"])
  table.title = "Available Environments"
  table.align["Task ID"] = "l"
  tasks = [t for t in list_tasks() if not keyword or keyword.lower() in t.lower()]
  for i, t in enumerate(tasks, 1):
    table.add_row([i, t])
  print(table)
  if not tasks:
    print(f"[INFO] No tasks matched keyword '{keyword}'")
  return len(tasks)


def main():
  return tyro.cli(list_environments, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
  main()
