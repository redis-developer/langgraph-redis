"""Pending writes saved in a different order than LangGraph applies them in."""

from typing import Any

# (task_id, task_path, values). The task ids sort opposite to the paths, two tasks
# share a path, and one task has enough writes that comparing idx as a string would
# put 10 before 2.
TASKS = [
    ("task-a", "~__pregel_pull, b", ["b"]),
    ("task-b", "~__pregel_pull, a", [f"a{i}" for i in range(12)]),
    ("task-d", "", ["d0", "d1"]),
    ("task-c", "", ["c0", "c1"]),
]
# Ordered by (task_path, task_id, idx)
ORDERED = ["c0", "c1", "d0", "d1", *(f"a{i}" for i in range(12)), "b"]


def written_values(checkpoint_tuple: Any) -> list[Any]:
    return [value for _, _, value in checkpoint_tuple.pending_writes]
