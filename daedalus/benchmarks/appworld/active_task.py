"""The world's own task, as `apis.supervisor.show_active_task` reports it.

Every AppWorld world stores its benchmark instruction in the supervisor's `tasks` table, so
an agent playing in a borrowed train world can read that train task with one API call.
Generation sets `generation.hide_active_task` to stop this: the explorer and the survey find
no active task, and the solver finds the generated task it was given.
"""

from __future__ import annotations


def set_active_task(instruction: str | None) -> None:
    """Replace the open world's active task with `instruction`, or remove it if None.

    Edits the in-process database, so call it inside `with AppWorld(...)`."""
    from appworld.apps.supervisor.models import Task

    for task in Task.all():
        if instruction is None:
            task.delete()
        else:
            task.instruction = instruction
            task.save()
