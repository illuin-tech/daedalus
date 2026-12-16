"""`generation.hide_active_task`: the borrowed world's own task stays out of
`apis.supervisor.show_active_task`. Offline: AppWorld's supervisor Task model is faked."""

from __future__ import annotations

import sys
import types

import pytest

from daedalus.benchmarks.appworld.active_task import set_active_task


class _Task:
    rows: list["_Task"] = []

    def __init__(self, instruction: str):
        self.instruction = instruction

    @classmethod
    def all(cls):
        return list(cls.rows)

    def save(self):
        pass

    def delete(self):
        _Task.rows.remove(self)


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    _Task.rows = [_Task("the world's train task")]
    models = types.ModuleType("appworld.apps.supervisor.models")
    models.Task = _Task
    monkeypatch.setitem(sys.modules, "appworld.apps.supervisor.models", models)


def test_none_removes_the_active_task():
    set_active_task(None)
    assert _Task.all() == []


def test_a_string_replaces_the_instruction():
    set_active_task("the generated task")
    assert [t.instruction for t in _Task.all()] == ["the generated task"]
