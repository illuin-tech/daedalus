"""Single-world generation (`generation.use_single_env_state`) and the trace names it relies on.

With one world, every session shares the same sandbox id, so anything keyed by it alone
collides: the solver traces used to be `<world>_attempt<n>.json` and each session overwrote
the previous one's. Offline: AppWorld's task list and the session's agents are faked.
"""

from __future__ import annotations

import sys
import types

import pytest

from daedalus.core.config import ExperimentConfig, config_from_dict
from daedalus.core.generation import pipeline

_WORLDS = ["82e2fac_1", "82e2fac_2", "29caf6f_1"]


@pytest.fixture
def appworld_backend(monkeypatch):
    fake = types.ModuleType("appworld.task")
    fake.load_task_ids = lambda dataset: list(_WORLDS)
    monkeypatch.setitem(sys.modules, "appworld", types.ModuleType("appworld"))
    monkeypatch.setitem(sys.modules, "appworld.task", fake)
    from daedalus.benchmarks.appworld.backend import AppWorldGenerationBackend

    return AppWorldGenerationBackend()


def _cfg(single: bool, world: str = "") -> ExperimentConfig:
    return config_from_dict({
        "benchmark": "appworld", "experiment_name": "x",
        "generation": {"use_single_env_state": single, "single_env_state_id": world},
    })


def test_default_rotates_through_every_world(appworld_backend):
    assert appworld_backend.session_contexts(_cfg(False)) == _WORLDS


def test_single_world_pins_sessions_and_survey_to_the_first_world(appworld_backend):
    cfg = _cfg(True)
    assert appworld_backend.session_contexts(cfg) == ["82e2fac_1"]
    assert appworld_backend.survey_contexts(cfg) == ["82e2fac_1"]


def test_single_env_state_id_picks_another_world(appworld_backend):
    cfg = _cfg(True, "29caf6f_1")
    assert appworld_backend.session_contexts(cfg) == ["29caf6f_1"]
    assert appworld_backend.survey_contexts(cfg) == ["29caf6f_1"]


@pytest.mark.parametrize("single,world", [(True, "nope_1"), (False, "29caf6f_1")])
def test_single_env_state_id_rejects_unknown_world_or_missing_flag(appworld_backend, single, world):
    with pytest.raises(ValueError):
        appworld_backend.session_contexts(_cfg(single, world))


# ── trace names carry the session ────────────────────────────────────────────


class _Explorer:
    def explore(self, ctx, **_):
        return {"task": "do it", "success_conditions": []}, []

    def refine(self, ctx, **_):
        return {"task": "do it, harder", "success_conditions": []}, []


class _Backend:
    def __init__(self):
        self.prefixes: list[str] = []

    def validate_spec(self, ctx, spec):
        return True, ""

    def excluded_used(self, spec, cfg):
        return []

    def spec_path(self, spec):
        return [spec["task"]]

    def spec_task_text(self, spec):
        return spec["task"]

    def solve(self, ctx, spec, cfg, extraction_llm, judge_llm, trace_prefix, runner):
        self.prefixes.append(trace_prefix)
        # First attempt too easy, the refinement banks: one refinement round.
        if len(self.prefixes) == 1:
            return {"final_outcome": "success"}
        return {"final_outcome": "success", "final_memory": "h"}


@pytest.mark.parametrize("session", [0, 7])
def test_every_solve_in_a_session_is_prefixed_with_that_session(tmp_path, session):
    backend = _Backend()
    out = pipeline._run_one_session(
        ExperimentConfig(), backend, _Explorer(), None, None, "82e2fac_1", session,
        prior_tasks=[], guidelines=[], solver_trace_dir=tmp_path, pfx="",
    )
    assert out["result"] == "banked"
    assert backend.prefixes == [f"s{session}_", f"s{session}_r1_"]
    assert out["record"]["solver_traces"].endswith(f"82e2fac_1_s{session}_*attempt*.json")


def test_unreadable_coverage_path_stops_the_run(tmp_path):
    """Running on without the configured survey would silently be the no-survey ablation."""
    cfg = _cfg(True)
    cfg.generation.coverage_tags_path = str(tmp_path / "missing.txt")
    with pytest.raises(SystemExit, match="could not read"):
        pipeline._resolve_coverage_goal(cfg, tmp_path)


# ── a broken worker stops instead of draining the session counter ───────────


def test_worker_stops_after_errors_in_a_row(tmp_path, monkeypatch):
    """A failure can leave the worker process broken (AppWorld's frozen clock): every later
    session then fails in seconds. The worker must stop, not burn every remaining index."""
    import types as _types

    class _Acc:
        def client(self, *a, **k):
            return _types.SimpleNamespace(scope=None)

        def scope(self, *a, **k):
            return None

        def tally_snapshot(self):
            return {}

    class _B:
        def configure_worker(self, cfg, name):
            pass

        def make_explorer(self, cfg, acc):
            return _types.SimpleNamespace(llm=_types.SimpleNamespace(scope=None))

        def session_contexts(self, cfg):
            return ["82e2fac_1"]

        def tags_for_context(self, cfg, ctx, tags):
            return tags

    def _broken(*a, **k):
        raise IndexError("pop from empty list")

    monkeypatch.setattr(pipeline, "get_generation_backend", lambda cfg: _B())
    monkeypatch.setattr(pipeline.CostAccounting, "for_worker", staticmethod(lambda cfg: _Acc()))
    monkeypatch.setattr(pipeline, "_run_one_session", _broken)
    paths = {k: str(tmp_path / v) for k, v in
             {"tasks": "tasks.json", "pool": "pool.json", "sessions": "sessions",
              "lock": "tasks.lock"}.items()}
    pipeline._write_bank(tmp_path / "tasks.json", pipeline._read_bank(tmp_path / "tasks.json"))

    pipeline._explorer_worker(0, _cfg(True).to_dict(), "x_w0", paths, 90, multi=True)

    errors = sorted((tmp_path / "sessions").glob("session_*.json"))
    assert len(errors) == pipeline._MAX_SESSION_ERRORS_IN_A_ROW
    assert pipeline._read_bank(tmp_path / "tasks.json")["next_session"] == 2


def test_tasks_sharing_a_tool_path_can_both_be_banked(tmp_path, appworld_backend, monkeypatch):
    cfg = _cfg(True)
    tasks = tmp_path / "tasks.json"
    pool = tmp_path / "pool.json"
    requests = ["Find jazz albums", "Find blues albums"]

    def solve(ctx, spec, *args):
        return {"final_outcome": "success", "final_memory": spec["task"]}

    monkeypatch.setattr(appworld_backend, "solve", solve)
    explorer = _Explorer()
    for i, request in enumerate(requests):
        spec = {"task": request, "expected_path": ["spotify.login", "spotify.search"]}
        monkeypatch.setattr(explorer, "explore", lambda ctx, spec=spec, **kw: (spec, []))
        bundle = pipeline._run_one_session(
            cfg,
            appworld_backend,
            explorer,
            None,
            None,
            _WORLDS[0],
            i,
            requests[:i],
            [],
            tmp_path,
            "",
        )
        pipeline._merge_bank(
            tasks, pool, tmp_path / "bank.lock", cfg, appworld_backend, _WORLDS[0], bundle, None
        )

    assert [t["task"] for t in pipeline._read_bank(tasks)["tasks"]] == requests
    assert pipeline.MemoryPool.load(pool).texts() == requests
