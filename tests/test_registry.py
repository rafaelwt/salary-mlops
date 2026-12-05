import pytest

from salary_model.registry import RankedRun, select_champion_and_challenger


def test_champion_is_best_run_and_challenger_is_runner_up():
    ranked_runs = [
        RankedRun(run_id="weak", score=0.70),
        RankedRun(run_id="best", score=0.80),
        RankedRun(run_id="second", score=0.79),
    ]

    champion, challenger = select_champion_and_challenger(ranked_runs)

    assert champion.run_id == "best"
    assert challenger.run_id == "second"


def test_selection_requires_two_runs_to_create_two_versions():
    with pytest.raises(ValueError, match="at least two runs"):
        select_champion_and_challenger([RankedRun(run_id="only", score=0.8)])
