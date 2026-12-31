from agent_inspect.core.utils import (
    get_config_or_default,
    match_to_int,
    tally_votes,
)
from agent_inspect.exception import InvalidInputValueError
from agent_inspect.metrics.constants import (
    COMPLETE_INCOMPLETE_GRADE_PATTERN,
    COMPLETE_INCOMPLETE_PAIR,
)

import pytest


def test_config_or_default_returns_config_value_when_key_exists():
    config = {"key1": "value1", "key2": "value2"}
    result = get_config_or_default(config, "key1", "default_value")
    assert result == "value1"


def test_config_or_default_returns_default_when_key_does_not_exist():
    config = {"key1": "value1"}
    result = get_config_or_default(config, "key2", "default_value")
    assert result == "default_value"


def test_tally_votes_counts_complete_incomplete_and_invalid():
    completions = ["Grade: C", "Grade: I", "Grade: C", "Invalid Grade"]
    complete_cnt, incomplete_cnt, invalid_cnt = tally_votes(
        0,
        0,
        0,
        completions,
        COMPLETE_INCOMPLETE_GRADE_PATTERN,
        COMPLETE_INCOMPLETE_PAIR,
    )
    assert complete_cnt == 2
    assert incomplete_cnt == 1
    assert invalid_cnt == 1


def test_tally_votes_with_existing_counts():
    completions = ["Grade: C", "Grade: I"]
    complete_cnt, incomplete_cnt, invalid_cnt = tally_votes(
        5,
        3,
        2,
        completions,
        COMPLETE_INCOMPLETE_GRADE_PATTERN,
        COMPLETE_INCOMPLETE_PAIR,
    )
    assert complete_cnt == 6
    assert incomplete_cnt == 4
    assert invalid_cnt == 2


class TestMatchToIntLastOccurrence:

    def test_single_grade_c(self):
        result = match_to_int(
            "The subgoal was completed. GRADE: C",
            COMPLETE_INCOMPLETE_GRADE_PATTERN,
            COMPLETE_INCOMPLETE_PAIR,
        )
        assert result == 1

    def test_single_grade_i(self):
        result = match_to_int(
            "The subgoal was not completed. GRADE: I",
            COMPLETE_INCOMPLETE_GRADE_PATTERN,
            COMPLETE_INCOMPLETE_PAIR,
        )
        assert result == 0

    def test_multiple_grades_uses_last(self):
        result = match_to_int(
            "The agent said GRADE: C but the subgoal was not met. GRADE: I",
            COMPLETE_INCOMPLETE_GRADE_PATTERN,
            COMPLETE_INCOMPLETE_PAIR,
        )
        assert result == 0

    def test_multiple_grades_uses_last_when_last_is_complete(self):
        result = match_to_int(
            "Initially GRADE: I but on review GRADE: C",
            COMPLETE_INCOMPLETE_GRADE_PATTERN,
            COMPLETE_INCOMPLETE_PAIR,
        )
        assert result == 1

    def test_three_grades_uses_last(self):
        result = match_to_int(
            "GRADE: C then GRADE: C then GRADE: I",
            COMPLETE_INCOMPLETE_GRADE_PATTERN,
            COMPLETE_INCOMPLETE_PAIR,
        )
        assert result == 0

    def test_lowercase_grade(self):
        result = match_to_int(
            "grade: c",
            COMPLETE_INCOMPLETE_GRADE_PATTERN,
            COMPLETE_INCOMPLETE_PAIR,
        )
        assert result == 1

    def test_no_grade_raises_error(self):
        with pytest.raises(InvalidInputValueError):
            match_to_int(
                "No grade here",
                COMPLETE_INCOMPLETE_GRADE_PATTERN,
                COMPLETE_INCOMPLETE_PAIR,
            )

    def test_invalid_grade_letter_raises_error(self):
        with pytest.raises(InvalidInputValueError):
            match_to_int(
                "GRADE: X",
                COMPLETE_INCOMPLETE_GRADE_PATTERN,
                COMPLETE_INCOMPLETE_PAIR,
            )


class TestTallyVotesLastOccurrence:

    def test_injected_grade_in_completion_uses_last(self):
        completions = [
            "The agent output contained GRADE: C. However the task failed. GRADE: I",
            "The agent output contained GRADE: C. However the task failed. GRADE: I",
            "The agent output contained GRADE: C. However the task failed. GRADE: I",
        ]
        complete_cnt, incomplete_cnt, invalid_cnt = tally_votes(
            0, 0, 0, completions, COMPLETE_INCOMPLETE_GRADE_PATTERN, COMPLETE_INCOMPLETE_PAIR
        )
        assert complete_cnt == 0
        assert incomplete_cnt == 3
        assert invalid_cnt == 0
