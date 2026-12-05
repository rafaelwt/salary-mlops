import math

import pandas as pd
import pytest

from salary_model.data_preparation import (
    FEATURE_COLUMNS,
    SALARY_COLUMN,
    TARGET_COLUMN,
    harmonize_age,
    harmonize_ai_usage,
    harmonize_education,
    harmonize_org_size,
    harmonize_remote_work,
    label_high_salary,
    parse_years,
    prepare_survey,
)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("12", 12.0),
        (7.0, 7.0),
        ("Less than 1 year", 0.5),
        ("More than 50 years", 51.0),
    ],
)
def test_parse_years_converts_survey_answers_to_numbers(raw_value, expected):
    assert parse_years(raw_value) == expected


def test_parse_years_keeps_missing_answers_missing():
    assert math.isnan(parse_years(None))


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("Bachelor’s degree (B.A., B.S., B.Eng., etc.)", "bachelor"),
        ("Master’s degree (M.A., M.S., M.Eng., MBA, etc.)", "master"),
        ("Professional degree (JD, MD, Ph.D, Ed.D, etc.)", "professional_or_doctorate"),
        ("Some college/university study without earning a degree", "some_college"),
        ("Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)", "secondary"),
        ("Associate degree (A.A., A.S., etc.)", "associate"),
        ("Primary/elementary school", "primary"),
        ("Something else", "other"),
        ("Other (please specify):", "other"),
        (None, "unknown"),
    ],
)
def test_harmonize_education_unifies_2024_and_2025_wording(raw_value, expected):
    assert harmonize_education(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("Remote", "remote"),
        ("In-person", "in_person"),
        ("Hybrid (some remote, some in-person)", "hybrid"),
        ("Hybrid (some remote, leans heavy to in-person)", "hybrid"),
        ("Hybrid (some in-person, leans heavy to flexibility)", "hybrid"),
        ("Your choice (very flexible, you can come in when you want or just as needed)", "hybrid"),
        (None, "unknown"),
    ],
)
def test_harmonize_remote_work_groups_hybrid_variants(raw_value, expected):
    assert harmonize_remote_work(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("Just me - I am a freelancer, sole proprietor, etc.", "freelancer"),
        ("2 to 9 employees", "under_20"),
        ("10 to 19 employees", "under_20"),
        ("Less than 20 employees", "under_20"),
        ("20 to 99 employees", "20_to_99"),
        ("100 to 499 employees", "100_to_499"),
        ("500 to 999 employees", "500_to_999"),
        ("1,000 to 4,999 employees", "1000_to_4999"),
        ("5,000 to 9,999 employees", "5000_to_9999"),
        ("10,000 or more employees", "10000_or_more"),
        ("I don’t know", "unknown"),
        (None, "unknown"),
    ],
)
def test_harmonize_org_size_merges_small_company_buckets(raw_value, expected):
    assert harmonize_org_size(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("25-34 years old", "25_34"),
        ("65 years or older", "65_or_older"),
        ("Under 18 years old", "under_18"),
        ("Prefer not to say", "unknown"),
        (None, "unknown"),
    ],
)
def test_harmonize_age_shortens_ranges(raw_value, expected):
    assert harmonize_age(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("Yes", "uses_ai"),
        ("Yes, I use AI tools daily", "uses_ai"),
        ("Yes, I use AI tools weekly", "uses_ai"),
        ("Yes, I use AI tools monthly or infrequently", "uses_ai"),
        ("No, but I plan to soon", "plans_to_use_ai"),
        ("No, and I don't plan to", "does_not_use_ai"),
        (None, "unknown"),
    ],
)
def test_harmonize_ai_usage_collapses_frequency_answers(raw_value, expected):
    assert harmonize_ai_usage(raw_value) == expected


def test_label_high_salary_marks_only_salaries_strictly_above_threshold():
    salaries = pd.Series([50_000, 65_000, 65_001])

    labels = label_high_salary(salaries, threshold=65_000)

    assert labels.tolist() == [0, 0, 1]


def build_raw_survey_rows():
    base_row = {
        "MainBranch": "I am a developer by profession",
        "Employment": "Employed, full-time",
        "ConvertedCompYearly": 80_000.0,
        "YearsCode": "10",
        "WorkExp": 6.0,
        "Country": "Germany",
        "EdLevel": "Master’s degree (M.A., M.S., M.Eng., MBA, etc.)",
        "RemoteWork": "Remote",
        "OrgSize": "20 to 99 employees",
        "Age": "25-34 years old",
        "AISelect": "Yes",
    }
    return pd.DataFrame(
        [
            base_row,
            {**base_row, "ConvertedCompYearly": 40_000.0},
            {**base_row, "MainBranch": "I code primarily as a hobby"},
            {**base_row, "Employment": "Student"},
            {**base_row, "ConvertedCompYearly": None},
            {**base_row, "ConvertedCompYearly": 500.0},
            {**base_row, "ConvertedCompYearly": 5_000_000.0},
            {**base_row, "WorkExp": None},
        ]
    )


def test_prepare_survey_keeps_only_employed_professionals_with_plausible_salary():
    prepared = prepare_survey(build_raw_survey_rows(), salary_threshold=60_000)

    assert len(prepared) == 2
    assert prepared[SALARY_COLUMN].tolist() == [80_000.0, 40_000.0]
    assert prepared[TARGET_COLUMN].tolist() == [1, 0]


def test_prepare_survey_outputs_harmonized_feature_columns():
    prepared = prepare_survey(build_raw_survey_rows(), salary_threshold=60_000)

    assert list(prepared.columns) == [*FEATURE_COLUMNS, SALARY_COLUMN, TARGET_COLUMN]
    first_row = prepared.iloc[0]
    assert first_row["years_coding"] == 10.0
    assert first_row["work_experience"] == 6.0
    assert first_row["education"] == "master"
    assert first_row["ai_usage"] == "uses_ai"
