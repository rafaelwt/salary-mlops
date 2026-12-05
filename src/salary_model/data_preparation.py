import json
import math

import pandas as pd

from salary_model import config

NUMERIC_FEATURES = ["years_coding", "work_experience"]
CATEGORICAL_FEATURES = ["country", "education", "remote_work", "org_size", "age", "ai_usage"]
FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
SALARY_COLUMN = "annual_salary_usd"
TARGET_COLUMN = "high_salary"

UNKNOWN = "unknown"
MIN_PLAUSIBLE_SALARY_USD = 1_000
MAX_PLAUSIBLE_SALARY_USD = 1_000_000
PROFESSIONAL_DEVELOPER = "I am a developer by profession"

RAW_COLUMNS = [
    "MainBranch",
    "Employment",
    "ConvertedCompYearly",
    "YearsCode",
    "WorkExp",
    "Country",
    "EdLevel",
    "RemoteWork",
    "OrgSize",
    "Age",
    "AISelect",
]

EDUCATION_BY_PREFIX = {
    "Bachelor": "bachelor",
    "Master": "master",
    "Professional degree": "professional_or_doctorate",
    "Some college": "some_college",
    "Secondary school": "secondary",
    "Associate degree": "associate",
    "Primary/elementary": "primary",
    "Something else": "other",
    "Other": "other",
}

ORG_SIZE_BY_ANSWER = {
    "Just me - I am a freelancer, sole proprietor, etc.": "freelancer",
    "2 to 9 employees": "under_20",
    "10 to 19 employees": "under_20",
    "Less than 20 employees": "under_20",
    "20 to 99 employees": "20_to_99",
    "100 to 499 employees": "100_to_499",
    "500 to 999 employees": "500_to_999",
    "1,000 to 4,999 employees": "1000_to_4999",
    "5,000 to 9,999 employees": "5000_to_9999",
    "10,000 or more employees": "10000_or_more",
}

AGE_BY_ANSWER = {
    "Under 18 years old": "under_18",
    "18-24 years old": "18_24",
    "25-34 years old": "25_34",
    "35-44 years old": "35_44",
    "45-54 years old": "45_54",
    "55-64 years old": "55_64",
    "65 years or older": "65_or_older",
}

YEARS_BY_TEXT_ANSWER = {
    "Less than 1 year": 0.5,
    "More than 50 years": 51.0,
}


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def parse_years(value) -> float:
    if is_missing(value):
        return math.nan
    if value in YEARS_BY_TEXT_ANSWER:
        return YEARS_BY_TEXT_ANSWER[value]
    return float(value)


def harmonize_education(value) -> str:
    if is_missing(value):
        return UNKNOWN
    for prefix, education in EDUCATION_BY_PREFIX.items():
        if value.startswith(prefix):
            return education
    return "other"


def harmonize_remote_work(value) -> str:
    if is_missing(value):
        return UNKNOWN
    if value == "Remote":
        return "remote"
    if value == "In-person":
        return "in_person"
    if value.startswith(("Hybrid", "Your choice")):
        return "hybrid"
    return UNKNOWN


def harmonize_org_size(value) -> str:
    if is_missing(value):
        return UNKNOWN
    return ORG_SIZE_BY_ANSWER.get(value, UNKNOWN)


def harmonize_age(value) -> str:
    if is_missing(value):
        return UNKNOWN
    return AGE_BY_ANSWER.get(value, UNKNOWN)


def harmonize_ai_usage(value) -> str:
    if is_missing(value):
        return UNKNOWN
    if value.startswith("Yes"):
        return "uses_ai"
    if value == "No, but I plan to soon":
        return "plans_to_use_ai"
    if value == "No, and I don't plan to":
        return "does_not_use_ai"
    return UNKNOWN


def label_high_salary(salaries: pd.Series, threshold: float) -> pd.Series:
    return (salaries > threshold).astype(int)


def select_employed_professionals(raw: pd.DataFrame) -> pd.DataFrame:
    is_professional = raw["MainBranch"] == PROFESSIONAL_DEVELOPER
    is_employed = raw["Employment"].fillna("").str.contains("Employed")
    has_plausible_salary = raw["ConvertedCompYearly"].between(
        MIN_PLAUSIBLE_SALARY_USD, MAX_PLAUSIBLE_SALARY_USD
    )
    return raw[is_professional & is_employed & has_plausible_salary]


def build_features(survey: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "years_coding": survey["YearsCode"].map(parse_years),
            "work_experience": survey["WorkExp"].map(parse_years),
            "country": survey["Country"].fillna(UNKNOWN),
            "education": survey["EdLevel"].map(harmonize_education),
            "remote_work": survey["RemoteWork"].map(harmonize_remote_work),
            "org_size": survey["OrgSize"].map(harmonize_org_size),
            "age": survey["Age"].map(harmonize_age),
            "ai_usage": survey["AISelect"].map(harmonize_ai_usage),
            SALARY_COLUMN: survey["ConvertedCompYearly"].astype(float),
        },
        index=survey.index,
    )


def prepare_survey(raw: pd.DataFrame, salary_threshold: float) -> pd.DataFrame:
    professionals = select_employed_professionals(raw)
    prepared = build_features(professionals).dropna(subset=NUMERIC_FEATURES)
    prepared[TARGET_COLUMN] = label_high_salary(prepared[SALARY_COLUMN], salary_threshold)
    return prepared.reset_index(drop=True)


def read_raw_survey(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=RAW_COLUMNS, low_memory=False)


def compute_salary_threshold(raw_training_survey: pd.DataFrame) -> float:
    professionals = select_employed_professionals(raw_training_survey)
    usable = build_features(professionals).dropna(subset=NUMERIC_FEATURES)
    return float(usable[SALARY_COLUMN].median())


def main() -> None:
    raw_training = read_raw_survey(config.RAW_TRAINING_SURVEY)
    raw_production = read_raw_survey(config.RAW_PRODUCTION_SURVEY)
    salary_threshold = compute_salary_threshold(raw_training)

    reference = prepare_survey(raw_training, salary_threshold)
    production = prepare_survey(raw_production, salary_threshold)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    reference.to_csv(config.REFERENCE_DATASET, index=False)
    production.to_csv(config.PRODUCTION_DATASET, index=False)
    metadata = {
        "salary_threshold_usd": salary_threshold,
        "threshold_rule": "median annual salary of 2024 employed professional developers",
        "reference_rows": len(reference),
        "reference_high_salary_rate": round(float(reference[TARGET_COLUMN].mean()), 4),
        "production_rows": len(production),
        "production_high_salary_rate": round(float(production[TARGET_COLUMN].mean()), 4),
    }
    config.DATASET_METADATA.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
