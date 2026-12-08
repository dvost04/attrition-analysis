from pathlib import Path

import pandas as pd

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


def make_sample_employees():
    """10 employees with groups of different sizes, so every expected
    value below can be checked by hand.

    Leavers: employees 1, 2, 3 and 5 (4 of 10 = 40%).
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "department": ["Sales", "Sales", "Sales", "Sales", "HR", "HR", "HR", "IT", "IT", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No", "No", "Yes"],
            "job_satisfaction": [1, 2, 2, 2, 3, 3, 4, 3, 4, 4],
            "monthly_income": [3000, 4000, 5000, 6000, 3500, 5500, 6500, 7000, 8000, 7500],
            "attrition": ["Yes", "Yes", "Yes", "No", "Yes", "No", "No", "No", "No", "No"],
        }
    )


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_on_sample():
    # 4 leavers out of 10 employees
    assert attrition_rate(make_sample_employees()) == 40.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_when_everybody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_columns():
    result = attrition_by_department(make_sample_employees())
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values_sorted_highest_rate_first():
    # Sales 3 of 4 = 75%, HR 1 of 3 = 33.33%, IT 0 of 3 = 0%
    result = attrition_by_department(make_sample_employees())
    assert list(result["department"]) == ["Sales", "HR", "IT"]
    assert list(result["employees"]) == [4, 3, 3]
    assert list(result["leavers"]) == [3, 1, 0]
    assert list(result["attrition_rate"]) == [75.0, 33.33, 0.0]


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_values():
    # No overtime: 6 employees, 1 leaver = 16.67%
    # Overtime:    4 employees, 3 leavers = 75%
    result = attrition_by_overtime(make_sample_employees())
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    assert list(result["overtime"]) == ["No", "Yes"]
    assert list(result["employees"]) == [6, 4]
    assert list(result["leavers"]) == [1, 3]
    assert list(result["attrition_rate"]) == [16.67, 75.0]


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_values():
    # Stayers: (6000 + 5500 + 6500 + 7000 + 8000 + 7500) / 6 = 6750
    # Leavers: (3000 + 4000 + 5000 + 3500) / 4 = 3875
    result = average_income_by_attrition(make_sample_employees())
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    assert list(result["attrition"]) == ["No", "Yes"]
    assert list(result["avg_monthly_income"]) == [6750.0, 3875.0]


def test_average_income_rounds_to_two_decimals():
    df = pd.DataFrame({"attrition": ["Yes", "Yes", "Yes"], "monthly_income": [1000, 1000, 1001]})
    result = average_income_by_attrition(df)
    assert result["avg_monthly_income"].iloc[0] == 1000.33


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_values_sorted_by_level():
    # Level 1: 1 employee,  1 leaver  = 100%
    # Level 2: 3 employees, 2 leavers = 66.67%
    # Level 3: 3 employees, 1 leaver  = 33.33%
    # Level 4: 3 employees, 0 leavers = 0%
    result = satisfaction_summary(make_sample_employees())
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]
    assert list(result["total_employees"]) == [1, 3, 3, 3]
    assert list(result["leavers"]) == [1, 2, 1, 0]
    assert list(result["attrition_rate"]) == [100.0, 66.67, 33.33, 0.0]


def test_satisfaction_summary_rate_is_within_each_group():
    # Guards against the old bug, which divided by all leavers company-wide
    # (that would give 66.67%, 33.33%, 0% here instead of 100%, 25%, 0%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "job_satisfaction": [1, 1, 2, 2, 2, 2, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [100.0, 25.0, 0.0]


# ---------------------------------------------------------------------------
# Rules every breakdown should follow
# ---------------------------------------------------------------------------

def test_breakdowns_account_for_every_employee_and_leaver():
    df = make_sample_employees()
    total_leavers = (df["attrition"] == "Yes").sum()

    for table, count_column in [
        (attrition_by_department(df), "employees"),
        (attrition_by_overtime(df), "employees"),
        (satisfaction_summary(df), "total_employees"),
    ]:
        assert table[count_column].sum() == len(df)
        assert table["leavers"].sum() == total_leavers


def test_metrics_do_not_change_the_input_data():
    df = make_sample_employees()
    original = df.copy()

    attrition_rate(df)
    attrition_by_department(df)
    attrition_by_overtime(df)
    average_income_by_attrition(df)
    satisfaction_summary(df)

    pd.testing.assert_frame_equal(df, original)


# ---------------------------------------------------------------------------
# Real dataset
# ---------------------------------------------------------------------------

def test_metrics_are_consistent_on_real_data():
    # Checks rules that must hold whatever the data says, so this test does
    # not need updating when the CSV changes.
    df = clean_employee_data(load_employee_data(DATA_PATH))
    total_leavers = (df["attrition"] == "Yes").sum()

    assert set(df["attrition"]) <= {"Yes", "No"}
    assert 0 <= attrition_rate(df) <= 100

    for table, count_column in [
        (attrition_by_department(df), "employees"),
        (attrition_by_overtime(df), "employees"),
        (satisfaction_summary(df), "total_employees"),
    ]:
        assert table[count_column].sum() == len(df)
        assert table["leavers"].sum() == total_leavers
        assert table["attrition_rate"].between(0, 100).all()

    # The overall rate should equal the head-count-weighted department rates.
    by_dept = attrition_by_department(df)
    assert round(by_dept["leavers"].sum() / by_dept["employees"].sum() * 100, 2) == attrition_rate(df)
