import pandas as pd
import pytest

from src.data_cleaning import identify_hyderabad_paise_rows


def test_hyderabad_selector_identifies_only_confirmed_month_10_to_12_rows():
    monthly = pd.DataFrame({
        "customer_id": ["H1", "H1", "H2", "H3", "N1", "H4"],
        "month": [10, 11, 12, 9, 10, 13],
        "order_value_inr": [120000, 250000, 95000, 500000, 250000, 250000],
    })
    customers = pd.DataFrame({
        "customer_id": ["H1", "H2", "H3", "H4", "N1"],
        "city": ["Hyderabad", "HYDERABAD", "Hyderabad", "Hyderabad", "Pune"],
    })

    mask, counts = identify_hyderabad_paise_rows(
        monthly, customers, expected_counts=None
    )

    assert mask.tolist() == [True, True, True, False, False, False]
    assert counts == {
        "first_group": 2,
        "second_group": 1,
        "total": 3,
    }


def test_hyderabad_selector_rejects_duplicate_customer_mapping():
    monthly = pd.DataFrame({
        "customer_id": ["H1"],
        "month": [10],
        "order_value_inr": [120000],
    })
    customers = pd.DataFrame({
        "customer_id": ["H1", "H1"],
        "city": ["Hyderabad", "Pune"],
    })

    with pytest.raises(ValueError, match="duplicate customer IDs"):
        identify_hyderabad_paise_rows(
            monthly, customers, expected_counts=None
        )


def test_hyderabad_selector_checks_expected_counts():
    monthly = pd.DataFrame({
        "customer_id": ["H1"],
        "month": [10],
        "order_value_inr": [120000],
    })
    customers = pd.DataFrame({
        "customer_id": ["H1"],
        "city": ["Hyderabad"],
    })

    with pytest.raises(ValueError, match="Expected 2634 records"):
        identify_hyderabad_paise_rows(
            monthly, customers, expected_counts=(2634, 265)
        )
