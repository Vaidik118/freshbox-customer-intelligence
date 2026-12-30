import pandas as pd
import pytest

from src.data_cleaning import identify_hyderabad_paise_rows, apply_paise_correction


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



def test_paise_correction_preserves_original_values_and_is_idempotent():
    monthly = pd.DataFrame({
        "order_value_inr": [123456.0, 500.0],
        "discount_used_inr": [12345.0, 25.0],
    })
    mask = [True, False]

    first = apply_paise_correction(monthly, mask)
    second = apply_paise_correction(first, mask)

    assert first["order_value_inr"].tolist() == [1234.56, 500.0]
    assert first["discount_used_inr"].tolist() == [123.45, 25.0]
    assert first["order_value_original"].tolist() == [123456.0, 500.0]
    assert first["discount_original"].tolist() == [12345.0, 25.0]
    pd.testing.assert_series_equal(
        first["order_value_inr"], second["order_value_inr"]
    )
    pd.testing.assert_series_equal(
        first["discount_used_inr"], second["discount_used_inr"]
    )
    assert first["hyderabad_paise_correction_flag"].tolist() == [1, 0]


def test_paise_correction_rejects_mask_length_mismatch():
    monthly = pd.DataFrame({
        "order_value_inr": [100.0],
        "discount_used_inr": [10.0],
    })

    with pytest.raises(ValueError, match="mask length"):
        apply_paise_correction(monthly, [True, False])
