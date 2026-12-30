import pandas as pd

from src import retention


def test_voucher_selection_respects_budget_and_uses_top_expected_value(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(retention, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(retention, "MAX_VOUCHERS", 2)

    decisions = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C4"],
        "expected_net_value": [20.0, 100.0, -5.0, 50.0],
    })

    eligible, selected = retention.select_voucher_customers(decisions)

    assert eligible["customer_id"].tolist() == ["C2", "C4", "C1"]
    assert selected["customer_id"].tolist() == ["C2", "C4"]
    assert len(selected) * retention.VOUCHER_COST <= retention.MONTHLY_BUDGET
    assert selected["customer_id"].is_unique
