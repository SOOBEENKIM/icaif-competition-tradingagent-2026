"""저장 원장만으로 회계와 하방 구간을 독립 계산한다. 학습·계좌 엔진 호출 없음."""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def read(path):
    return json.loads(Path(path).read_text())


def calculate(value, z):
    days = [str(x) for x in z["calendar_dates"]]
    q = np.zeros(30, dtype=float)
    cash = 1e6
    navs = [cash]
    period_returns = []
    turnovers = []
    fees = []
    errors = {k: 0.0 for k in ("shares", "cash", "notional", "fee", "nav", "weights", "metrics")}
    buys_total = sales_total = 0.0
    expected_days = [days[int(i)] for i in z["calendar_index"][z["valid"]]]
    assert [r["session"] for r in value["ledger"]] == expected_days
    assert value["initial_nav"] == 1e6 and len(value["ledger"]) == 251
    for n, row in enumerate(value["ledger"]):
        assert row["session"].startswith("2024-")
        k = days.index(row["session"])
        price = z["calendar_open"][k].astype(float)
        endpoint = z["calendar_open"][k + 1].astype(float)
        close = z["calendar_last_close"][k].astype(float)
        assert np.isfinite(price).all() and np.isfinite(endpoint).all() and np.isfinite(close).all()
        before = cash + float(q @ price)
        newq = np.asarray(row["shares"], dtype=float)
        delta = newq - q
        buys = float(np.maximum(delta, 0) @ price)
        sales = float(np.maximum(-delta, 0) @ price)
        gross = buys + sales
        fee = 0.001 * gross
        newcash = cash + sales - buys - fee
        nav = newcash + float(newq @ endpoint)
        close_nav = newcash + float(newq @ close)
        actual_weights = newq * price / (before - fee)
        assert np.min(newq) >= -1e-10 and np.min(actual_weights) >= -1e-12
        assert np.max(actual_weights) <= 0.3 + 1e-12 and newcash >= -1e-7
        if row["action"] == "TRADE":
            target = np.asarray(row["target_weights"])
            reconstructed_shares = target * (before - fee) / price
            errors["shares"] = max(errors["shares"], float(np.max(np.abs(reconstructed_shares - newq))))
            errors["weights"] = max(errors["weights"], float(np.max(np.abs(target - actual_weights))))
        else:
            assert row["action"] == "HOLD" and np.array_equal(newq, q)
        assert row["fee_rate"] == .001 and row["execution_price_substituted"] is False
        assert row["execution_stale_assets"] == row["endpoint_stale_assets"] == []
        errors["cash"] = max(errors["cash"], abs(newcash - row["cash"]))
        errors["notional"] = max(errors["notional"], abs(gross - row["traded_notional"]))
        errors["fee"] = max(errors["fee"], abs(fee - row["fee"]))
        marks = value["valuation_points"][1 + 2*n:3 + 2*n]
        assert marks[0]["kind"] == "last_observed_close_proxy" and marks[1]["kind"] == "next_native_open"
        errors["nav"] = max(errors["nav"], abs(before - row["nav_before"]), abs(nav - row["nav_after_period"]), abs(close_nav - marks[0]["nav"]), abs(nav - marks[1]["nav"]))
        navs.extend([close_nav, nav])
        period_returns.append(nav / before - 1)
        turnovers.append(gross / before)
        fees.append(fee)
        buys_total += buys
        sales_total += sales
        q, cash = newq, newcash
    navs = np.array(navs)
    rr = np.array(period_returns)
    sd = float(np.std(rr, ddof=1))
    metrics = {"cumulative_return": float(navs[-1] / 1e6 - 1), "sharpe_ratio": float(math.sqrt(252) * np.mean(rr) / sd) if sd else 0.0, "maximum_drawdown": float(np.max(1 - navs / np.maximum.accumulate(navs))), "turnover": float(np.mean(turnovers))}
    errors["metrics"] = max(abs(metrics[k] - value["metrics"][k]) for k in metrics)
    assert max(errors[k] for k in ("cash", "notional", "fee", "nav", "shares")) < 1e-7
    assert errors["weights"] < 1e-12 and errors["metrics"] < 1e-10
    trough_index = int(np.argmax(1 - navs / np.maximum.accumulate(navs)))
    peak_index = int(np.argmax(navs[:trough_index + 1]))
    return {"status": "PASS", "periods": len(rr), "metrics": metrics, "downside_second_moment": float(np.mean(np.minimum(rr, 0)**2)), "downside_definition": "수수료 포함 next-open 일별 순수익 min(r,0)^2의 산술평균; 단위 fraction^2; 중심화나 ddof 보정 없음", "fees_usd": float(sum(fees)), "buys_usd": buys_total, "sales_usd": sales_total, "peak": value["valuation_points"][peak_index], "trough": value["valuation_points"][trough_index], "errors": errors}


def drawdown_contributions(value, z):
    # 직전 개발 결과에서 공통 관측한 경계다. 8월 5일 개장 거래는 포함하지 않는다.
    rows = {r["session"]: r for r in value["ledger"]}
    days = [str(x) for x in z["calendar_dates"]]
    start = days.index("2024-07-16")
    end = days.index("2024-08-05")
    peak = next(v["nav"] for v in value["valuation_points"] if v["as_of"] == "2024-07-16T19:00:00+00:00")
    trough = next(v["nav"] for v in value["valuation_points"] if v["as_of"] == "2024-08-05T09:30:00-04:00")
    q = np.array(rows["2024-07-16"]["shares"])
    pnl = q * (z["calendar_open"][start + 1] - z["calendar_last_close"][start])
    cash_weights = [rows["2024-07-16"]["cash"] / peak]
    fee = 0.0
    for k in range(start + 1, end):
        r = rows[days[k]]
        pnl += np.array(r["shares"]) * (z["calendar_open"][k + 1] - z["calendar_open"][k])
        fee += r["fee"]
        cash_weights.append(r["cash"] / (r["nav_before"] - r["fee"]))
    return {"start": "2024-07-16T19:00:00+00:00", "end": "2024-08-05T09:30:00-04:00", "definition": "7월16일 close 이후 보유분 overnight 손익과 7월17일~8월2일 거래 후 보유분 next-open 손익·수수료; 8월5일 거래 제외", "peak_usd": peak, "trough_usd": trough, "stock_pnl_usd": float(pnl.sum()), "fee_usd": fee, "identity_error_usd": float(pnl.sum() - fee - (trough - peak)), "cash_weight_arithmetic_mean": float(np.mean(cash_weights)), "cash_weight_samples": len(cash_weights), "stock_pnl_fraction": float(pnl.sum() / peak), "fee_fraction": -fee / peak, "net_pnl_fraction": (trough - peak) / peak, "symbol_pnl_fraction": {str(s): float(x / peak) for s, x in zip(z["symbols"], pnl)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers-root", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    lab = Path(__file__).resolve().parents[3]
    project = lab.parents[1]
    data_path = lab / "challenger-pilot/data.npz"
    z = np.load(data_path, allow_pickle=False)
    train = z["train"]
    valid = z["valid"]
    active = train | valid
    assert np.all(z["source_end"][active] < z["decision_time"][active])
    assert np.all(z["decision_time"][active] < z["execution_time"][active])
    assert np.all(z["execution_time"][active] < z["target_end"][active])
    assert max(z["target_end"][train]) < min(z["decision_time"][valid])
    assert max(z["target_end"][train]).startswith("2023-") and max(z["target_end"][valid]).startswith("2024-")
    hashes = {"data": artifact(data_path), "manifest": artifact(lab / "challenger-pilot/data-manifest.json"), "raw": artifact(project / "source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet")}
    jobs = []
    for job in sorted(Path(args.workers_root).glob("*")):
        if not (job / "results.json").exists():
            continue
        result = read(job / "results.json")
        prereg = read(job / "preregister.json")
        assert result["status"] == "COMPLETED" and result["evaluation_split"] == "validation"
        assert result["test_evaluations"] == 0 and result["selection_used_test"] is False and result["paid_api_krw"] == 0
        assert hashes["data"]["sha256"] == prereg["data_sha256"] and hashes["manifest"]["sha256"] == prereg["manifest_sha256"] and hashes["raw"]["sha256"] == prereg["raw_sha256"]
        values = {"model": read(job / "metrics_input.json"), "equal31": read(job / "control_equal31.json"), "cash": read(job / "control_cash.json")}
        assert read(job / "ledger.json") == values["model"]["ledger"]
        checked = {name: calculate(v, z) for name, v in values.items()}
        for model, result_row in zip(("model", "cash", "equal31"), result["results"]):
            assert all(abs(checked[model]["metrics"][k] - result_row["validation"][k]) < 1e-10 for k in checked[model]["metrics"])
        jobs.append({"job_id": job.name, "seed": result["seed"], "inputs": {n: artifact(job / n) for n in ("results.json", "ledger.json", "metrics_input.json", "preregister.json", "control_cash.json", "control_equal31.json")}, "accounting": checked, "drawdown_contributions": drawdown_contributions(values["model"], z)})
    pairs = []
    by_id = {j["job_id"]: j for j in jobs}
    for seed in (20261010, 20261011, 20261012):
        a = by_id.get("control_seed_" + str(seed))
        b = by_id.get("regularized_seed_" + str(seed))
        if a is None or b is None:
            continue
        x, y = a["drawdown_contributions"], b["drawdown_contributions"]
        pairs.append({"seed": seed, "stock_pnl_fraction_delta": y["stock_pnl_fraction"] - x["stock_pnl_fraction"], "fee_fraction_delta": y["fee_fraction"] - x["fee_fraction"], "net_pnl_fraction_delta": y["net_pnl_fraction"] - x["net_pnl_fraction"], "cash_weight_mean_delta": y["cash_weight_arithmetic_mean"] - x["cash_weight_arithmetic_mean"], "symbol_pnl_fraction_delta": {s: y["symbol_pnl_fraction"][s] - x["symbol_pnl_fraction"][s] for s in x["symbol_pnl_fraction"]}})
    report = {"cycle_id": "20261011T054359Z-2", "status": "PASS", "created_at": datetime.now(timezone.utc).isoformat(), "method": "독립 NumPy 수식으로 저장 주식변화×가격에서 매수·매도·수수료·현금·NAV·4지표 재계산. 계좌 엔진과 학습 코드는 import하지 않았다.", "script": artifact(__file__), "input_lineage": hashes, "input_cutoffs": {"train_samples": int(train.sum()), "development_samples": int(valid.sum()), "train_last_label_end": str(max(z["target_end"][train])), "development_first_origin": str(min(z["decision_time"][valid])), "development_last_label_end": str(max(z["target_end"][valid])), "source_before_decision": True, "purged_split_boundary": True}, "jobs": jobs, "pairs": pairs, "total_accounting_periods": sum(v["periods"] for j in jobs for v in j["accounting"].values()), "interpretation": "수수료 절약보다 주식손익 악화가 커 낙폭이 증가했다. 구간 현금이 두 시드 증가하므로 공통 현금감소 원인은 배제한다. 관측 기여를 목적함수나 특정 종목의 인과 증명으로 확장하지 않는다.", "limitations": ["2024 개발 일별 대용 평가; 공식 순위·미관측 일반화가 아님", "공식 archive 과거 수정 버전·available_at·bar 의미·기업행위 처리 미확인", "기존 원본 보존 전후 가드는 부모가 별도로 실행; 이 보고서는 지정 입력 해시만 독립 확인", "2025 성과·신규 추론·선택은 실행하지 않음", "저장 모델 CPU/GPU 재추론은 동일 bundle audit 담당; 이 스크립트는 계좌·지표·자료 경계 재계산 담당"]}
    output = Path(args.output)
    temp = output.with_name(output.name + ".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, output)
    print(json.dumps({"status": report["status"], "jobs": len(jobs), "periods": report["total_accounting_periods"], "artifact": artifact(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
