"""기존 2024 원장만 독립 검산한다. 계좌 엔진·학습·추론을 호출하지 않는다."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np


HERE = Path(__file__).resolve()
LAB = HERE.parents[4]
PROJECT = LAB.parents[1]
PREVIOUS = LAB / "service/iterations/20261011T054359Z-2"
WORKERS = PROJECT / "runs/remote/20261011T054359Z-2/workers"
SEEDS = (20261010, 20261011, 20261012)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def artifact(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def read(path):
    return json.loads(Path(path).read_text())


def audit(job, prices, closes, days, symbols):
    values = read(job / "metrics_input.json")
    ledger = read(job / "ledger.json")
    result = read(job / "results.json")
    prereg = read(job / "preregister.json")
    prior_audit = read(job / "independent-audit.json")
    assert ledger == values["ledger"]
    assert [row["session"] for row in ledger] == days
    assert values["initial_nav"] == 1000000.0
    assert result["status"] == "COMPLETED"
    assert result["evaluation_split"] == "validation"
    assert result["test_evaluations"] == 0
    assert result["selection_used_test"] is False
    assert result["paid_api_krw"] == 0
    assert prereg["test_evaluation_authorized"] is False
    assert prior_audit["status"] == "PASS"
    for name in ("results.json", "ledger.json", "model.pt", "train_only_scaler.joblib"):
        assert digest(job / name) == prior_audit["input_sha256"][name]
    cash = 1000000.0
    shares = np.zeros(30)
    nav_marks = [cash]
    period_returns, turnovers, daily, cash_weights = [], [], [], []
    by_symbol = np.zeros(30)
    fees_by_symbol = np.zeros(30)
    errors = {key: 0.0 for key in ("cash", "nav", "notional", "fee", "weights", "shares", "metrics", "daily_identity")}
    for i, row in enumerate(ledger):
        start, end = prices[i]
        assert np.isfinite(start).all() and np.isfinite(end).all()
        assert np.isfinite(closes[i]).all()
        before = cash + float(shares @ start)
        new_shares = np.asarray(row["shares"], dtype=float)
        share_change = new_shares - shares
        buys = float(np.maximum(share_change, 0) @ start)
        sells = float(np.maximum(-share_change, 0) @ start)
        fee_by_stock = np.abs(share_change) * start * .001
        fee = float(fee_by_stock.sum())
        traded = buys + sells
        new_cash = cash + sells - buys - fee
        after = new_cash + float(new_shares @ end)
        close_nav = new_cash + float(new_shares @ closes[i])
        stock_pnl = new_shares * (end - start)
        gross_pnl = float(stock_pnl.sum())
        post_fee_nav = before - fee
        actual_weights = new_shares * start / post_fee_nav
        assert np.min(new_shares) >= -1e-12
        assert new_cash >= -1e-7 and np.max(actual_weights) <= .3 + 1e-12
        assert row["fee_rate"] == .001
        assert row["execution_price_substituted"] is False
        assert row["execution_stale_assets"] == row["endpoint_stale_assets"] == []
        assert row["action"] == "TRADE" and row["reason"] == "registered_target"
        expected_shares = np.asarray(row["target_weights"]) * post_fee_nav / start
        expected_marks = values["valuation_points"][1 + 2 * i:3 + 2 * i]
        errors["shares"] = max(errors["shares"], float(np.max(np.abs(expected_shares - new_shares))))
        errors["weights"] = max(errors["weights"], float(np.max(np.abs(actual_weights - row["target_weights"]))))
        errors["cash"] = max(errors["cash"], abs(new_cash - row["cash"]))
        errors["fee"] = max(errors["fee"], abs(fee - row["fee"]))
        errors["notional"] = max(errors["notional"], abs(traded - row["traded_notional"]))
        errors["nav"] = max(errors["nav"], abs(before - row["nav_before"]), abs(after - row["nav_after_period"]), abs(close_nav - expected_marks[0]["nav"]), abs(after - expected_marks[1]["nav"]))
        errors["daily_identity"] = max(errors["daily_identity"], abs((after - before) - (gross_pnl - fee)))
        nav_marks.extend((close_nav, after))
        period_returns.append(after / before - 1)
        turnovers.append(traded / before)
        cash_weights.append(new_cash / post_fee_nav)
        by_symbol += stock_pnl
        fees_by_symbol += fee_by_stock
        daily.append({"session": row["session"], "holding_price_pnl_usd": gross_pnl, "fee_usd": fee, "net_pnl_usd": after - before, "buys_usd": buys, "sells_usd": sells, "cash_weight": new_cash / post_fee_nav})
        cash, shares = new_cash, new_shares
    nav_marks = np.asarray(nav_marks)
    period_returns = np.asarray(period_returns)
    metrics = {"cumulative_return": float(nav_marks[-1] / 1000000 - 1), "sharpe_ratio": float(math.sqrt(252) * period_returns.mean() / period_returns.std(ddof=1)), "maximum_drawdown": float(np.max(1 - nav_marks / np.maximum.accumulate(nav_marks))), "turnover": float(np.mean(turnovers))}
    for expected in (values["metrics"], result["results"][0]["validation"], prior_audit["verified_metrics"][result["results"][0]["model"]]):
        errors["metrics"] = max(errors["metrics"], max(abs(metrics[key] - expected[key]) for key in metrics))
    assert max(errors.values()) < 1e-7
    assert errors["metrics"] < 1e-10 and errors["weights"] < 1e-12
    gross = float(by_symbol.sum())
    fee_sum = sum(row["fee_usd"] for row in daily)
    net = float(nav_marks[-1] - nav_marks[0])
    identity_error = abs(gross - fee_sum - net)
    assert identity_error < 1e-7
    return {"job_id": job.name, "seed": result["seed"], "arm": job.name.split("_seed_")[0], "periods": len(days), "metrics": metrics, "holding_price_pnl_usd": gross, "fee_usd": fee_sum, "net_pnl_usd": net, "buys_usd": sum(r["buys_usd"] for r in daily), "sells_usd": sum(r["sells_usd"] for r in daily), "cash_weight_arithmetic_mean": float(np.mean(cash_weights)), "identity_error_usd": identity_error, "maximum_errors": errors, "input_artifacts": {name: artifact(job / name) for name in ("results.json", "ledger.json", "metrics_input.json", "preregister.json", "independent-audit.json", "train_only_scaler.joblib")}, "symbol_holding_price_pnl_usd": dict(zip(symbols, map(float, by_symbol))), "symbol_fee_usd": dict(zip(symbols, map(float, fees_by_symbol))), "daily": daily}, prereg


def main():
    hypothesis_path = HERE.parents[1] / "hypothesis.json"
    hypothesis_artifact = artifact(hypothesis_path)
    assert hypothesis_artifact["sha256"] == "b0aba25dba908229d986323a668a2daeb50bf8db3e16594d44d9ed84bf52b59d"
    hypothesis = read(hypothesis_path)
    assert hypothesis["status"] == "research_only"
    assert tuple(hypothesis["seeds"]) == SEEDS
    for source in hypothesis["preregistration"]["input_artifacts"]:
        assert digest(source["path"]) == source["sha256"]
    data_path = LAB / "challenger-pilot/data.npz"
    manifest_path = LAB / "challenger-pilot/data-manifest.json"
    raw_path = PROJECT / "source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet"
    lineage = {"data": artifact(data_path), "manifest": artifact(manifest_path), "raw": artifact(raw_path)}
    manifest = read(manifest_path)
    assert manifest["official_raw_only"] is True and manifest["raw_sha256"] == lineage["raw"]["sha256"]
    z = np.load(data_path, allow_pickle=False)
    train, valid = z["train"], z["valid"]
    train_ends, valid_ends = z["target_end"][train], z["target_end"][valid]
    train_origins, valid_origins = z["decision_time"][train], z["decision_time"][valid]
    assert all(str(x).startswith("2024-") for x in valid_ends)
    assert str(max(train_ends)).startswith("2023-")
    assert max(train_ends) < min(valid_origins)
    active = train | valid
    assert np.all(z["source_end"][active] < z["decision_time"][active])
    assert np.all(z["decision_time"][active] < z["execution_time"][active])
    assert np.all(z["execution_time"][active] < z["target_end"][active])
    indexes = z["calendar_index"][valid]
    calendar = z["calendar_dates"]
    days = list(map(str, calendar[indexes]))
    prices = [(z["calendar_open"][i].astype(float), z["calendar_open"][i + 1].astype(float)) for i in indexes]
    closes = z["calendar_last_close"][indexes].astype(float)
    symbols = list(map(str, z["symbols"]))
    train_flat = z["X"][train].reshape(-1, 18).astype(float)
    scaler_mean, scaler_variance = train_flat.mean(0), train_flat.var(0)
    prior_decision = read(PREVIOUS / "decision.json")
    for source in prior_decision["result_artifacts"]:
        assert digest(source["path"]) == source["sha256"]
    jobs = []
    for seed in SEEDS:
        for arm in ("control", "downside"):
            job = WORKERS / (arm + "_seed_" + str(seed))
            info, prereg = audit(job, prices, closes, days, symbols)
            for key in lineage:
                assert prereg[key + "_sha256"] == lineage[key]["sha256"]
            scaler_bundle = joblib.load(job / "train_only_scaler.joblib")
            scaler = scaler_bundle["scaler"]
            mean_error = float(np.max(np.abs(scaler.mean_ - scaler_mean)))
            variance_error = float(np.max(np.abs(scaler.var_ - scaler_variance)))
            assert mean_error < 1e-12 and variance_error < 1e-10
            assert scaler_bundle["fit_label_end"] == str(max(train_ends))
            assert int(scaler.n_samples_seen_) == len(train_flat)
            info["scaler_check"] = {"fit_label_end": scaler_bundle["fit_label_end"], "samples": int(scaler.n_samples_seen_), "mean_error": mean_error, "variance_error": variance_error}
            jobs.append(info)
    pairs = []
    for seed in SEEDS:
        a = next(j for j in jobs if j["seed"] == seed and j["arm"] == "control")
        b = next(j for j in jobs if j["seed"] == seed and j["arm"] == "downside")
        net = b["net_pnl_usd"] - a["net_pnl_usd"]
        gross = b["holding_price_pnl_usd"] - a["holding_price_pnl_usd"]
        fee = b["fee_usd"] - a["fee_usd"]
        assert abs(net - (gross - fee)) < 1e-7
        monthly = {}
        daily = []
        for x, y in zip(a["daily"], b["daily"]):
            delta = {"session": x["session"], "holding_price_pnl_delta_usd": y["holding_price_pnl_usd"] - x["holding_price_pnl_usd"], "fee_delta_usd": y["fee_usd"] - x["fee_usd"], "net_pnl_delta_usd": y["net_pnl_usd"] - x["net_pnl_usd"]}
            daily.append(delta)
            month = x["session"][:7]
            if month not in monthly:
                monthly[month] = {key: 0.0 for key in delta if key != "session"}
            for key in monthly[month]:
                monthly[month][key] += delta[key]
        symbol_delta = {s: b["symbol_holding_price_pnl_usd"][s] - a["symbol_holding_price_pnl_usd"][s] for s in symbols}
        assert abs(sum(symbol_delta.values()) - gross) < 1e-7
        pairs.append({"seed": seed, "net_pnl_delta_usd": net, "holding_price_pnl_delta_usd": gross, "fee_delta_usd": fee, "return_delta_fraction": net / 1000000, "fee_share_of_net_shortfall": fee / (-net) if net < 0 else None, "holding_price_pnl_share_of_net_shortfall": (-gross) / (-net) if net < 0 else None, "identity_error_usd": abs(net - (gross - fee)), "prediction_met": bool(gross < 0 and net < 0 and (-gross) / (-net) > .5), "metric_delta": {k: b["metrics"][k] - a["metrics"][k] for k in a["metrics"]}, "cash_weight_mean_delta": b["cash_weight_arithmetic_mean"] - a["cash_weight_arithmetic_mean"], "symbol_holding_price_pnl_delta_usd": symbol_delta, "monthly": monthly, "daily": daily})
    report = {"cycle_id": "20261011T055809Z-3", "status": "PASS", "checked_at": datetime.now(timezone.utc).isoformat(), "method": "기존2024 원장 주식수 변화와 파생가격에서 매수·매도·양방향수수료·현금·NAV·네지표를 별도NumPy 수식으로 재계산했다. 보유가격손익은 거래후 주식수와 현재/다음 native개장 가격차의 곱이다. 계좌엔진·이전감사함수·학습·추론을 호출하지 않았다.", "unit": "fraction", "currency": "USD", "script": artifact(HERE), "input_lineage": lineage, "previous_artifacts": {name: artifact(PREVIOUS / (name + ".json")) for name in ("decision", "hypothesis", "paired-results", "validation-execution-audit")}, "input_cutoffs": {"train_samples": int(train.sum()), "development_samples": int(valid.sum()), "train_last_label_end": str(max(train_ends)), "development_first_origin": str(min(valid_origins)), "development_last_label_end": str(max(valid_ends)), "source_before_decision": True, "purged_split_boundary": True}, "jobs": jobs, "pairs": pairs, "total_recomputed_periods": sum(j["periods"] for j in jobs), "new_training_jobs": 0, "new_model_inferences": 0, "new_test_evaluations": 0, "prediction_met_all_seeds": all(p["prediction_met"] for p in pairs), "interpretation": "추가수수료와 보유가격손익 차이는 실현 경로의 회계분해이며 수수료 제거 반사실이나 특정 목적항·종목의 인과효과가 아니다. 가격손익에도 수수료로 줄어든 후속 투자규모 효과가 포함된다.", "limitations": ["2024 개발자료 재진단이며 독립 통계표본·공식순위·미관측일반화가 아니다.", "이번 독립 검산은 기존6모델 원장을 대상으로 하며 신규GPU실행 및 신규학습 성과가 없다.", "2026공개 archive의 과거 available_at·수정 버전·기업행위·bar완료시점은 확인되지 않았다.", "전체원본 보존 전후가드는 부모담당이며 지정입력·직전결과 SHA는 이 검사에서 독립 확인했다.", "개발구간을 반복 열람한 사후 진단이므로 예측 충족을 새 일반화 증거로 쓰지 않는다."]}
    report["reviewed_hypothesis"] = hypothesis_artifact
    report["reviewed_hypothesis_sha256"] = hypothesis_artifact["sha256"]
    report["initial_nav_usd"] = 1000000
    report["sign_convention"] = "모든 차이는 downside−control이다. 추가수수료의 양수는 순자산에 음수로 기여한다."
    for pair in report["pairs"]:
        pair["holding_price_pnl_delta_initial_nav_fraction"] = pair["holding_price_pnl_delta_usd"] / 1000000
        pair["fee_delta_initial_nav_fraction"] = pair["fee_delta_usd"] / 1000000
        pair["net_pnl_delta_initial_nav_fraction"] = pair["net_pnl_delta_usd"] / 1000000
        pair["holding_price_pnl_delta_fraction"] = pair["holding_price_pnl_delta_initial_nav_fraction"]
        pair["fee_delta_fraction"] = pair["fee_delta_initial_nav_fraction"]
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
