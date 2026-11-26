"""이번 여섯 CUDA 작업을 읽어 독립 회계와 사전등록 예측을 검산한다. 학습 실행 없음."""
import json
import os
import runpy
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np


HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE / "validation-recompute.py"))
digest, artifact, read, calculate = [base[n] for n in ("digest", "artifact", "read", "calculate")]
assert digest(HERE / "validation-recompute.py") == "b7b8327e36ba2ddfabe93b597029858b99943b55f84cb2ac82c4b63f83579b92"
assert digest(HERE / "validation-diagnostics.json") == "b2edb566e1b369ac4cb679d7559a9a4b01e5c8b1b8b3c38adaebe136f18782cb"
lab = HERE.parents[2]
project = lab.parents[1]
run_root = project / "runs/remote/20261011T054359Z-2"
code = HERE / "code"
hypothesis = read(HERE / "hypothesis-preregistered.json")
implementation = read(HERE / "implementation.json")
expected_code = hypothesis["preregistration"]["code_hashes"]
assert expected_code == implementation["code_bundle"]["code_hashes"]
assert expected_code == {p.name: digest(p) for p in sorted(code.glob("*.py"))} | {"origin-snapshot.json": digest(code / "origin-snapshot.json")}
for name in ("common_daily_replay.py", "origin-snapshot.json", "audit.py", "runtime_config.py", "launch_job.py"):
    assert (code / name).read_bytes() == (lab / "remote-runtime" / name).read_bytes()
data_path = lab / "challenger-pilot/data.npz"
z = np.load(data_path, allow_pickle=False)
train, valid = z["train"], z["valid"]
active = train | valid
assert np.all(z["source_end"][active] < z["decision_time"][active])
assert np.all(z["decision_time"][active] < z["execution_time"][active])
assert np.all(z["execution_time"][active] < z["target_end"][active])
assert max(z["target_end"][train]) < min(z["decision_time"][valid])
assert max(z["target_end"][train]).startswith("2023-")
assert all(str(v).startswith("2024-") for v in z["target_end"][valid])
input_lineage = {"data": artifact(data_path), "manifest": artifact(lab / "challenger-pilot/data-manifest.json"), "raw": artifact(project / "source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet")}
for reference in hypothesis["preregistration"]["input_artifacts"]:
    assert digest(reference["path"]) == reference["sha256"]
flat = z["X"][train].reshape(-1, 18).astype(float)
expected_mean, expected_var = flat.mean(0), flat.var(0)
jobs = []
for plan in hypothesis["execution_plan"]:
    job = run_root / "workers" / plan["job_id"]
    result = read(job / "results.json")
    prereg = read(job / "preregister.json")
    audit = read(job / "independent-audit.json")
    launch = read(run_root / "launches" / job.name / "state.json")
    smoke = read(job / "device-smoke.json")
    assert result["status"] == "COMPLETED" and result["actual_training_started"] is True
    assert result["evaluation_split"] == "validation" and result["test_evaluations"] == 0 and result["selection_used_test"] is False and result["paid_api_krw"] == 0
    assert result["seed"] == prereg["seed"] == plan["seed"]
    assert result["downside_coefficient"] == prereg["downside_coefficient"] == plan["downside_coefficient"]
    assert result["turnover_regularization"] == prereg["turnover_regularization"] == .001
    assert result["penalty"] == prereg["penalty"] == .001 and prereg["evaluation_fee"] == .001
    assert launch["status"] == "COMPLETED" and launch["exit_code"] == 0 and launch["elapsed_seconds"] <= 600
    assert launch["physical_gpu"] == plan["gpu"]
    assert result["device"] == prereg["device"] == smoke["device"] == "cuda:0"
    assert smoke["status"] == "PASS" and smoke["max_cpu_gpu_output_delta"] < 2e-5
    assert audit["status"] == "PASS" and audit["run_id"] == result["run_id"] and audit["job_id"] == job.name
    assert audit["evaluation_split"] == "validation" and audit["test_evaluations"] == 0 and audit["selection_used_test"] is False
    assert prereg["training_code_root"] == str(code) == audit["training_code_root"]
    assert prereg["code_sha256"] == audit["code_sha256"] == {k: v for k, v in expected_code.items() if k.endswith(".py")}
    for key in ("data", "manifest", "raw"):
        assert prereg[key + "_sha256"] == input_lineage[key]["sha256"]
    for filename, expected in audit["input_sha256"].items():
        assert digest(job / filename) == expected
    for filename in ("results.json", "ledger.json"):
        assert audit["input_sha256"][filename] == digest(job / filename)
    values = {"model": read(job / "metrics_input.json"), "cash": read(job / "control_cash.json"), "equal31": read(job / "control_equal31.json")}
    assert read(job / "ledger.json") == values["model"]["ledger"]
    checked = {name: calculate(value, z) for name, value in values.items()}
    for name, row in zip(("model", "cash", "equal31"), result["results"]):
        expected = audit["verified_metrics"][row["model"]]
        assert all(abs(checked[name]["metrics"][k] - row["validation"][k]) < 1e-10 and abs(checked[name]["metrics"][k] - expected[k]) < 1e-10 for k in expected)
    scaler_bundle = joblib.load(job / "train_only_scaler.joblib")
    scaler = scaler_bundle["scaler"]
    mean_error = float(np.max(np.abs(scaler.mean_ - expected_mean)))
    variance_error = float(np.max(np.abs(scaler.var_ - expected_var)))
    assert mean_error < 1e-12 and variance_error < 1e-10 and int(scaler.n_samples_seen_) == len(flat)
    assert scaler_bundle["fit_label_end"] == str(max(z["target_end"][train]))
    targets = np.load(job / "targets.npy", allow_pickle=False)
    assert np.isfinite(targets).all() and targets.shape == (len(train), 31)
    assert np.array_equal(targets[z["test"]], np.c_[np.zeros((int(z["test"].sum()), 30)), np.ones(int(z["test"].sum()))])
    ci = {str(day): i for i, day in enumerate(z["dates"])}
    for row in values["model"]["ledger"]:
        assert np.array_equal(np.array(row["target_weights"]), targets[ci[row["session"]], :30])
    previous = project / "runs/remote/20261011T052918Z-1/workers" / ("regularized_seed_" + str(plan["seed"])) / "ledger.json"
    baseline_identical = digest(previous) == digest(job / "ledger.json") if plan["arm"] == "control" else None
    if plan["arm"] == "control":
        assert baseline_identical
    jobs.append({"job_id": job.name, "seed": plan["seed"], "arm": plan["arm"], "downside_coefficient": plan["downside_coefficient"], "accounting": checked, "scaler_mean_error": mean_error, "scaler_variance_error": variance_error, "scaler_samples": int(scaler.n_samples_seen_), "selected_epoch": result["results"][0]["selected_epoch"], "epochs_completed": result["results"][0]["epochs_completed"], "device": result["device"], "physical_gpu": launch["physical_gpu"], "gpu_uuid": prereg["GPU배타잠금"]["gpu_uuid"], "worker_pid": launch["worker_pid"], "wrapper_elapsed_seconds": launch["elapsed_seconds"], "input_sha256": audit["input_sha256"], "artifacts": {name: artifact(job / name) for name in ("results.json", "ledger.json", "independent-audit.json", "model.pt", "preregister.json")}, "same_bundle_audit": {"status": audit["status"], "max_saved_model_cpu_target_delta": audit["max_saved_model_cpu_target_delta"]}, "control_identical_previous_regularized_ledger": baseline_identical, "test_targets_remain_cash": True})
assert len(jobs) == 6
by_id = {j["job_id"]: j for j in jobs}
pairs = []
for seed in hypothesis["seeds"]:
    control = by_id["control_seed_" + str(seed)]
    treatment = by_id["downside_seed_" + str(seed)]
    a, b = control["accounting"]["model"], treatment["accounting"]["model"]
    delta = {k: b["metrics"][k] - a["metrics"][k] for k in a["metrics"]}
    downside_delta = b["downside_second_moment"] - a["downside_second_moment"]
    equal = treatment["accounting"]["equal31"]["metrics"]
    signs = {"cumulative_return": 1, "sharpe_ratio": 1, "maximum_drawdown": -1, "turnover": -1}
    signed_equal = [signs[k] * (b["metrics"][k] - equal[k]) for k in signs]
    improved = all(v >= -1e-12 for v in signed_equal) and any(v > 1e-12 for v in signed_equal)
    pairs.append({"seed": seed, "metric_delta_treatment_minus_control": delta, "control_downside_second_moment": a["downside_second_moment"], "treatment_downside_second_moment": b["downside_second_moment"], "downside_second_moment_delta": downside_delta, "prediction_1_met": downside_delta < -1e-12, "prediction_2_met": delta["maximum_drawdown"] < -1e-12, "equal31_pareto_improved": improved, "fee_usd_delta": b["fees_usd"] - a["fees_usd"]})
report = {"cycle_id": "20261011T054359Z-2", "status": "PASS", "checked_at": datetime.now(timezone.utc).isoformat(), "method": "저장 주식변화와 원본 파생가격에서 매수·매도금액, 양방향 .001 수수료, 현금, NAV, 4지표를 독립 NumPy 수식으로 재계산했다. 고정 계좌 엔진을 호출하지 않았다.", "script": artifact(__file__), "accounting_script": artifact(HERE / "validation-recompute.py"), "preregistered_hypothesis": artifact(HERE / "hypothesis-preregistered.json"), "input_lineage": input_lineage, "code_hashes": expected_code, "input_cutoffs": {"train_samples": int(train.sum()), "development_samples": int(valid.sum()), "train_last_label_end": str(max(z["target_end"][train])), "development_first_origin": str(min(z["decision_time"][valid])), "development_last_label_end": str(max(z["target_end"][valid])), "source_before_decision": True, "purged_split_boundary": True}, "jobs": jobs, "pairs": pairs, "all_registered_jobs_completed": True, "total_accounting_periods": sum(v["periods"] for j in jobs for v in j["accounting"].values()), "prediction_1_met_all_seeds": all(x["prediction_1_met"] for x in pairs), "prediction_2_met_all_seeds": all(x["prediction_2_met"] for x in pairs), "improved": next(x["equal31_pareto_improved"] for x in pairs if x["seed"] == hypothesis["preregistration"]["primary_seed"]), "interpretation": "두 사전등록 위험 예측과 네 성능 지표의 우위·상충을 분리한다. 감사 PASS는 회계·입력·저장결과 일치이며 성능 승리가 아니다.", "limitations": ["2024 개발 일별 대용 평가이며 공식 순위·미관측 일반화가 아니다.", "원본 전체 보존 전후 검사는 부모 전담이며 이 보고서는 지정 입력·코드·결과 SHA를 검산했다.", "CPU 모델 재추론은 같은 bundle audit.py의 별도 결과로 확인했고 이 스크립트는 모델을 재학습하지 않았다.", "2025 성과·추론을 실행하지 않았고 저장 test targets가 현금 기본값으로 남아 있음을 확인했다.", "과거 available_at·bar 의미·수정 버전·기업행위 처리 미확인 한계가 남는다."]}
output = HERE / "validation-execution-audit.json"
assert not output.exists()
temp = output.with_name(output.name + ".tmp")
temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
os.replace(temp, output)
print(json.dumps({"artifact": artifact(output), "periods": report["total_accounting_periods"], "prediction_1": report["prediction_1_met_all_seeds"], "prediction_2": report["prediction_2_met_all_seeds"], "pairs": pairs, "improved": report["improved"]}, ensure_ascii=False))
