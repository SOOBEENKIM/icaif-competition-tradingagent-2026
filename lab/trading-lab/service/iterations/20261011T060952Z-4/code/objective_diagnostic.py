"""기존 선택모델의 훈련 비중만 산술 분해한다. 학습·추론·계좌 재평가는 없다."""
import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve()
ITERATION = HERE.parent.parent
LAB = HERE.parents[4]
PROJECT = LAB.parents[1]
CYCLE_ID = "20261011T060952Z-4"
HYPOTHESIS_SHA256 = "121d58553a6488fbee0649f09652d574df6ec24d05c4da00ed9e3db84052b28b"
PREVIOUS_ID = "20261011T054359Z-2"
SEEDS = (20261010, 20261011, 20261012)
ARMS = {"control": 0.0, "downside": 2.5}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def artifact(path):
    return {"path": str(Path(path).resolve()), "sha256": digest(path)}


def read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "JSON 중복 필드가 있습니다.")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs)


def atomic_write(path, value):
    require(path.parent == ITERATION, "출력은 이번 반복의 기록 폴더 안이어야 합니다.")
    require(not path.exists(), "기존 진단 출력을 덮어쓰지 않습니다.")
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=".objective-diagnostic-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        require(not path.exists(), "기존 진단 출력을 덮어쓰지 않습니다.")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def decompose(weights, returns, prices, downside):
    require(weights.shape == (708, 31), "훈련 비중 차원이 계약과 다릅니다.")
    require(returns.shape == prices.shape == (708, 30), "훈련 자료 차원이 계약과 다릅니다.")
    require(np.isfinite(weights).all() and np.isfinite(returns).all() and np.isfinite(prices).all(), "훈련 값이 비유한 값입니다.")
    require((prices > 0).all(), "훈련 가격이 양수가 아닙니다.")
    require(np.min(weights) >= 0 and np.max(weights[:, :30]) <= .3 + 1e-12, "장기전용 또는 종목 상한을 위반했습니다.")
    require(np.max(np.abs(weights.sum(axis=1) - 1)) <= 1e-12, "현금 포함 비중 합이 1과 다릅니다.")
    previous_stocks = np.vstack((np.zeros((1, 30)), weights[:-1, :30]))
    previous_cash = np.concatenate(([1.0], weights[:-1, 30]))
    relative_price = np.ones_like(prices)
    relative_price[1:] = prices[1:] / prices[:-1]
    marked = previous_stocks * relative_price
    denominator = previous_cash + marked.sum(axis=1)
    before = marked / np.maximum(denominator[:, None], 1e-6)
    turnover = np.abs(weights[:, :30] - before).sum(axis=1)
    gross = (weights[:, :30] * returns).sum(axis=1)
    surrogate_fee = .001 * turnover
    net = gross - surrogate_fee
    variance = float(np.var(net, ddof=0))
    downside_moment = float(np.mean(np.minimum(net, 0) ** 2))
    gross_mean = float(gross.mean())
    fee_mean = float(surrogate_fee.mean())
    net_mean = float(net.mean())
    variance_penalty = 2.5 * variance
    turnover_penalty = .001 * float(turnover.mean())
    downside_penalty = downside * downside_moment
    utility = net_mean - variance_penalty - turnover_penalty - downside_penalty
    expanded = gross_mean - fee_mean - variance_penalty - turnover_penalty - downside_penalty
    components = {
        "gross_return_mean": gross_mean,
        "surrogate_fee_mean": fee_mean,
        "net_return_mean": net_mean,
        "net_return_population_variance": variance,
        "turnover_mean": float(turnover.mean()),
        "downside_second_moment": downside_moment,
        "variance_penalty": variance_penalty,
        "turnover_regularization_penalty": turnover_penalty,
        "downside_penalty": downside_penalty,
        "utility": utility,
        "scaled_loss": -10000.0 * utility,
        "cash_weight_mean": float(weights[:, 30].mean()),
        "initial_turnover": float(turnover[0]),
    }
    errors = {
        "net_mean_identity": abs(net_mean - (gross_mean - fee_mean)),
        "utility_identity": abs(utility - expanded),
        "initial_turnover_identity": abs(float(turnover[0]) - float(weights[0, :30].sum())),
    }
    require(all(np.isfinite(value) for value in components.values()), "목적항에 비유한 값이 있습니다.")
    require(max(errors.values()) <= 1e-10, "목적항 항등식 오차가 허용치를 초과합니다.")
    return components, errors


def main():
    parser = argparse.ArgumentParser(description="저장 훈련 비중의 목적항 산술 진단")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output_path = Path(args.output).resolve()
    hypothesis_path = ITERATION / "hypothesis.json"
    require(digest(hypothesis_path) == HYPOTHESIS_SHA256, "확정 가설 해시가 다릅니다.")
    hypothesis = read(hypothesis_path)
    require(hypothesis["iteration_id"] == CYCLE_ID and hypothesis["status"] == "research_only", "반복 또는 연구 전용 상태가 다릅니다.")
    require(tuple(hypothesis["seeds"]) == SEEDS, "등록 시드가 다릅니다.")
    registered = hypothesis["preregistration"]["input_artifacts"]
    require(len(registered) == 34, "등록 입력 수가 34개와 다릅니다.")
    verified = {}
    for entry in registered:
        source = Path(entry["path"]).resolve()
        require(source.is_relative_to(PROJECT), "입력이 프로젝트 밖입니다.")
        actual = artifact(source)
        require(actual["sha256"] == entry["sha256"], "등록 입력 해시가 다릅니다: " + source.name)
        require(str(source) not in verified, "등록 입력 경로가 중복입니다.")
        verified[str(source)] = actual
    data_path = LAB / "challenger-pilot/data.npz"
    manifest_path = LAB / "challenger-pilot/data-manifest.json"
    manifest = read(manifest_path)
    require(manifest["official_raw_only"] is True, "공식 raw-only 계보가 아닙니다.")
    require(manifest["dataset_sha256"] == digest(data_path), "manifest 자료 해시가 다릅니다.")
    with np.load(data_path, allow_pickle=False) as data:
        train = data["train"]
        require(train.dtype == np.bool_ and int(train.sum()) == 708, "훈련 마스크 또는 개수가 다릅니다.")
        origins = data["decision_time"][train].astype(str)
        ends = data["target_end"][train].astype(str)
        sources = data["source_end"][train].astype(str)
        executions = data["execution_time"][train].astype(str)
        returns = data["returns"][train].astype(np.float64)
        prices = data["current_open"][train].astype(np.float64)
        require(np.all(origins < "2024") and np.all(ends < "2024"), "훈련 마스크가 2024 이후를 포함합니다.")
        require(max(ends) <= hypothesis["preregistration"]["train_label_end_upper_bound"], "훈련 라벨 경계를 넘었습니다.")
        require(np.all(sources < origins) and np.all(origins < executions) and np.all(executions < ends), "훈련 자료 시각 순서가 다릅니다.")
        require(np.all(origins[1:] > origins[:-1]), "훈련 자료가 시간 순서가 아닙니다.")
    jobs = []
    workers = PROJECT / "runs/remote" / PREVIOUS_ID / "workers"
    source_code = LAB / "service/iterations" / PREVIOUS_ID / "code"
    for arm, downside in ARMS.items():
        for seed in SEEDS:
            job = workers / (arm + "_seed_" + str(seed))
            prereg = read(job / "preregister.json")
            result = read(job / "results.json")
            prior = read(job / "independent-audit.json")
            history = read(job / "history.json")
            require(result["status"] == "COMPLETED" and prior["status"] == "PASS", "이전 실행 또는 감사가 완료되지 않았습니다.")
            for document in (prereg, result, prior):
                require(document["run_id"] == PREVIOUS_ID and document["job_id"] == job.name and document["seed"] == seed, "이전 run/job/seed 연결이 다릅니다.")
                require(document["evaluation_split"] == "validation" and document["paid_api_krw"] == 0, "이전 평가 또는 비용 계약이 다릅니다.")
            require(result["test_evaluations"] == prior["test_evaluations"] == 0, "이전 시험 실행 기록이 있습니다.")
            require(result["selection_used_test"] is False and prior["selection_used_test"] is False and prereg["test_evaluation_authorized"] is False, "시험 보호 기록이 다릅니다.")
            require(prereg["penalty"] == prereg["evaluation_fee"] == prereg["turnover_regularization"] == .001 and prereg["downside_coefficient"] == downside, "등록 목적 계수가 다릅니다.")
            require(result["penalty"] == result["turnover_regularization"] == .001 and result["downside_coefficient"] == downside, "결과 목적 계수가 다릅니다.")
            require(prereg["분할"]["train"] == {"samples": 708, "first_origin": origins[0], "last_target": ends[-1]}, "이전 훈련 분할 기록이 다릅니다.")
            require(prereg["data_sha256"] == prior["data_sha256"] == digest(data_path), "이전 자료 해시 연결이 다릅니다.")
            require(prereg["manifest_sha256"] == prior["manifest_sha256"] == digest(manifest_path), "이전 manifest 해시 연결이 다릅니다.")
            require(prereg["raw_sha256"] == manifest["raw_sha256"], "이전 raw 계보 해시 연결이 다릅니다.")
            for filename in ("model_core.py", "train.py"):
                require(prereg["code_sha256"][filename] == prior["code_sha256"][filename] == digest(source_code / filename), "이전 코드 해시 연결이 다릅니다.")
            for filename in ("results.json", "preregister.json", "history.json", "targets.npy", "ledger.json"):
                require(prior["input_sha256"][filename] == digest(job / filename), "이전 감사 입력 해시 연결이 다릅니다.")
            saved = np.load(job / "targets.npy", mmap_mode="r", allow_pickle=False)
            require(saved.shape == (len(train), 31), "저장 비중 전체 차원이 다릅니다.")
            weights = np.asarray(saved[train], dtype=np.float64)
            components, errors = decompose(weights, returns, prices, downside)
            model_result = result["results"][0]
            selected_epoch = model_result["selected_epoch"]
            selected_history = [row for row in history if row["epoch"] == selected_epoch]
            require(len(selected_history) == 1, "선택 epoch의 이력 연결이 없습니다.")
            jobs.append({
                "job_id": job.name, "seed": seed, "arm": arm,
                "train_samples": len(weights), "selected_epoch": selected_epoch,
                "components": components, "identity_errors": errors,
                "constraints": {"long_only": True, "stock_count": 30, "stock_cap": .3, "includes_cash": True, "initial_position": "전액 현금", "evaluation_fee": .001, "paid_api_krw": 0},
                "coefficients": {"penalty": .001, "variance_coefficient": 2.5, "turnover_regularization": .001, "downside_coefficient": downside},
                "history_fields": sorted({key for row in history for key in row}),
                "history_component_records_available": False,
                "history_loss_timing": "optimizer.step 이전이며 저장 선택모델은 이후 상태이다.",
                "selected_history_train_loss": selected_history[0]["train_loss"],
                "history_loss_equality_checked": "미실행",
                "input_artifacts": {name: artifact(job / name) for name in ("targets.npy", "history.json", "preregister.json", "results.json", "independent-audit.json")},
                "prior_accounting_audit": {"status": prior["status"], "artifact": artifact(job / "independent-audit.json"), "ledger": artifact(job / "ledger.json"), "new_accounting_execution": False},
            })
    pairs = []
    for seed in SEEDS:
        control = next(job for job in jobs if job["seed"] == seed and job["arm"] == "control")
        downside = next(job for job in jobs if job["seed"] == seed and job["arm"] == "downside")
        pairs.append({"seed": seed, "sign_convention": "downside−control", "component_differences": {key: downside["components"][key] - control["components"][key] for key in control["components"]}})
    report = {
        "cycle_id": CYCLE_ID, "status": "COMPLETED", "checked_at": datetime.now(timezone.utc).isoformat(),
        "method": "저장 선택모델의 훈련 비중·수익·가격을 NumPy float64로 산술 분해했다. 모델·계좌 함수를 호출하지 않았다.",
        "scope": "2024로 선택된 모델의 2023년까지 훈련 출력에 대한 사후 기술 통계",
        "hypothesis": artifact(hypothesis_path), "script": artifact(HERE),
        "registered_input_count": len(verified), "verified_inputs": list(verified.values()),
        "train_cutoffs": {"samples": 708, "first_origin": origins[0], "last_origin": origins[-1], "last_target_end": ends[-1], "source_before_decision": True, "label_end_before_2024": True},
        "jobs": jobs, "pairs": pairs,
        "component_unit": "기간별 수익은 fraction, 분산과 하방2차모멘트는 fraction의 제곱, scaled_loss는−10000×utility",
        "identity_check": "PASS", "independent_component_check": "미실행",
        "new_training_jobs": 0, "new_model_inferences": 0, "new_policy_evaluations": 0,
        "test_evaluations": 0, "paid_api_krw": 0, "improved": False,
        "limitations": hypothesis["preregistration"]["limitations"] + ["수수료 항은 이전 목표비중 기반 훈련근사이며 정확 계좌 수수료가 아니다.", "같은 NumPy 식 안의 항등식 검사는 독립 검증이 아니다. 독립 산술 검토는 별도 담당 결과로 연결한다.", "저장 자료의 float64 정밀도를 사용했으며 원 학습의 float32 입력·연산 또는 sanitize 전 값을 복원하지 않았다."],
    }
    atomic_write(output_path, report)
    print(json.dumps({"상태": "완료", "출력": str(output_path), "sha256": digest(output_path), "작업수": len(jobs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
