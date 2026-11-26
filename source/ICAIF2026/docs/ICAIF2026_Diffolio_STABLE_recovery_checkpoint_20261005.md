# Diffolio/STABLE 실행 복구 체크포인트

이는 금융 비교 완료 보고서가 아니다.

{
  "phase": "FIRST_DIFFOLIO_FIT_RUNNING",
  "updated_utc": "2026-10-04T16:09:48.555774+00:00",
  "actual": {
    "fits": 1,
    "accounts": 0,
    "origins": 3,
    "workers": 8,
    "active_seconds": 4074.965599459073
  },
  "conservative_active_seconds_at_check": 4120.408300459079,
  "comparison_complete": false,
  "current_fit": {
    "utc": "2026-10-04T16:09:04.343363+00:00",
    "pid": 4888,
    "name": "D",
    "seed": 20261004,
    "year": 2023,
    "rows": 749,
    "max_label_end": "2023-12-29",
    "steps": 100000,
    "batch": 32,
    "device": "mps"
  },
  "latest_fit_progress": {
    "step": 1401,
    "noise_mse": 0.3763059377670288,
    "regularizer": -0.8494412899017334,
    "total_loss": 0.33383387327194214,
    "gradient_norm": 4.056992053985596,
    "lr": 9.999597205514297e-05,
    "seconds": 44.0205879159912
  },
  "terminal_session_id": 79764,
  "locks": {
    "heavy.lock": "LOCKED",
    "budget.lock": "UNLOCKED"
  },
  "review_workers_completed": 8,
  "review_workers_active": 0,
  "path_mixing_fixed": true,
  "independent_pre_review": "APPROVE",
  "approved_input_digest": "498f55ac24208d3f9eb80f6a71555d5e18e43e22c0e696d516b5ef538736febf",
  "independent_verifier_sha256": "340f349df23d9222a9b13a6dd4ee6c9e9c43536999dee37d44e78e309d339910",
  "original_raw_sha256": "d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a",
  "next": "Do not rerun currentfit. Monitor PID4888/session79764; after completion perform remaining D/S 2024 fits and accounts, freeze, mandatory2025 refits/evaluation, independentverification and finalreviews.",
  "blocker": null,
  "financial_llm_calls": 0,
  "original_cycle27_reexecuted": false
}

재개 시 status·원장·PID·잠금·완료 파일을 확인한다. 진행 중 또는 완료된 fit을 재실행하지 않는다. 원문은 experiments/research_diffolio_stable_v1_20261005/execution_instruction.txt이며, 남은 원문은 instruction_remaining_tail.txt에 보존했다.
