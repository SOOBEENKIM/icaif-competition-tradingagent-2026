# Diffolio/STABLE 실행 중 체크포인트

전체 금융 비교는 아직 완료되지 않았다. 감독 프로세스가 동일 계약을 계속 실행한다.

{
  "utc": "2026-10-04T17:47:42.378913+00:00",
  "KST": "2026-10-05T02:47:42.378930+09:00",
  "phase": "CORRECTED_DIFFOLIO_FIT_RUNNING",
  "fit_completed": 0,
  "fit_failed_or_interrupted": 1,
  "fit_running": 1,
  "current_fit": {
    "utc": "2026-10-04T17:42:34.268304+00:00",
    "pid": 7685,
    "name": "D",
    "seed": 20261004,
    "year": 2023,
    "rows": 749,
    "max_label_end": "2023-12-29",
    "steps": 100000,
    "batch": 32,
    "device": "mps",
    "source_hashes": {
      "features": "795f22b80a2be02d329cfa7573d9b2ab2540f61b18ccbdfbcac4d3eb50bfcdcd",
      "labels": "babb69067c17a86709c57e2ed92f48c5e8fb7e486437c2e4d8f572105c9cb597",
      "models": "89c33e2d3347ca5253c36bc5451c1c5e9b2932e82d3ae488dab36978b0c96313",
      "train": "e58552cf95b8a194c84ddbe410201f447436092b39e0ab24b1be7e5d7097370e",
      "config": "2aff55d70ad38cf8b2d00dfa402224a81f593f6bc4243e62f6e1a7ad1d6d33eb"
    }
  },
  "current_progress": {
    "step": 7901,
    "noise_mse": 0.2563001215457916,
    "regularizer": -0.8925626873970032,
    "total_loss": 0.21167197823524475,
    "gradient_norm": 0.907926619052887,
    "lr": 9.880619957755151e-05,
    "seconds": 306.83902358298656
  },
  "fit_limit_seconds": 7200,
  "fit_softstop_seconds": 7140,
  "current_fit_elapsed_seconds": 306.83902358298656,
  "actual": {
    "fits": 2,
    "accounts": 4,
    "origins": 3,
    "workers": 8,
    "active_seconds": 13384.960744750068
  },
  "conservative_charged_seconds_including_current_fit": 14000.85500033306,
  "remaining_mandatory_fit_ids": [
    "D_20261004_train2024",
    "D_20261005_train2023",
    "D_20261005_train2024",
    "S_20261004_train2023",
    "S_20261004_train2024",
    "S_20261005_train2023",
    "S_20261005_train2024"
  ],
  "final_account_reservations": 35,
  "final_origin_reservations": 1000,
  "final_worker_reservations": [
    "ds_final_review_20261005/core_review",
    "ds_final_review_20261005/financial_review"
  ],
  "verification_seconds_reserved": 7200,
  "planned_total_fit_attempts": 9,
  "parent_terminal_session": 97720,
  "current_processes": [
    "7673 79614 05:12 .venv-model-comparison/bin/python experiments/research_diffolio_stable_v1_20261005/study.py",
    "7685  7673 05:10 /Users/soobeenkim/Projects/ICAIF2026/.venv-model-comparison/bin/python /Users/soobeenkim/Projects/ICAIF2026/experiments/research_diffolio_stable_v1_20261005/train.py D 20261004 2023"
  ],
  "locks": {
    "heavy.lock": "LOCKED",
    "budget.lock": "UNLOCKED",
    "study.lock": "LOCKED"
  },
  "prior_interruption": {
    "reason": "Informationtimecorrection, intentionalSIGINT; notcapacity/notMPSfailure",
    "old_pid": 4888,
    "old_last_step": 81101,
    "old_elapsed_seconds": 3669.7550593329943,
    "archive": "/Users/soobeenkim/Projects/ICAIF2026/experiments/research_diffolio_stable_v1_20261005/fits/FAILED_unlagged_FF_D_20261004_train2023_attempt1",
    "failed_checkpoint_sha256": "f470febc964a7eadd7ece9df5ca7fba4f003cd7e6a2497afc5cdee0dfb2b5d4a",
    "no_budget_refund": true
  },
  "information_time_correction": {
    "selected_before_first_model_2024_financial_evaluation": true,
    "D_original_10_features_and756period_unchanged": true,
    "assumed_available_at": "monthend+45days; exactpublicreleasedate/latestvintage stillnotcertifiedPIT",
    "D_train_rows": 749,
    "other_model_inputs_unchanged": true,
    "model_architecture_sha256": "89c33e2d3347ca5253c36bc5451c1c5e9b2932e82d3ae488dab36978b0c96313",
    "additional_source_reason": "SameFFpublisher monthlyhistory/revisiondescription needed forfeatureavailabilitypolicy"
  },
  "account_verification": {
    "accounts": 4,
    "baselines": 3,
    "controlled_missingprice_fixture": 1,
    "passed": true,
    "failures": 0,
    "max_error": 2.3283064365386963e-10
  },
  "comparison_complete": false,
  "no_duplicate_active_fit": true,
  "cycle27_reexecuted": false,
  "blocker": null,
  "next": "Controller supervises currentnewfit→Dsecondseed→S2seeds→2024controls/ensemble/operations→freeze→4finalfit2025→allaccountaudit→reserved2reviews; no newapprovalneeded"
}
