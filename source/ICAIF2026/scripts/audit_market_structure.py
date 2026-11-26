"""Reproduce the ICAIF historical panel structure audit; never change raw data.

The seven core labels below describe this file, not the official execution grid.
Early-close dates come from cited NYSE/ICE releases. Bar start/end conventions,
data availability, adjustment and revisions remain organizer questions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

CORE_LABELS = ("09:30", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00")
EARLY_DATES = (
    "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24",
    "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03",
    "2025-11-28", "2025-12-24",
)
SOURCES = {
    "competition": "https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab",
    "kit": "https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/tree/main/starter-kit",
    "nyse_2021_2023": "https://ir.theice.com/press/news-details/2020/NYSE-Group-Announces-2021-2022-and-2023-Holiday-and-Early-Closings-Calendar/default.aspx",
    "nyse_2024_2026": "https://ir.theice.com/press/news-details/2023/NYSE-Group-Announces-2024-2025-and-2026-Holiday-and-Early-Closings-Calendar/default.aspx",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--reference-clone", type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    raw = root / "data/raw/hourly_market_data_2021_2026.parquet"
    original_hash = sha256(raw)
    # Disabling read threads also keeps the small audit usable in restricted shells.
    df = pq.ParquetFile(raw).read(use_threads=False).to_pandas(use_threads=False)
    universe = json.loads((root / "vendor/starter-kit/universe.json").read_text())
    symbols = sorted(symbol for group in universe["sectors"].values() for symbol in group)
    labels = df.timestamp_et.dt.strftime("%H:%M")
    dates = sorted(df.trading_date.unique())
    timestamps = sorted(df.timestamp_et.unique())
    observed = pd.MultiIndex.from_frame(df[["timestamp_et", "ticker"]])

    # This is an observed-time Cartesian grid, NOT a market-calendar expectation.
    observed_grid = pd.MultiIndex.from_product(
        [timestamps, symbols], names=["timestamp_et", "ticker"]
    )
    observed_gaps = observed_grid.difference(observed).to_frame(index=False)
    observed_gaps.to_csv(output / "observed_grid_gaps.csv", index=False)
    core_times = [pd.Timestamp(day) + pd.Timedelta(label + ":00") for day in dates for label in CORE_LABELS]
    core_grid = pd.MultiIndex.from_product(
        [core_times, symbols], names=["timestamp_et", "ticker"]
    )
    core_gaps = core_grid.difference(observed).to_frame(index=False)
    core_gaps["trading_date"] = core_gaps.timestamp_et.dt.strftime("%Y-%m-%d")
    core_gaps["is_known_early_close"] = core_gaps.trading_date.isin(EARLY_DATES)
    core_gaps.to_csv(output / "core_label_grid_gaps.csv", index=False)
    gap_dates = core_gaps.groupby("trading_date").size()
    gap_dates.rename("absent_rows").to_csv(output / "core_label_gaps_by_date.csv")
    sparse = df.groupby("timestamp_et").ticker.nunique().loc[lambda x: x < len(symbols)]
    irregular = df.loc[~labels.isin(CORE_LABELS)].copy()
    irregular.to_csv(output / "irregular_time_rows.csv", index=False)
    after_close = df.loc[
        df.trading_date.dt.strftime("%Y-%m-%d").isin(EARLY_DATES) & (labels > "13:00")
    ].copy()
    after_close.to_csv(output / "early_close_labels_after_1300.csv", index=False)
    calendar_dates = pd.to_datetime(EARLY_DATES)
    core_gaps_early = int(core_gaps.is_known_early_close.sum())
    manifest = json.loads((root / "manifest.json").read_text())
    identity = {"manifest_commit": manifest["starter_commit"], "compared_files": 0,
                "different_or_missing_files": [], "verified_against_reference_clone": False}
    if args.reference_clone:
        clone = args.reference_clone.resolve()
        commit = manifest["starter_commit"]
        records = subprocess.check_output(
            ["git", "-C", str(clone), "ls-tree", "-rz", commit, "starter-kit"]
        ).split(b"\x00")
        for record in records:
            if not record:
                continue
            header, name = record.split(b"\t", 1)
            name = name.decode()
            blob_id = header.split()[2].decode()
            contents = subprocess.check_output(["git", "-C", str(clone), "cat-file", "blob", blob_id])
            target = root / "vendor" / name
            identity["compared_files"] += 1
            if not target.is_file() or target.read_bytes() != contents:
                identity["different_or_missing_files"].append(name)
        identity["verified_against_reference_clone"] = not identity["different_or_missing_files"]
        # Source tree fingerprints complement the commit in a copied kit without .git.
    schema = pq.read_schema(raw)
    result = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": SOURCES,
        "rows": len(df), "columns": len(df.columns), "symbols": len(symbols),
        "official_universe_matches": sorted(df.ticker.unique()) == symbols,
        "timestamp_min": df.timestamp_et.min().isoformat(),
        "timestamp_max": df.timestamp_et.max().isoformat(),
        "timezone_metadata": None if df.timestamp_et.dt.tz is None else str(df.timestamp_et.dt.tz),
        "parquet_pandas_metadata_present": bool(schema.metadata),
        "availability_and_revision_columns_present": any(
            x in df.columns for x in ("available_at", "revision", "published_at")
        ),
        "null_values": int(df.isna().sum().sum()),
        "duplicate_ticker_timestamp_rows": int(df.duplicated(["ticker", "timestamp_et"]).sum()),
        "trading_dates": len(dates),
        "trading_dates_by_year": {str(k): int(v) for k, v in df.groupby(df.trading_date.dt.year).trading_date.nunique().items()},
        "unique_timestamps": len(timestamps),
        "sparse_observed_timestamps": len(sparse),
        "observed_grid_absent_cells": len(observed_gaps),
        "observed_grid_interpretation": "Cartesian grid diagnostic, not 1,149 verified missing regular-session bars",
        "core_labels": list(CORE_LABELS),
        "core_label_grid_size": len(core_grid),
        "core_label_rows_present": int(labels.isin(CORE_LABELS).sum()),
        "core_label_absent_cells": len(core_gaps),
        "core_label_absent_cells_known_early_dates": core_gaps_early,
        "core_label_absent_cells_other_dates": len(core_gaps) - core_gaps_early,
        "core_label_gap_dates": {day: int(n) for day, n in gap_dates.items()},
        "sparse_core_label_timestamps": int(sparse.index.strftime("%H:%M").isin(CORE_LABELS).sum()),
        "irregular_time_rows": len(irregular),
        "irregular_unique_timestamps": int(irregular.timestamp_et.nunique()),
        "irregular_dates": sorted(irregular.trading_date.dt.strftime("%Y-%m-%d").unique()),
        "all_irregular_dates_are_known_early_close_dates": bool(irregular.trading_date.isin(calendar_dates).all()),
        "early_close_labels_later_than_1300_rows": len(after_close),
        "early_close_labels_at_1300_rows": int((df.trading_date.isin(calendar_dates) & (labels == "13:00")).sum()),
        "early_close_interpretation": "Timestamp labels exceed scheduled core-session close. Could be extended-session data or label/conversion policy; not proved erroneous or safe to trade.",
        "close_equals_adj_close_rows": int((df.close == df.adj_close).sum()),
        "price_adjustment_interpretation": "Identical fields do not prove raw/unadjusted prices or a dividend/split policy.",
        "parquet_sha256_before": original_hash,
        "parquet_sha256_after": sha256(raw),
        "manifest_hash_matches": original_hash == manifest["parquet_sha256"],
        "starter_kit_identity": identity,
        "next_experiment": {
            "name": "Frozen momentum rule input/cutoff sensitivity preflight",
            "window": ["2025-10-01", "2025-10-31"],
            "strategy_candidates": 1,
            "rule": "Official example momentum_weights: last six eligible closes, positive five-interval momentum, top five at 0.20",
            "assumption_scenarios": 2,
            "time_assumptions": ["row label + 60 min completion; + 1 min availability", "row label + 120 min completion; + 1 min availability"],
            "deadline_grid_et": ["09:10", "10:25", "11:25", "12:25", "13:25", "14:25", "15:25"],
            "completion_conditions": [
                "Record per-cutoff eligible data counts, latest times, weights and scenario differences",
                "All input completed-time and simulated availability-time gates are satisfied",
                "Future perturbations cannot alter earlier weights; delayed records are excluded",
                "Unresolved/missing/stale histories are flagged, never backfilled from the future",
                "Each output has exactly 30 finite weights in [0, 0.30], sum <= 1",
                "At most two fixed offline runs; no training, tuning, LLM calls or uploads",
            ],
            "scope": "Functional input preflight under explicit assumptions, NOT verified point-in-time performance or official-equivalent backtest",
            "performance_gate": "Confirm bar completion/availability/adjustment and obtain aligned 1-minute opens plus closing marks before official-equivalent return/fee backtesting",
            "executed": False,
        },
    }
    assert result["parquet_sha256_before"] == result["parquet_sha256_after"]
    assert result["manifest_hash_matches"] and result["official_universe_matches"]
    assert len(observed_gaps) == len(core_gaps) + (len(irregular.timestamp_et.unique()) * len(symbols) - len(irregular))
    (output / "market_structure_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({k: result[k] for k in (
        "rows", "core_label_absent_cells", "core_label_absent_cells_other_dates",
        "irregular_time_rows", "early_close_labels_later_than_1300_rows",
        "starter_kit_identity", "manifest_hash_matches"
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
