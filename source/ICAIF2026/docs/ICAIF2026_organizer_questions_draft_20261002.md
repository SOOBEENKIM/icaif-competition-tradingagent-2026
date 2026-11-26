# Organizer questions — unsent draft

Status: Draft only. No email, Discord message, form, or competition submission was sent.

Scope: Dataset 1833 (`hourly_market_data_2021_2026.parquet`), Competition 99. Public Overview/Data, dataset details and starter-kit input documentation did not resolve the policies below.

1. Does `timestamp_et` denote the bar's start or its completed-close time? Please specify the exact intervals represented by 09:30, 10:00, subsequent hourly labels and the final label. Is the naive timestamp actually America/New_York local time, including DST?
2. What session/calendar conventions apply on early-close days? Our file has labels after 13:00 on the ten NYSE early-close dates listed in the local audit, including sparse 14:30/15:30 labels. Are these extended-session observations, a label convention, or another policy? Should the 13:00 boundary be treated as a start or endpoint?
3. Are open/high/low/close adjusted for splits, dividends, or other corporate actions? What is the adjustment reference date, and what does adj_close represent? All supplied close/adj_close pairs are equal, which alone does not establish the policy. Do historical prices, live observations and official execution prices use the same convention?
4. Which provider/version produced this dataset, and what revision policy applies? Are historical completed times, actual publication/retrieval times, and revision availability records obtainable? The kit requires completed `timestamp` and `available_at`; we do not want to invent these from a label plus a fixed delay.
5. Are missing ticker observations at otherwise observed labels intentional? In the diagnostic core-label grid, 469 absent rows on ordinary dates concentrate on 2021-04-19, 2021-10-25, 2022-01-24, 2022-01-26 and 2022-03-08. What is the authoritative expected observation schedule, and is a corrected source available? We have not interpolated any prices.
6. Where are the permitted live inputs, their release times, and the official 1-minute scheduled execution opens / closing valuation prices documented or delivered? What are the precise corporate-action and fee-aware share-sizing ledger conventions needed for reconciliation?

Requested response: A public policy/specification reference or a clear written clarification, with version/date and any exceptions, would help us build the adapter without assuming timestamp meaning, adjustment conventions or point-in-time availability.
