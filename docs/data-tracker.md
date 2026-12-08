# Data tracker

Remote release locations, verification hashes, local cleanup scope and restoration
instructions are maintained in [remote-data-inventory.md](remote-data-inventory.md).

## December 7 season-end update

The live GCP release `20261207-v1` contains **764 pinned sessions**, including
**115 sessions for 2026** through the December 6 Abu Dhabi Grand Prix. All 15
FP1/FP2/FP3/qualifying/race sessions from Las Vegas, Qatar and Abu Dhabi were
downloaded. Required channels are available for those sessions, with retained
per-driver quality warnings. Las Vegas FP1 has only 18 lap records: official
reports describe rain-limited exploratory running with no official timed laps.
Sparse coverage here does not establish a failed download.

The separate [Kaggle weather dataset](https://www.kaggle.com/datasets/vaibhavsaran/circuit-window-hourly-weather-2020-2026)
is updated and remotely hash-verified at **8,834 hourly observations / 153 event
windows**. Las Vegas adds 59 and Qatar adds 58. Abu Dhabi independent ERA5 is
pending the collector's December 12 UTC eligibility margin. Measured Abu Dhabi
session weather is already present; reanalysis and issued forecasts are distinct.

Kaggle F1 **Version 5 is published and remotely verified**, containing 764 sessions
overall and 115 sessions / 67,729 lap records in the refreshed 2026 package.
Manifest and catalogue hashes, SQLite integrity and foreign keys, car/position
samples from each new race, and all six older yearly manifests plus position
samples passed verification. The previous 2020–2025 archives remain unchanged.
The updated data card was read back and verified; the owner-selected licence
was retained. These checks do not establish gap-free telemetry.

Sixty-four official FIA documents and four attributed team/media statements
were added to curated context, plus an official weather-limited FP1 explanation.
Structured penalties preserve units, scope, publication/retrieval times and
revision references. Abu Dhabi classification is retained as published with
McLaren's notice of intention to appeal recorded; no later resolution is implied.

See [season-end evaluation](evaluations/season-end-2026/README.md) for measured
agent checks, model comparisons and their limitations. Older entries below are
dated history and do not supersede this status.

## November 15 weather publication

The separate Kaggle weather dataset now contains **8,717 hourly ERA5 observations
across 151 collected event windows**, through the November 8 Sao Paulo weekend.
Sao Paulo adds 57 observations after the provider publication margin elapsed;
Mexico retains 57. All earlier observation values are unchanged. No weather
collection tasks remain pending within this collected scope. Later weekends
are outside the release; this is regional reanalysis, not issued forecasts.

All seven data/documentation payload SHA256 hashes and the checksum manifest were
downloaded from Kaggle and verified, along with CSV/Parquet row counts, unique keys,
series coverage and preservation of previous rows. Kaggle manages the cover image
separately, so it is excluded from the downloadable-payload checksum manifest.

The F1 dataset remains Version 4: its published seven-year index and 2026 manifest
were downloaded again and match the previously verified release. It covers 749
pinned sessions across 2020–2026, including all 100 eligible 2026 sessions through
November 8. Existing partial-coverage flags remain. The latest independent weather
is in the separate weather dataset; this update does not rebuild the F1 bundles
or activate a new GCP serving release.

## November 11 Kaggle publication

F1 Kaggle Version 4 is published, using the `v4-20261111` 2026 release. It
contains the repaired Mexico and refreshed Sao Paulo race streams, with 100
sessions and 59,224 lap records through November 8. The earlier 2020–2025
releases are retained. Remote manifest/catalogue/index hashes, SQLite integrity
and foreign keys, measured weather counts (Mexico 132; Sao Paulo 160), and
position samples from both races passed verification.

The separate weather dataset is verified unchanged at 8,660 hourly rows across
150 event windows. Its downloaded CSV and all 150 local source hashes match
the published release. Sao Paulo ERA5 remains pending until provider availability.

## November 10 review

The [latest quality review](data-quality-2026-11-10.md) supersedes the earlier
Mexico coverage claim. A fresh-cache download recovered full-duration Mexico
race streams: 1,103 lap records, 521,136 positions and 132 measured weather
observations. All 100 eligible 2026 sessions are saved through November 10.
The [review CSV](data-coverage-review.csv) enumerates partial channels and known
cancelled practices across all seven seasons. Sao Paulo independent ERA5 is
still pending; measured session weather is available.
The refreshed Mexico and Sao Paulo race versions are active on GCP in
`20261110-v1`; the rest of the serving archive is reused. Kaggle Version 4 now
also includes this repair.

## November 8, 2026 refresh

Mexico City and Sao Paulo each have all five sessions published, including both
Grand Prix races. Renewed local authentication resolved the initial HTTP 401.
The 2026 archive has 100/100 eligible sessions, with 89 complete and 11 partial
under the required-channel checks. Across 2020–2026, the new cohort pins 749
sessions. Sao Paulo's race retains four parser-generated car samples for Rafael
Camara alongside 36,146 timestamped samples. The partial flag is preserved.
Measured session weather is present for every collected weekend session.

Independent Mexico weather is complete with 57 hourly observations for the
window ending November 2 at 01:00 UTC. Sao Paulo ERA5 remains pending until
November 14 UTC under the collector's publication delay policy. The public
weather Kaggle dataset now contains 8,660 rows across 150 event windows. A
downloaded CSV matches the staged hash and Mexico row count.

The 2026 notebooks now use November 8 as their inclusive cutoff, bounded by
the actual execution time and session completion margins. The hosted F1 archive
uses the verified November 8 release. Mexico classification and Sao Paulo
classification, replay playback and weather were checked through the custom
domain. F1 Kaggle Version 3 is published. Its selected-year index, 2026 manifest,
catalogue and a Sao Paulo position file were downloaded and verified against
local hashes. The catalogue has 100 sessions, with both races present, and
passes SQLite integrity and foreign-key checks. Verification completed November 9.
See [GCP update instructions](gcp-updates.md).

## Previous full archive audit

Checked (UTC): 2026-11-02T16:14:19.667556+00:00
2026 scope: race weekends through **2026-11-02 inclusive**.

| Year | Saved / eligible sessions | Complete | Partial | Repair targets | Missing | Cancelled excluded | Independent weather weekends |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2020 | 80/80 | 48 | 32 | 0 | 0 | 3 | 17/17 |
| 2021 | 109/109 | 89 | 20 | 0 | 0 | 1 | 22/22 |
| 2022 | 110/110 | 86 | 24 | 0 | 0 | 0 | 22/22 |
| 2023 | 110/110 | 84 | 26 | 0 | 0 | 0 | 22/22 |
| 2024 | 120/120 | 86 | 34 | 0 | 0 | 0 | 24/24 |
| 2025 | 120/120 | 68 | 52 | 0 | 0 | 0 | 24/24 |
| 2026 | 94/95 | 84 | 10 | 0 | 1 | 0 | 18/19 |

Saved includes partial publications; complete counts follow the current archive quality rules.
A complete session count does not prove gap-free telemetry. Independent weather is delayed
retrospective reanalysis, separate from measured session weather and pre-race forecasts.
Eligible totals follow the retained local calendar and known cancelled sessions, not a fresh
official-calendar reconciliation. Unknown scope is shown as `?`.

File hashes and Parquet row counts: **not checked** in this quick refresh.
This snapshot contains aggregate counts only; private diagnostics remain local.

## Refresh locally

```powershell
& '.\primusEnv\Scripts\python.exe' -m scripts.update_data_tracker
# Optional full file validation:
& '.\primusEnv\Scripts\python.exe' -m scripts.update_data_tracker --verify-files
```

These commands read local archives offline and replace this public Markdown snapshot.
They do not collect data, sign in, schedule work, upload, commit or publish anything.
For private session-level diagnostics use `-m data.archive.status`.

See the [collection guide](data-collection-2020-2026.md),
[notebook index](../notebooks/README.md), and
[dated refresh plan](data-refresh-calendar.md).
Future public datasets require source-by-source redistribution review; local access
and an open-source client license do not establish rights to redistribute feed data.
