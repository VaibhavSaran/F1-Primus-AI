# Remote data inventory and local storage cleanup

## December 7, 2026 status

| Location | Verified scope | State |
|---|---|---|
| GCP live `20261207-v1` | 764 sessions; 115 in 2026, through December 6 | Active; checksum, database, classification and replay checks passed |
| GCP private `deltas/20261207/` | 1,431 files, 1,654,757,095 bytes | Uploaded and verified; historical serving files reused |
| GCP private `deltas/20261207-runtime/` | 17 model/snapshot/context/status payloads | Uploaded and verified; old historical study retained |
| Kaggle weather | 8,834 rows, 153 windows | Published, downloaded and hash-verified |
| Kaggle F1 | Version 5, 764 total / 115 in 2026; 67,729 2026 laps | Published; catalogue, manifests and sampled telemetry verified; card updated |
| Local | New 15-session delta, metadata and evaluation artifacts | Partial local archive; not a full historical copy |

The serving bucket is `f1-primus-ai-serving-us-central1`. Public dataset links
remain below. Abu Dhabi measured session weather is present; independent ERA5
is pending the December 12 UTC collector margin. Three small weather Parquet
files (Brazil, Vegas, Qatar) were restored from SQL with their **exact original
SHA256 hashes**, for export validation. The live reader uses SQL for weather.
The old serving release remains for rollback. No new local bulk cleanup is
authorized by this release: do not remove the new delta before Kaggle verification.

The hosted TabFM checkpoint is absent; saved research receipts are retained.
Do not describe cached older predictions as evidence that new TabFM inference
has run. No credentials, chat histories or private model weights belong in Kaggle.

## Previous verified inventory — November 15

Recorded November 15, 2026, America/Chicago. Collection scope ends November 8,
2026. Later weekends are not included. This document records verified releases;
it does not claim gap-free telemetry or that every model input is populated.

## Kaggle: race and telemetry

[Primus F1 Race and Telemetry Dataset](https://www.kaggle.com/datasets/vaibhavsaran/primus-f1-race-and-telemetry-2020-2026)
is published and ready. Dataset Version 4 retains the following year releases:

| Season | Selected release | Pinned sessions | Data cutoff |
|---|---|---:|---|
| 2020 | `f1-2020/v1-local` | 80 | December 31, 2020 |
| 2021 | `f1-2021/v1-local` | 109 | December 31, 2021 |
| 2022 | `f1-2022/v1-local` | 110 | December 31, 2022 |
| 2023 | `f1-2023/v1-local` | 110 | December 31, 2023 |
| 2024 | `f1-2024/v1-local` | 120 | December 31, 2024 |
| 2025 | `f1-2025/v1-local` | 120 | December 31, 2025 |
| 2026 | `f1-2026/v4-20261111` | 100 | November 8, 2026 |
| **Total** | | **749** | |

The repaired Mexico and Sao Paulo Grand Prix sessions are included. The 2026
catalogue contains 59,224 lap records. Existing partial-channel flags, unavailable
measurements and cancellations remain documented rather than filled artificially.

On November 15, the published index and 2026 manifest were downloaded again and
matched the verified local release. The earlier November 11 verification also
checked the remote catalogue, SQLite integrity and foreign keys, and position
samples from Mexico and Sao Paulo. Every large telemetry object was not downloaded
again on November 15.

| Verification item | SHA256 |
|---|---|
| Published seven-year index | `d430b1b322ea984d493526dc8244baac386cacbed96b260ab641074fb90414d8` |
| 2026 manifest | `a457e607a6c668b79afad46f6a96e0a3621e425977a30e6ad43503fc0df1f67c` |
| 2026 catalogue | `201c6611e1be5a41167025195a5d64f83f92c955c359ac9962a4a9f19f4adc09` |

Kaggle contains research exports, not every local provider cache, credential,
private conversation or model weight. These exports are not a drop-in replacement
for the application's serving-directory layout.

## Kaggle: independent weather

[F1 Weather Dataset](https://www.kaggle.com/datasets/vaibhavsaran/circuit-window-hourly-weather-2020-2026)
was updated and verified November 15:

- 8,717 hourly ERA5 observations across 151 collected event windows, 2020–2026.
- Mexico City 2026: 57 observations. Sao Paulo 2026: 57 observations.
- No pending weather tasks within the collected scope through November 8.
- CSV, Parquet, series metadata, schema, dictionary, provenance and README were
  downloaded and checked against their SHA256 hashes; the checksum manifest
  was checked too. All preceding 8,660 observation values were preserved.

This is regional retrospective reanalysis, not an issued pre-race forecast or
track-surface measurement. The separate weather dataset is newer than the weather
copies embedded in the existing F1 export and active GCP serving release.
Kaggle manages the cover image separately from downloadable payload checksums.

## GCP: application serving data

| Item | Recorded location/state |
|---|---|
| Project | `f1-primus-ai` |
| Region / VM zone | `us-central1` / `us-central1-a` |
| Serving VM | `primus-personal` |
| Application | [f1primus.vaibhavsaran.com](https://f1primus.vaibhavsaran.com/) |
| Active data directory | `/srv/primus/releases/20261110-v1` |
| Active pointer | `/srv/primus/release` |
| Retained release directories | `20261103-v1`, `20261108-v1`, `20261110-v1` |
| Private baseline objects | `gs://f1-primus-ai-serving-us-central1/releases/20261103-v1/` |
| November 8 delta | `gs://f1-primus-ai-serving-us-central1/deltas/20261108/` |
| November 10 repair delta | `gs://f1-primus-ai-serving-us-central1/deltas/20261110/` |
| Mutable hosted state | `/srv/primus/state` |

On November 15, administrative checks confirmed the active release pointer,
retained directories and running `primus` container. The release directories
occupy approximately 52 GiB in aggregate; mutable state was approximately 272 KiB.
Earlier activation checks verified upload hashes, catalogue integrity and sample
replays. This cleanup does not change remote objects, IAM, hosted state or releases.

The hosted reader loads selected session/driver partitions as needed. Removing
local downloads does not remove or interrupt the hosted data. The November 15
independent weather update has **not** been activated on GCP.

## Local cleanup scope

Bulk race/weather downloads, FastF1/provider caches, duplicated Kaggle staging
ZIPs, release packages, GCP upload staging, selected large test/download copies,
and re-downloadable TabFM/archived TimesFM pretrained weight files are selected
for removal. The initial inventory found approximately 341 GiB of logical files;
hard links mean this is not the physical space that will necessarily be recovered.

Preserved locally:

- Source code, notebooks, documentation, Git history and the user's `test.py`.
- `primusEnv` and its required base Python runtime under
  `.scratch/python312-runtime/`; do not delete that runtime independently.
- Credentials, local chat/tracking/limit state, fitted models, evaluation records,
  snapshots, model studies, graphify context and dataset image assets.
- Pinned pretrained source/checkpoint manifests, configs and licences. Removing
  pretrained weights disables fresh local foundation inference until restored;
  previously saved results and the hosted application are independent.
- A private metadata backup at `.local/storage_index/2026-11-15/`, containing
  collection catalogue SQLite backups, progress, release manifests, data cards,
  provenance and verification receipts. Its `preservation-manifest.json` records
  paths and hashes. It is ignored by Git and must not be force-added.

Provider raw responses/caches were not all published to Kaggle. They are disposable
collection material, not an additional remote backup; exact historical raw bytes
may not be reproducible from a later API response. Retained hashes document the
original sources. Do not claim a new raw-byte audit without recovering those bytes.

After cleanup, local telemetry/replay pages need data restored. Existing local
collection metadata has been moved out of the active archive to prevent it being
mistaken for a complete on-disk payload. Re-running a collector can download again;
use a restored copy for analysis to avoid unnecessary API requests.

For future race collection, explicitly restrict collection to the new round(s),
or restore the appropriate archive first. Running every yearly notebook against
an empty archive would download historical data again. The shared rate-limit
ledger and private credentials are retained; cleanup does not reset provider limits.

## Restoring data when needed

Use the hosted application for walkthroughs without a local restoration. For
analysis, download the Kaggle dataset or only the relevant listed files through
Kaggle's UI/CLI, then verify its manifest/checksums. Never put credentials in Git.

For the **Streamlit serving layout**, the private GCP baseline plus both deltas
can be restored in order to a new local directory. These Windows CMD commands
require an authenticated Google Cloud CLI and adequate disk capacity. They are
instructions only; cleanup does not execute them:

```bat
gcloud storage rsync gs://f1-primus-ai-serving-us-central1/releases/20261103-v1 .local\restored-serving --recursive
gcloud storage rsync gs://f1-primus-ai-serving-us-central1/deltas/20261108 .local\restored-serving --recursive
gcloud storage rsync gs://f1-primus-ai-serving-us-central1/deltas/20261110 .local\restored-serving --recursive
```

Do not enable deletion of unmatched objects during delta overlay. Verify each
delta manifest and catalogue integrity, then compare the result with the active
VM release before relying on it. Point a local test session at the restored root:

```bat
set F1_SERVING_RELEASE_ROOT=%CD%\.local\restored-serving
primusEnv\Scripts\python.exe -m streamlit run streamlit_app\app.py --server.port 8502
```

Do not copy the old collection catalogue over the portable serving catalogue.
They have different purposes. The preserved foundation manifests record the
official repositories, pinned revisions and hashes needed to restore pretrained
weights using the existing foundation setup workflow.

## Cleanup result

Cleanup completed November 15, 2026. All 26 explicitly listed targets were removed,
recovering **303.88 GiB (approximately 326 GB)** of measured disk space. Available
space on the data drive was approximately 518 GB after cleanup. Hard-linked copies
explain the difference from the initial logical-file inventory.

All 712 preserved metadata records passed SHA256 checks. The project Python
3.12.10 runtime, source, notebooks, Git directory and user `test.py` remain intact.
The hosted health endpoint returned HTTP 200 during cleanup. The private receipt
is `.local/storage_index/2026-11-15/cleanup-result.json`; it records each removed
target and before/after free bytes. No remote data or credentials were deleted.
