# Release status and remaining work

## December 7, 2026 update

The live site now serves `20261207-v1`: 764 sessions across 2020–2026, including
115 for 2026 through Abu Dhabi on December 6. The 1.65 GB data delta passed all
1,431 file hashes and SQLite integrity/foreign-key checks. Three new frozen
research snapshots and four fitted model artifacts were added separately.
The new image and data were activated together with rollback retained. Public
browser checks confirmed Abu Dhabi classification and replay playback with
advancing clock, standings and measured weather. Live chat also returned a
conversational answer about Camara's Qatar grid penalty with direct FIA links,
correctly allowing same-weekend next-race application. This was a seen-case
smoke check, not an additional holdout measurement. Data remains read on demand.

The final local software suite passed **964 tests, with 5 skipped**. Repository
hygiene found no credential/path findings. Seven models/baselines passed 21
model-event forecast flow checks locally and again in the hosted image against
the deployed release. Those forecasts remain research outputs with degraded
input-coverage flags; passing the flow does not make them validated predictions.
TabFM's new-race inference is not ready:
the hosted serving/state mounts contain saved receipts but no model checkpoint.
Previously saved TabFM results remain separate from new inference capability.

The weather Kaggle update is published and hash-verified: 8,834 rows / 153 windows.
Abu Dhabi ERA5 remains pending until the collector's December 12 UTC margin.
F1 Kaggle Version 5 is published and remotely verified: 764 total sessions,
115 in 2026 and 67,729 2026 lap records. The new catalogue, manifests and sampled
car/position data passed hash and integrity checks; all six older yearly manifests
and sampled position files remain available and unchanged. The updated data card
was read back and verified, retaining the owner-selected licence. Source changes
are on local main for review, without a Git commit or push.

See [evaluation evidence](evaluations/season-end-2026/README.md) for the measured
agent/model results, failures and scope. The following sections describe the
previous November release and remain as dated history.

## November release record

Data scope through November 8, 2026. Public-access and data-repair review November 10, 2026;
F1 Kaggle publication rechecked and weather update verified November 15, 2026,
America/Chicago.

## Hosted application

The application is available at https://f1primus.vaibhavsaran.com/ without
visitor sign-in. Public visitor conversations are session-isolated and shared
AI spending caps remain enforced. The active serving release is `20261110-v1` on the
persistent disk of `primus-personal`. The old release is retained for rollback.
The archive reader selects session and driver partitions on demand.

The refreshed cohort pins 749 sessions across 2020–2026. For 2026, all 100
eligible sessions through the November 8 Sao Paulo race are saved. Required
channel checks classify 89 as complete and 11 as partial. Sao Paulo's race
retains four parser-generated car samples for Rafael Camara, alongside 36,146
timestamped samples. Partial flags and unavailable circuit metadata remain
explicit. These counts do not establish gap-free telemetry.

GCP received a 937 MB delta. Upload checksum comparison, VM file hashes, SQLite
integrity and foreign keys passed. The running container is healthy. Browser
checks verified Mexico classification and Sao Paulo classification, replay
playback, session weather charts and race-control messages on the custom domain.

## Kaggle

The [F1 Weather Dataset](https://www.kaggle.com/datasets/vaibhavsaran/circuit-window-hourly-weather-2020-2026)
is ready with 8,717 hourly observations across 151 event windows. Mexico and
Sao Paulo each contain 57 observations. All downloadable data/documentation
payloads and the checksum manifest were downloaded and verified on November 15;
CSV/Parquet row counts and preservation of the previous 8,660 rows passed.
No weather tasks remain pending within the collected scope through November 8.
FastF1 session weather is also present for both weekends. This independent weather
update changes the local weather archive and Kaggle weather dataset; the active
GCP release and embedded weather copies in the existing F1 bundles are unchanged.

The [Primus F1 Race and Telemetry Dataset](https://www.kaggle.com/datasets/vaibhavsaran/primus-f1-race-and-telemetry-2020-2026)
has Version 4 published and verified. The 2026 bundle is `v4-20261111`, with
100 sessions and 59,224 lap records through the November 8 weekend. It includes
the repaired Mexico Race streams and refreshed Sao Paulo Race. The web uploader
retained the unchanged 2020–2025 files and existing cover image.

On November 15, the published index and 2026 manifest were downloaded again and
matched the previously verified release hashes. This is upload/release completeness,
not a claim of gap-free telemetry or a completed 2026 season.

The downloaded manifest, catalogue and publication index match local hashes.
SQLite integrity and foreign keys pass. Mexico has 132 measured weather
observations and Sao Paulo has 160. Downloaded Albon position samples match
their hashes, version IDs and row counts: 23,688 Mexico rows spanning 7,916.341
seconds, and 36,132 Sao Paulo rows spanning 9,598.001 seconds. The index retains
all seven years and the earlier six selections are unchanged. The dataset card
now describes the repairs. Existing licensing settings are preserved.

The standalone weather CSV was downloaded again on November 11 and matches
the local export exactly. All 150 completed weather task hashes match the
published provenance. No duplicate weather version was created because no new
independent weather observations were downloaded.

## Source and deployment workflow

The previous main push and GitHub deployment rerun succeeded. New November 10
replay, public-access and documentation changes are on main and remain uncommitted.
The verification workflow
runs on main pushes. Its successful completion triggers immutable image deployment
to the existing VM through IAP, with health checks and image rollback. Source
must reach GitHub before this workflow can run. The CI identity's required VM
permissions were verified by the successful deployment rerun.

The focused release, weather and notebook suite passed 59 tests. Repository
hygiene scanning reported zero findings after setup notebook execution outputs
were removed. Detailed update steps are in [gcp-updates.md](gcp-updates.md), and
coverage is recorded in [data-tracker.md](data-tracker.md).

## Remaining work

- Review, commit and push the November 10 source changes, then check CI deployment.
- Retry Sao Paulo independent ERA5 after its publication delay.
- Walk through every page together and practise the interview demonstration.
- Append genuine Mexico outcomes to the saved prospective forecast evaluation
  without changing the original predictions or input cutoffs.

The 2026 research holdout remains separate from prospective forecast scoring.
Fresh TabFM inference is an offline operator task. Advanced strategy research,
optional Jev/ensemble experiments remain later work. The owner completed Kaggle
example notebook publication. Dataset file-description refinement is on the back burner at the owner's
request.

The [November 10 quality review](data-quality-2026-11-10.md) documents the stale
Mexico parser-cache repair and all historical partial/cancelled-session review
targets. Kaggle Version 4 now includes the local/GCP race repairs; prior Kaggle
versions remain historical snapshots.
The November 10 replay/public-mode regression suite passed 67 tests, and the
repository hygiene scan reported zero findings. The 713,765,222-byte serving
delta passed upload checksum comparison, all 195 payload SHA-256 checks and
SQLite integrity/foreign-key checks before activation. Both race timing source
objects are included so the new replay can retain recorded ranks and gaps.
The public browser check selected all observed Mexico drivers, verified
Play/Pause, and sought to one hour into the race with a measured weather
observation at 00:59:39. The former replay load error did not recur.
