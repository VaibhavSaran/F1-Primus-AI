# Updating the personal GCP deployment

## Current release — December 7, 2026

The active serving release is `/srv/primus/releases/20261207-v1`. It reuses the
historical serving files and overlays the verified 1.65 GB season-end delta,
three new research snapshots, four fitted model artifacts and curated context.
It contains 764 sessions, including 115 in 2026 through the December 6 race,
and 8,834 independent hourly weather observations. Abu Dhabi ERA5 remains pending;
measured session weather is available. See [the inventory](remote-data-inventory.md).

The release was activated with image
`sha256:c0b9dd64d86e217865b866ced82c160d725b4851979ed84f0554cabab62e6d9f`.
The previous release and launcher backup remain available for rollback. Actual
hosted forecast checks passed for seven models/baselines across three events;
input-coverage warnings remain. New TabFM inference has not run because the
checkpoint is absent; old saved receipts are not proof of new-model readiness.

Code and data have separate publication paths. A push to `main` runs verification
and then the existing GitHub deployment workflow; it builds an immutable image
and calls `deploy/personal-vm.sh` through IAP, with health-check rollback.
It retains the serving-release pointer and persistent user state. Bulk data,
models and credentials are not committed to Git or baked into the application
image. Data releases require separate upload/hash/database checks and
pointer activation. A later image deployment does not replace the serving
archive with the developer's partial local copy.

## Deployment arrangement

The custom domain uses the publicly accessible `primus-domain-gateway` Cloud Run
service, which forwards to the application on Compute Engine `primus-personal`
in `us-central1-a`. The application reads its serving release from persistent
disk at `/srv/primus/release`. Mutable conversations and tracking records live
at `/srv/primus/state`. Application updates use the existing root owned launcher
at `/srv/primus/run.sh`, which retrieves the Anthropic key from Secret Manager.

Since November 10, visitor access requires no Google sign-in. IAP is disabled
on the gateway only; administrative SSH still uses IAP tunnels. The VM and
storage bucket remain private. Production images set `F1_PUBLIC_DEMO=1`,
which creates server-generated visitor identities and isolates conversation
history. Since November 13, anonymous chat allows twenty requests/minute and
two hundred/day per session, with twenty concurrent jobs globally and shared
AI spending caps of $30/day and $100/month. Admission still requires enough
remaining budget for the conservative $3 request reservation; completed calls
settle to measured token/search usage. Global spending caps can reject a request
before its session allowance is exhausted. Daily/monthly windows use UTC.
Opening another browser session does not reset those global spending caps.
Visitor identities are session-scoped; closing a session can lose access to its
saved conversation, so download Markdown before leaving.

## Application changes

Push the reviewed source changes to `main`. The verification workflow runs
first. A successful push verification triggers the deployment workflow, which
builds the application image, resolves its immutable digest and deploys it over
IAP SSH. The launcher checks Streamlit health. A failed launch restores the
previous image. The gateway and its authentication configuration continue to
route to the same VM port.

The existing `GCP_PROJECT_ID` and `GCP_SA_KEY` GitHub secrets supply deployment
credentials. The account behind that key needs Artifact Registry image write
access, IAP tunnel access and the Compute Engine SSH and sudo permissions used
for this VM. Verify those permissions in the first GitHub deployment run.
Interactive CLI access by the project owner does not verify the CI identity.

The deployment workflow accepts successful pushes from this repository's main
branch and manual runs on main. Pull request verification cannot trigger a
privileged deployment. Deployments serialize with a VM file lock. A deployment
briefly replaces the application container, so open sessions may reconnect.

## Data updates

Data collection and publication are operator actions. Run the paced collectors,
then audit the preferred session versions, Parquet hashes, row counts and SQLite
integrity. Build a new serving release with portable catalogue references and
copy its missing objects to a new private Cloud Storage release prefix. Create
SQLite backups with the SQLite backup API while collectors are idle.

Copy the verified release to a separate VM directory, verify its manifests and
test representative sessions before switching `/srv/primus/release`. Restart
the application to clear its cached catalogue and session inventory. Retain the
previous release for rollback. The archive stays on persistent disk and the
reader selects session and driver partitions when a page requests them.

For Kaggle, build a new immutable yearly export from the same audited cohort.
Update the 2026 bundle, coverage and provenance sidecars, README, checksums and
release index together. Publish a version of the existing dataset and verify
the hosted file list and a downloaded copy. Keep the original saved model
cutoffs when adding actual race results for scoring.

For the existing combined Kaggle dataset, the web uploader lists previously
uploaded bundles and retains them in a new version. Replace `f1-2026.zip` and
`publication-index.json` there to transfer only changed files. The CLI version
command uploads every file in its staging folder. Its full-snapshot workflow
can take several hours for this archive.

## November 8 acquisition checkpoint

- Main branch confirmed locally.
- Mexico City and Sao Paulo each have all five sessions published locally.
  Renewed authentication resolved the initial HTTP 401. The 2026 scope has
  100 eligible sessions, with 89 complete and 11 partial publications.
- Mexico independent ERA5 weather has 57 hourly observations from October 30
  through the window ending November 2 at 01:00 UTC. It passed the runner's
  completeness checks.
- Sao Paulo ERA5 remains pending until the collector's November 14 UTC safety
  boundary. Session weather can arrive earlier with FastF1 telemetry.
- The weather Kaggle update is ready with 8,660 rows across 150 event windows.
  The downloaded hosted CSV matches the staged SHA256 and contains Mexico's
  57 rows. F1 Kaggle Version 3 is published with 100 pinned 2026 sessions.
  Its downloaded index preserves all seven years. The 2026 manifest, catalogue
  and a Sao Paulo position sample match local hashes. Catalogue integrity,
  foreign keys, session count and both race publications passed verification.

The hosted application now uses `/srv/primus/releases/20261108-v1` through the
`/srv/primus/release` symlink. The old release remains for rollback. Delta objects
are in `gs://f1-primus-ai-serving-us-central1/deltas/20261108`, and its manifest
identifies the base release and hashes every file. Reconstruct by copying the
base release and overlaying the delta, then verifying hashes and SQLite integrity.
The 717 payload files total 937,215,843 bytes. Upload checksum comparison and
the VM integrity checks passed before activation. The container is healthy.
Browser checks verified Mexico race classification and Sao Paulo classification,
replay playback, weather charts and race-control messages on the custom domain.
