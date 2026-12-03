# Camera monitoring: operational runbook

Local FastAPI app: Dahua RTSP → detection/tracking/employee faces → all-camera presence segments and work-time reports. Same-day OSNet appearance can carry face-confirmed identity across cameras. Video recording is **manual**, not always-on.

**No application authentication.** Use localhost or a firewall-restricted trusted LAN/VPN only; never expose the app publicly. An operator name or `X-Operator-Request: 1` is not a verified identity.

**Maintained fork:** [Twelvet-Spark/na_meste, main](https://github.com/Twelvet-Spark/na_meste/tree/main).
The Russian [README](README.md) covers installation and recovery; [ATTENDANCE.md](ATTENDANCE.md) describes the current accounting rules.

## 1. Install and run

**Existing Windows installation:** run `start_server.bat`. It uses the managed `.runtimes` selection; without one it prefers `.venv`, then `venv`. An invalid selector fails closed. The launcher's exit code is preserved. Open **http://localhost:8000** unless `APP_PORT` is changed; API reference: `/docs`.

**Live face check:** from another terminal in the same installation, run
`start_server.bat probe 3` (replace `3` with the camera ID in `/cameras/3`).
After the start message, walk past that camera at the usual distance.
The one-minute report uses existing AI results to show detected face sizes,
match scores and reason codes. No second server, model runs, recordings or
environment install. Repeat the command for a separate close-up pass. Reports
under `data/face-probe/` contain no images, names or embeddings; the operator
and the running app must both have write access there. The probe does not
change face thresholds or attendance. Apply code updates through `update.bat apply`,
which prepares a separate runtime; do not overwrite a running installation with Git or a ZIP.
Live recognition retries a missing or weak single face once at half the detector input size on the same native crop. Multiple faces are not retried; enrollment, similarity thresholds, and confirmation rules are unchanged.

**Fresh Windows setup:** CPython **3.12 x64**, FFmpeg/ffprobe and the current [Microsoft Visual C++ Redistributable x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) are prerequisites. ONNX Runtime's [Windows requirements](https://onnxruntime.ai/docs/install/#requirements) include the VC++ runtime; the probe verifies actual native loading rather than trusting a registry marker.

```bat
winget install --id Python.Python.3.12 -e
winget install --id Gyan.FFmpeg -e
rem Reopen the terminal after installing prerequisites.
install.bat --profile cpu --bundle C:\packages\models
rem NVIDIA: use --profile nvidia; install a compatible NVIDIA driver separately.
start_server.bat
```

Obtain the prepared model directory from the application maintainer, including `manifest.json`, referenced `generations/`, license notices and build reports. The installer does not invent a download source or export models. Code releases and bundles must come from a trusted distributor: file hashes detect corruption, not publisher identity.

Normal installation requires the supplied `release.json`; missing inventory is an error, not permission to generate fresh hashes. Installing a deliberately trusted source checkout is a separate opt-in: `install.bat --from-source --profile cpu --bundle C:\packages\models`. This flag does not authenticate a source tree.

For source installation, obtain the maintained fork, not the upstream repository:

```bat
git clone --branch main https://github.com/Twelvet-Spark/na_meste.git C:\source\na_meste
cd /d C:\source\na_meste
install.bat --from-source --profile cpu --bundle C:\packages\models
```

Run these commands in `cmd.exe` after installing prerequisites and obtaining the trusted model bundle. A GitHub source ZIP also requires `--from-source`; it is not a packaged release.

Internet is used only for provisioning pinned public-PyPI wheels. `requirements/windows-cpu.lock` and `windows-nvidia.lock` pin transitive versions and SHA256; the latter also pins the selected wheel's CUDA/cuDNN runtime dependencies. No exporter/PyTorch is installed into the application environment. `requirements.txt` is development input, not the production install command. A new immutable `.runtimes/<id>` is prepared and checked before selection; an install failure never uninstalls or upgrades the old environment in place.

New configurations bind localhost and disable Telegram. `--listen lan` explicitly opts into trusted-LAN access; protect it with a firewall, since there is no authentication. An existing `.env` is preserved. Local operation does not download models or dependencies; optional Telegram notifications need network access when explicitly configured.

Preflight checks the effective configuration without opening the application DB, validates model contracts/hashes and declared license notices, runs FFmpeg/ffprobe under Windows containment, and executes synthetic model inputs to prove the selected provider actually ran. It does not connect cameras, migrate the gallery or certify camera capacity/recognition quality. A requested NVIDIA profile is not accepted on silent CPU fallback. For a standalone check with the server and watcher stopped:

```bat
update.bat doctor --profile cpu
update.bat doctor --profile nvidia --inference
```

Without `--inference`, doctor verifies assets/media but reports inference as `NOT_RUN`. Missing Python, media tools, incompatible driver/runtime or insufficient disk space are errors with no automatic weakening of safeguards.

**Video support remains Windows 10/11, one application process.** Windows Job containment is required for all media children; there is no non-Windows fallback. Tool search remains `FFMPEG_PATH` plus sibling ffprobe → project `bin/` → PATH.

Models are separate deployment assets, not included in Git or setup transfer:

| Asset | Behavior |
|---|---|
| `models/store-v1/manifest.json` | Authoritative source hashes, provenance, preprocessing and component readiness; selected by `AI_MODEL_MANIFEST`. |
| `person` | Full D-FINE-S COCO detector. Missing/invalid component is a visible analysis outage. |
| `face_detection` / `face_recognition` | YuNet / AuraFace. Unavailable models or gallery do not suppress anonymous person tracking. |
| Runtime face-session failure | `FACE_MODEL_UNAVAILABLE`: real person observations and generation-bound journal visits continue anonymously. Stale face votes/confirmations are cleared; retries keep the existing face cadence and recovery requires new evidence. No attendance credit is granted from failed face work. A person-detector failure still resets analysis continuity and uses the existing outage backoff. |
| `body` / `scene` | Independent optional appearance linking / CPU-only outline assistance. |

Use `start_server.bat` so the managed runtime selector is honored; a bare `python` from PATH may select another environment. Run **one server process**, no reload/multiple uvicorn workers: readers, tracks and queues are process-local. `AI_ENABLED=false` disables live inference, not the separate enrollment engine. No runtime path downloads models; old model-selector environment variables no longer select weights.

Startup automatically restores readers for all saved enabled cameras. Connecting is asynchronous; wait for `ONLINE`. Do **not** edit/save every camera after restart. Manual recording is not resumed.

### Preparing the licensed bundle (separate build environment)

```bat
py -3.14 -m venv .model-build
.model-build\Scripts\python.exe -m pip install -r tools\model_build_requirements.txt
.model-build\Scripts\python.exe tools\prepare_models.py --output models/prepared --device cpu
```

Never install export-only PyTorch dependencies into the server environment. The preparer pins sources/hashes, retains notices, checks graphs and real inference, and publishes only after validation. Its default destination is the inactive `models/prepared`, not `models/store-v1`. Never choose the active manifest's directory as the build output. Activate through `update.bat models` below; upstream license grants do not independently guarantee training-data rights.

### Unattended Windows launch

`run_server_task.bat` can be started at logon. It takes an OS-backed watcher lock, selects the current runtime, checks configuration/port and restarts a crashed server after five seconds. `data/app_run.log` is bounded to 5 MiB plus three rotated files. Oversized/no-newline output is bounded too. Invalid configuration, a busy port or interrupted maintenance fails explicitly rather than looping silently. Both watcher and foreground server honor the installation's maintenance guard.

Stop **watcher and server** before backup, restore or activation. Do not kill an unrelated port listener or remove lock files: OS ownership, not lockfile existence, controls exclusion.

### Safe update and rollback

The maintainer packages code from an explicitly selected, reviewed source tree (no `.env`, data, models, Git or environments). The managed `app/`, `static/`, `tools/` and `requirements/` directories are recursively included: keep local diagnostics, archives and private files outside them.

```bat
update.bat package --source C:\source\na_meste --output C:\packages\release
```

On the target, stop server and watcher, then apply the unpacked release:

```bat
update.bat apply --release C:\packages\release --profile cpu
rem Add --bundle C:\packages\models when code and models change together.
rem Model-only update:
update.bat models --bundle C:\packages\models --profile cpu
```

Preparation does not overwrite the active runtime. Before switching, the updater takes the maintenance lock, checks that configuration has not changed, and creates `data/deployment/backups/<id>`. The snapshot includes a SQLite-API backup (committed WAL included), old application files, `.env`, effective operator settings/topology, exact previous model manifest and runtime selector. The same backup occurs for model-only updates even with unchanged schema. Previous runtime environments and immutable model generations remain in place; **keep them with the snapshot**. Video/media files are neither copied nor deleted: this is update rollback, not a full disaster backup.

Media roots must be separate from product directories and deployment state. An overlapping configuration such as `RECORDING_ROOT=static/recordings` is rejected before inventory/activation; the updater never relocates or deletes those recordings. Disposable staging and never-selected failed candidate environments are cleaned up; retained rollback environments/generations are not.

Path separation must be provable, not inferred from different spellings. UNC shares and mapped/network drives that hide physical ancestry are refused with `BACKUP_PATH_CONTAINMENT_UNRESOLVED` when separation cannot be established. For a share pointing into the same machine, use its verified local path consistently; unrelated confirmed local volumes remain supported. Do not bypass this check or change a data path merely to make an update pass.

The command prints the backup ID. Start `start_server.bat` explicitly after success. If startup or operational validation fails, stop both processes and restore explicitly:

```bat
update.bat rollback BACKUP_ID --restore-data
```

This restores the old code/configuration/DB, not a merge of observations. Current state is backed up first, including observations recorded after the update; keep the printed preservation ID. Recordings remain on disk; their latest DB metadata remains in that preserved snapshot. Protect snapshots with OS permissions: they contain credentials, face data and history. External SQLite/operator-settings/topology paths are included at their effective locations.

Full rollback must resolve the **current** effective paths before mutation: if `DATABASE_URL` moved from A to B, both current B and any overwritten historical A are preserved. Invalid current configuration or an unusable selected interpreter blocks a new full rollback rather than guessing where recent history lives. Repair/review the configuration first; do not change its database path without separately protecting that database.

An interrupted replacement leaves `data/deployment/pending.json`; launchers refuse to start mixed versions. Never delete this marker to bypass recovery:

```bat
update.bat recover
rem If product entrypoints were damaged, read the UUID from:
rem data\deployment\recovery\current.json
py -3.12 data\deployment\recovery\UUID\tools\deploy_recover.py --root . recover
```

Complete rescue versions are published before destructive transactions; previous runners are retained. An interrupted rollback resumes with its original preservation snapshot ID, not a fresh snapshot of partially restored data. `recover` and `restore-settings` do not need application dependencies or a valid operator JSON; a new full `rollback` does need current path resolution. To restore only configuration from a known-good snapshot, without replacing history:

```bat
update.bat restore-settings BACKUP_ID
```

Existing broken settings are saved first. A configuration-only preservation snapshot cannot be used as a whole-application rollback. For a separate consistent update snapshot use `update.bat backup`; full media/disaster backup remains section 8.

## 2. Connect Dahua devices

The **server**, not the browser, must reach the device. Enable RTSP and obtain its credentials/channel settings. The wizard supports a direct Dahua camera or a Dahua recorder, with CGI channel discovery or manual channels; this is not ONVIF or general network discovery.

At `/` (**Камеры**), choose **Добавить устройство**:

1. Enter a bare hostname/IP, separate RTSP port (normally 554), username and password. Do not enter a URL, credentials or port in the host field. IPv6 is accepted with or without brackets. Blank password while editing retains the saved secret.
2. For a recorder, discover channel titles through CGI or enter channels **1–64** manually. Lack of CGI permission does not prevent manual RTSP setup. Choose a name and `main` (subtype 0) or `sub` (subtype 1) per selected channel.
3. Probe the connection, then save and inspect the live preview. The connection test probes metadata; it does not save/start a reader or prove sustained decoding. Saving an enabled camera starts its reader; disabled cameras can be saved for later. Opening preview does not itself start a stopped reader.
4. Selected recorder channels save in one atomic batch: invalid/duplicate sources reject the batch, without a partial set. Saving a camera does **not** start recording or enable time tracking.
5. Configure HTTP/HTTPS and port separately for recorder CGI/archive. Archive playback also needs an explicitly confirmed fixed device UTC offset (**−720…840 minutes**); workplace/browser time is not proof of the recorder's clock. There is no automatic DST or clock adjustment.

The supported RTSP path is:

```text
rtsp://USER:ENCODED_PASSWORD@HOST:PORT/cam/realmonitor?channel=1&subtype=1
```

CGI title discovery, live RTSP, archive search and archive playback are separate capabilities. HTTPS certificates are verified; redirects/system proxies are not used for CGI. Real compatibility depends on device/firmware and permissions, not merely a successful protocol fixture or title lookup.

Changing host, RTSP port, credentials, channel or stream invalidates the door-gate calibration and stops active recording; redraw the gate. Archive-only HTTP/offset changes do not rewrite attendance/history. Cameras with history cannot be deleted: disable them.

## 3. Employees and workplaces

`/employees`: search names/external IDs, filter workplace/activity, inspect accepted-photo count and remediation flags. **Добавить сотрудника** opens `/employees/new`.

- Supply first name and surname (each 1–74 trimmed characters), optional external ID/workplace labels, and **1–15 photos**. Selecting files only builds a draft. Creation and final photo-set replacement are atomic: one rejected photo saves nothing.
- Accepted files are still JPEG/PNG, ≤15 MiB and ≤20 million pixels each. Exactly one face is required; smaller face-box dimension ≥`max(80, FACE_MIN_SIZE)` px, detector confidence ≥0.80, valid aligned 112×112 face and Laplacian variance ≥20. Bad alignment, blur, low confidence and a confident match to another active employee **reject**, not merely warn.
- The detail page has data/photos/work time/history, explicit photo save/cancel and conflict recovery. Edit metadata/photo sets using the revision from the latest response. On 409, reload the current version, inspect the retained draft, then explicitly reapply it.
- Only embeddings/aligned thumbnails are retained, not original uploads. Old incomplete records can be repaired without changing their ID/history. Employee deletion is blocked when history exists; deactivate instead.
- Pending journal identifications also block employee deletion, including commands already taken by the writer. A later lost, closed or conflicted visit still preserves the former employee through its durable identification history; clearing live identity does not permit deleting that history.
- Gallery startup retains valid matching model/alignment vectors unchanged, including samples without thumbnails. Other samples are re-embedded only from valid stored 112×112 aligned JPEGs. Unconvertible samples remain stored but cannot match. Changed owners advance their employee revision once with the gallery revision; a compatible restart writes nothing. Stored/usable counts describe provenance; readiness separately reflects face-engine and gallery availability.
- Photo preparation shares one nonblocking enrollment lease; overlapping requests return `503 ENROLLMENT_BUSY`, not concurrent unbounded CUDA work. Replaying a committed create request retains its original receipt.

Workplaces are optional labels, not schedules, time zones, geofences or attendance admission. Create one beside the selector or manage them at `/settings`; multiple assignments are supported. Archiving preserves assignments/history. An archived label may be retained or removed from an existing employee, not newly assigned; there is no hard-delete workplace action.

## 4. Attendance versus observation archives

**Current accounting** is `/presence` (**Рабочее время**) and `/api/attendance/*`. Enable **Учёт времени** on each participating camera (this also enables AI; turning AI off turns time tracking off). New cameras start with time tracking off. Zone does not restrict accounting. Door gates are optional and do not require commissioning or CUDA admission.

Continuous employee sightings no more than 60 seconds apart form a per-camera segment. Today's **LIVE** calculation bridges gaps up to `ATTENDANCE_LIVE_GAP_MINUTES` (default 35); a finished local day's **FINAL** calculation bridges up to `ATTENDANCE_DAY_GAP_MINUTES` (default 120). Longer absences are subtracted. A nearby exit/entry pair removes its door gap even when short. Reports use `ATTENDANCE_UTC_OFFSET_MINUTES` (default **UTC+05:00**), not browser/server local time; midnight splits time.

Faces and reviewed person crops can establish identity. Automatic body matching requires two confident observations and an anchor captured on the same organizational day. Older/undated examples are available for suggestions, and competing identities can block automatic attribution. Similar clothing remains a risk; review the timeline. Add manual presence or exclude a wrong automatic span with an operator name and reason. Corrections are at most 24 hours, cannot end in the future, and can be revoked without deletion. JSON/CSV reports share one calculation and allow up to 366 inclusive dates.

**Upgrade warning:** attendance-v1/v2 → v3 deletes old events, sessions, evidence, review/coverage history and `presence_sessions` after a verified `data/backups/pre-attendance-<UTC>.db` backup. Employees/photos/cameras/gates remain. Operator-v6 initializes `time_tracking = ai_enabled` for existing profiles. New history starts with new observations. Setup-transfer-v4 includes this switch; v3 imports inherit AI, v1/v2 imports enable it.

`PresenceFlusher` writes memory observations every second and retries database failures, exposed as `PERSISTENCE_ERROR`. Pending door crossings are bounded at 1000; overflow drops the oldest and increments `dropped_crossings`. Unsaved memory is not crash-durable. There are no review queues, coverage blockers, admission checks or attendance evidence-retention setting.

**Human journal** at `/global` remains separate: generation-bound visits, including people without usable faces/body crops. UUID detail pages are `/global/visits/{uuid}`; links appear only after durable acknowledgement. The journal's probabilistic cross-camera archive is not work-time authority. Restart closes open visits at their last real observation and starts an empty live appearance gallery; new global IDs are allocated by SQLite.

`JOURNAL_DEGRADED`/`JOURNAL_GAP` mean completeness is not established. Accepted work is retried in order; saturated generations close at the admitted cutoff before continuity resets. Shutdown reports unresolved work honestly. Disable cameras with history or pending journal generations instead of deleting them. `JOURNAL_IMAGE_KEEP_DAYS` defaults to30, range1–365, applied on next startup. Hourly purge removes visit images, never visit/event metadata, employee samples or the legacy archive; maintenance runs even with live AI disabled.

On a visit, **Обучить по человеку** uses the previewed single-person crop, including when no face qualifies. Use the original capture time for a dated upload, or leave it blank to allow suggestions only. Explicit accept/reject changes future comparisons, not past hours; an upload is independent of the visit label. Use retained feedback history to audit or revoke a decision. **Образец лица** still requires a qualified face sample and obeys the 15-sample limit. Exact inputs and digests are rechecked; retry an unclear response unchanged. Model outage does not disable identity correction, history, or undo.

**Scene calibration** on the camera page uses a frozen native frame: at most 2 installation-wide, TTL 300s. Floor/object outlines and measured four-corner planar references are separate from the finite entrance gate and the camera's time-tracking switch. CPU MobileSAM suggestions require explicit operator prompts, acceptance into the draft and a separate save. Disconnected/holed masks can yield no candidate; manual editing remains available. No physical store dimensions or hidden floor are inferred. Grid/rectification are approximate, lens distortion is not silently corrected, and hidden/clipped feet have no metric label without removing the person.

Source replacement/disable invalidates snapshots/jobs and leaves saved geometry STALE. Freeze again and explicitly reconcile the preserved draft. Snapshot expiry blocks editing-token save/AI use, not a previously CURRENT saved calibration on the unchanged camera. Physical movement with an unchanged source/stream is not automatically detectable. `GLOBAL_GALLERY_TTL` expires only live appearance identities; legacy archive history is not automatically age-purged.

Topology is **opt-in**: adapt `topology.json.example` using app camera IDs, set `TOPOLOGY_CONFIG`, restart. Only explicitly listed directed transitions restrict their min/max time; **unlisted edges remain allowed**, and reverse edges are separate. The file's existence does not enable it, and topology does not define attendance roles or hours.

This is not a payroll-readiness guarantee. Schedules, payroll and overtime calculation are not implemented; face recognition is not anti-spoofing/liveness verification.

## 5. Manual recording and archive playback

On a camera page, explicitly start **Локальная запись** for **1–1440 minutes**, after confirming retention. Default/max request duration is 24 hours, not retention. Stop finalizes the last usable partial segment. Recording uses a separate FFmpeg process, copies H.264/HEVC video without audio, and does not run recognition or generate attendance events.

`RECORDING_ROOT` defaults to `data/recordings` (relative paths resolve from the app root). Defaults: 14-day retention, **150 GB** total media budget, **2 GB** free-space reserve. Active files and playback cache count toward the budget; safe old unoccupied files can expire earlier under pressure. If space cannot be freed safely, recording/playback stops rather than exceeding policy. Timestamps approximate server receipt, not camera exposure.

At `/recordings`, choose camera, `local` or `dahua`, and a search interval up to 24 hours. Browser input/display uses browser time; API timestamps require explicit UTC offsets. Remote Dahua times use the separately confirmed device offset. Access/protocol failures are not reported as a successful empty archive.

Select a segment/time for progressive browser HLS playback. Requires FFmpeg/ffprobe and `libx264`; H.264/HEVC are transcoded without audio. hls.js is served locally, with native HLS where supported. Only **one converter** is allowed; one playback covers at most one hour of continuous recording. ±10-second/time jumps beyond the buffer create a new request; actual gaps require choosing the next recording. Playback speed is 1×.

Cache is capped at 2 GB within the media budget. After cache expiry, resume creates a request at the saved historical time, not live. Leaving/changing playback closes that playback, not manual recording. Interrupted recordings are marked interrupted on restart and are not resumed. Historical local files remain associated with their old source/time; playback never updates work hours or offers employee/face search.

Windows storage ownership and Job containment fail closed. Unsupported/unavailable containment/storage can return 503; this is not a reason to bypass isolation or run extra workers.

## 6. Settings, diagnostics and Telegram

Settings precedence is **process environment > operator JSON > root `.env` > defaults**. They are loaded at startup, not hot-reloaded.

`/settings` edits only allowed next-start values and shows active/pending values. Save does not interrupt cameras/recording or restart the app; restart normally afterwards. Enabled camera readers restore, manual recording does not. Recheck recognition after threshold changes; there is no attendance commissioning step. Gap-setting changes alter report calculation from stored observations. Environment-controlled fields are locked; reset removes only the selected operator override.

The default file is `data/operator-settings.json`; `OPERATOR_SETTINGS_PATH` can place it elsewhere. Version conflicts return 409 and retain the draft for explicit reconciliation. Invalid/unknown operator JSON settings fail startup safely; unknown `.env` keys are ignored. Telegram token fields are write-only: blank keeps the secret, explicit confirmed clearing removes it. Protect the file with OS permissions.

`/debug` refreshes every 5 seconds while visible, marks disconnected data stale, and isolates section failures. Diagnostics include tool availability, loaded model providers, camera frame health/reconnects, analysis FPS/frame age/p95/queues, journal and persistence errors, recording/storage usage, media processes/playbacks and the latest CGI/archive result. A green connection probe does not prove recognition quality or complete work-time history.

Read-only endpoints:

```http
GET /api/debug/status
GET /api/debug/events?after=0&limit=100
GET /api/debug/export
GET /api/attendance/status
GET /api/cameras/1/status
GET /api/recordings/status
```

The support export contains allowlisted diagnostic/settings projections, not a DB backup or raw log/file viewer. The in-memory ring retains up to 200 current-run coded events, without original exceptions, secrets, stream URLs or process arguments.

**Telegram:** explicitly enable `TELEGRAM_ENABLED`, configure a BotFather bot, add it to the intended group and preferably set `TELEGRAM_CHAT_ID`. Otherwise `/start` discovery caches a chat in `data/telegram_chat_id.txt`, which can also be a private chat. Blank token or `TELEGRAM_ENABLED=false` disables notifications; settings changes need restart. `TELEGRAM_NOTIFY_PRESENCE` sends “На месте” after the first committed employee appearance of the organizational day; there is no departure message. Optional global-transition notifications can include photos. HTTPS to `api.telegram.org`, a 200-item in-memory queue and three attempts do not guarantee delivery. Images leave this machine.

## 7. API safety and troubleshooting

Send **`X-Operator-Request: 1` on every mutating request**, including camera probes/discovery, recordings/playbacks and settings; any `Origin` must match the app. This is a trusted-network request guard, not authentication. Example using an actual saved camera ID:

```http
POST /api/cameras/1/test
X-Operator-Request: 1
```

Use current bodies/revisions/UUID request IDs from `/docs` and [README examples](README.md#curl-примеры). Do not use obsolete employee JSON creation, individual photo upload/delete or global-person merge examples. Setup transfer has stricter localhost-only rules below.

| Symptom | Check |
|---|---|
| Camera test fails | Server→device access, credentials, ports, channel/stream, tool and Windows containment readiness. |
| Test passes, preview stalls | Camera status frame age, errors/reconnect count; test does not prove sustained decoding. Try a suitable substream and inspect source/network health. |
| Video but unavailable AI/photos | Actual model/provider errors, complete compatible models, `AI_ENABLED`/per-camera AI, accepted active employee photos and live face quality. |
| No automatic work time | `/api/attendance/status`: camera enabled/AI/time-tracking switches, live worker, model/gallery availability and recorder errors; then inspect real detections. Door calibration and CUDA are not admission requirements. |
| Recording/playback unavailable | `/debug`: containment, storage ownership, quota/free space, FFmpeg/ffprobe/libx264, archive permissions/confirmed device offset. |
| Config edit appears ignored | Compare active/pending values and precedence; restart. Do not reconnect every camera manually. |
| `INSTALLATION_BUSY` / `INSTALLATION_BUSY_OR_RECOVERY_REQUIRED` | Stop both server and watcher. Check for an interrupted update and use `update.bat recover`; do not remove lock files or `pending.json`. |
| `INSTALLATION_RUNTIME_MISSING` / `INSTALLATION_SELECTOR_INVALID_OR_RUNTIME_MISSING` | Check the selected runtime and installation prerequisites. Do not delete the selector to force a legacy fallback. |
| `BACKUP_PATH_CONTAINMENT_UNRESOLVED` | The updater cannot prove path separation across namespaces. Review verified local paths; never bypass the guard or redirect a live database just to pass it. |

## 8. Backup and history protection

Stop **watcher and all application processes** before a filesystem backup/restore. A lone copy of a live SQLite `.db` is unsafe: committed changes may still be in `-wal`. Use a consistent SQLite backup procedure or, after stopping, retain the database and any remaining `-wal`/`-shm` as one set. Never delete WAL manually.

Back up application code, the actual `DATABASE_URL` location, `data/` (including `data/deployment/`), `.env`, the operator-settings file (including an external override path), models, retained `.runtimes/` environments and the topology in use. For a restore including video, also copy the complete `RECORDING_ROOT`, even if outside `data/`; a DB/index cannot recreate missing media. Update snapshots retain runtime/model generations in place, rather than copying their contents into each snapshot. Neither schema-migration nor update snapshots are a full installation backup. Verify restoration on a separate installation.

SQLite contains camera credentials, face embeddings/thumbnails, attendance history, human visits, learning examples, legacy/global observations and recording metadata. Raw video/cache live under the media root. Protect all of them and backups with OS access controls. Employee/camera history or pending journal work prevents deletion (409): deactivate/disable instead. Workplace archiving preserves assignments. Video and visit-image retention are separate policies; the legacy/global archive is not automatically purged by age.

## 9. Encrypted setup transfer — local only, no video

Use `/settings` → **Перенос на другой компьютер** directly on the app machine through `localhost` (remote desktop is fine). LAN/public/proxy transfer requests are rejected; forwarded headers are not accepted. Export/import still requires the operator header and matching Origin when present.

Use the same application/dependency version (`cryptography>=46` is retained) and compatible declared `face_model_id` on both machines; model files themselves are not exported. V1 is a data migration decoder, not a legacy model backend. V2 checks each sample's actual provenance; compatible vectors remain unchanged, valid legacy thumbnails are re-embedded, and unusable samples remain stored without matching provenance. Preview reports reencoded/reenrollment/scene-review counts.

1. Export a `.nmsetup` with a unique **12–1024 UTF-8-byte** passphrase, repeated in the form. Maximum file size: **64 MiB**. The passphrase cannot be recovered.
2. Move the encrypted file and communicate its password separately.
3. Start the destination with an **empty database**. Preview the file, compare counts/warnings, then explicitly confirm import. Non-empty destinations are rejected: no merge/overwrite.
4. If the response is lost, retry confirmation using the unchanged form/file/password; do not clear it and invent a different request.
5. Restart normally. Enabled camera readers restore, recording does not. Check model readiness, camera AI/time-tracking switches, door geometry and network reachability; there is no separate attendance commissioning step.

Included: camera credentials/live/archive setup, disabled door-calibration geometry, camera profiles (including AI/time-tracking switches in current exports), workplaces/assignments, employee records, saved face thumbnails/embeddings and paired model/alignment provenance, plus descriptive scene geometry/reference dimensions. Imported scenes have source revision zero and require explicit review/resave; visits, history, video and frozen/assistance images remain excluded.

Excluded: video, recording metadata/cache, attendance/observation history and evidence, operator learning history (including rejected decisions and reference crops), app/operator settings, `.env`/Telegram, topology, models, Cloudflare/WARP/VPN and routing. Reconfigure network access separately. **This is setup migration, not a full backup.** Current export is v6; imports v1–v5 remain supported.

## 10. Private offline evaluation

Use `tools/evaluate_cctv.py`, not the server entry point, for local clip evaluation. Its manifest lists local clip/annotation/enrollment paths; it must not contain camera credentials or recorder URLs. Relative paths resolve against the manifest. Keep clips, anonymous labels, thumbnails and reports under ignored `data/evaluation/`, never in Git.

The runner establishes `NA_MESTE_EVALUATION_ROOT` before importing application modules. This internal bootstrap requires an existing absolute temporary directory and bypasses deployment JSON, `.env`, ambient application settings and secret sources. SQLite/media/topology are redirected there and Telegram is disabled. Do not set this variable for the production server.

Decode throughput, analyzed throughput and preview throughput are different measurements. Replicated copies of one view measure load, not multi-store accuracy. Without operator-confirmed enrollment-to-video labels, employee recognition is `NOT_EVALUATED`. Record the actual GPU; an RTX 4070 result cannot certify an RTX 5060 Ti.

Manifest v1 `identity_labels` must be operator-confirmed, time/visit-held-out enrollment-to-video truth, including unknown visitors. The tool trusts that input; it does not independently verify enrollment-photo dates or visit provenance. False labels or reused enrollment visits can produce optimistic metrics. Native quality eligibility is measured before live-worker admission/matching; zero admitted frames cannot remove eligible-known misses.

Recognition acceptance requires >=90% recall on eligible-known visits, zero wrong employee confirmations across known/unknown visits, and complete attributable confirmation evidence. Every published confirmed identity needs unambiguous labeled ground truth within 0.125s; an intervening unscored confirmation remains incomplete even if corrected later. Supply denser timestamps in the existing annotation format where needed; the runner never interpolates identities. Missing/partial labels, missing unknown coverage, or unattributable confirmations cannot certify acceptance. These are evaluation criteria, not an application startup or attendance-admission switch.

The runner now exercises the actual `AIWorker`, deadline scheduler, durable journal/acknowledged body links, one production preview cache and separate live/enrollment face owners. Use explicit reviewed local scene prompts via `--scene-prompts`; no eligible enrollment-quality face means concurrent enrollment is `NOT_EVALUATED`, not a fabricated workload. Prompt format: `{version:1,prompts:[{clip_path,source_camera_key,time_seconds,kind,positive_points,negative_points,box}]}`, with local clip paths relative to that file, normalized points and `kind` floor/object.

Optional appearance work is budgeted against estimated native cost and remaining live-deadline slack. Native inference uses one person crop per call to avoid CUDA batch-shape changes; queued work can still be grouped for scheduling. Conservative timing estimates may defer appearance linking after a latency spike; person tracking and durable local visits do not depend on it.

Use the interpreter selected in `data/deployment/runtime.json`; replace `RUNTIME_ID` below with its directory name. A legacy installation without a selector uses its existing `.venv` or `venv` instead. The evaluation inputs below are private operator-supplied files, not assets shipped with the repository.

```bat
.runtimes\RUNTIME_ID\Scripts\python.exe tools\evaluate_cctv.py --manifest data/evaluation/store-recording.json --scene-prompts data/evaluation/scene-prompts.json --copies 10 --duration 900 --device cuda --report data/evaluation/production-replay-10.json
```

Warmup 30s is excluded; compare ordinary >=4.5 FPS (target 5), attendance >=8 FPS (target 10), p95 receipt-to-publication <=1s, worst rolling 60s windows, OOM/queues, journal integrity and concurrent-workload prerequisites. Run 30 copies only after 10 passes. Repeated single-view load does not establish multi-store accuracy or camera-exposure latency. Empty AI-floor output remains an unmet AI-floor acceptance result; never fill holes or fabricate an outline to clear it.

### Measured provisional result — 2026-11-16

Historical measurement of the revision named below, not a benchmark of current `main`. Its former commissioning terminology does not describe the current all-camera accounting workflow.

The corrected 900s/10-camera replay used revision `e7b3bf1267bf145a5083ef4b612cdf75f72a600f`, RTX 4070 12GB, ten independent native 1920×1080/15FPS software decoders, and a 30s excluded warmup. Private report: `data/evaluation/rtx4070-production-10-budgeted-fixed.json`. Other desktop GPU processes were present; this is a contaminated provisional result, not RTX 5060 Ti certification. Later label-scoring/report-only changes were not part of that measured source snapshot.

| Gate | Measured | Required |
|---|---|---|
| Ordinary analyzed FPS, each camera | 1.000–1.055 | >=4.5 |
| Attendance analyzed FPS, each camera | 1.330–1.349 | >=8 |
| Per-camera p95 receipt-to-publication | 0.664–0.763s | <=1s |
| Worst-window p95 receipt-to-publication | 0.775–0.964s | <=1s |
| Anonymous person recall | 23.91% | >=90% |
| False-positive fraction | 7.83% | <=5% |
| Identity switches/person-minute | 12.50 | <=2 |
| Durable observed-track visits | 32,640/32,640 | No loss/degradation |

**Not deployment accepted.** All camera FPS and anonymous quality gates failed; 30 cameras were not attempted. No OOM/runtime errors, persistent journal growth, gaps, orphan/duplicate/missing visits or unresolved shutdown work were observed. Seated/occluded/distant recall was 23.35%/23.19%/1.21%; sparse analysis left 6,424 annotated opportunities without nearby inference. Journaling every observed track does not mean every visible person was detected.

Remaining measured stage costs include per-camera person p95 about 37–38ms, combined face p95 109–130ms, and optional appearance chunk p95 373–399ms. Cost-aware deferral reduced optional work to 1,342 body crops/51 acknowledged links; it did not establish minimum throughput. The run returned 11,705 preview responses and 71 usable object suggestions, but zero usable floor suggestions. Employee identity accuracy, eligible concurrent enrollment, attendance crossing/commissioning, and target-GPU capacity remain unverified. Manual calibration remains available; it is not an AI-floor acceptance pass.
