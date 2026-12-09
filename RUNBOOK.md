# Camera monitoring: operational runbook

Local FastAPI app: Dahua RTSP → detection/tracking/employee faces → all-camera presence segments and work-time reports. Local video recording is started manually or by a per-camera schedule (24/7 or weekly windows), independent of AI.

**No application authentication.** Use localhost or a firewall-restricted trusted LAN/VPN only; never expose the app publicly. An operator name or `X-Operator-Request: 1` is not a verified identity.

More detail: [README](README.md) (install/run), [docs/REFERENCE.md](docs/REFERENCE.md) (UI, API, tracking, configuration), [ATTENDANCE.md](ATTENDANCE.md) (work-time rules).

## 1. Install and run

**Install (Windows 10/11 x64):** run `install.bat` (`install.bat cpu` / `install.bat nvidia` forces a profile; NVIDIA is auto-detected). It installs CPython 3.12 with winget if missing, creates `.venv`, installs the hash-pinned libraries from `requirements/windows-<profile>.lock`, downloads checksum-verified FFmpeg into `bin/`, downloads and converts the licensed models into `models/store-v1` (long, several GB; the temporary `.model-build` environment is deleted on success) and creates `.env`. Re-running skips finished steps and builds whatever is missing; a failed step (for example FFmpeg without internet) does not cancel the others. FFmpeg set through `FFMPEG_PATH` in `.env` counts as installed. An existing `.env` and `data/` are never changed. The window stays open and ends with `Готово`, or `НЕ ЗАВЕРШЕНО` listing the failed steps. The NVIDIA driver and the [Microsoft Visual C++ Redistributable x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) are not installed by the script.

A new `.env` binds `APP_HOST=127.0.0.1`. For a trusted LAN set `APP_HOST=0.0.0.0` and restrict access with a firewall: there is no authentication. An existing `.env` is never overwritten. To rebuild the models, delete `models/store-v1` and run `install.bat` again.

**Update:** stop the server, get the new code (`git pull`), run `install.bat` again, then start the server. Back up `data/` and `.env` first (section 8).

**Run:** `start_server.bat` uses `.venv` (then `venv`). Open **http://localhost:8000** unless `APP_PORT` is changed; API reference: `/docs`.

**Live face check:** from another terminal in the same installation, run
`start_server.bat probe 3` (replace `3` with the camera ID in `/cameras/3`).
After the start message, walk past that camera at the usual distance.
The one-minute report uses existing AI results to show detected face sizes,
match scores and reason codes. No second server, model runs or recordings.
Repeat the command for a separate close-up pass. Reports
under `data/face-probe/` contain no images, names or embeddings; the operator
and the running app must both have write access there. The probe does not
change face thresholds or attendance.
Live recognition retries a missing or weak single face once at half the detector input size on the same native crop. Multiple faces are not retried; enrollment, similarity thresholds, and confirmation rules are unchanged.

**Video support is Windows 10/11, one application process.** Windows Job containment is required for all media children; there is no non-Windows fallback. Tool search is `FFMPEG_PATH` plus sibling ffprobe → project `bin/` → PATH.

Models are separate assets, not included in Git or setup transfer:

| Asset | Behavior |
|---|---|
| `models/store-v1/manifest.json` | Authoritative source hashes, provenance, preprocessing and component readiness; selected by `AI_MODEL_MANIFEST`. |
| `person` | Full D-FINE-S COCO detector. Missing/invalid component is a visible analysis outage. |
| `face_detection` / `face_recognition` | YuNet / AuraFace. Unavailable models or gallery do not suppress anonymous person tracking. |
| Runtime face-session failure | `FACE_MODEL_UNAVAILABLE`: real person observations and generation-bound journal visits continue anonymously. Stale face votes/confirmations are cleared; retries keep the existing face cadence and recovery requires new evidence. No attendance credit is granted from failed face work. A person-detector failure still resets analysis continuity and uses the existing outage backoff. |
| `body`, `scene`, `scene_detector` | Retired at runtime. Declared entries remain compatible; the application neither hashes their files nor loads their models. |

The model preparer pins sources and hashes, retains notices, checks graphs and real inference, and publishes only after validation. Upstream license grants do not independently guarantee training-data rights. Run **one server process**, no reload/multiple uvicorn workers: readers, tracks and queues are process-local. `AI_ENABLED=false` disables live inference, not the separate enrollment engine. No runtime path downloads models.

Startup automatically restores readers for all saved enabled cameras. Connecting is asynchronous; wait for `ONLINE`. Do **not** edit/save every camera after restart. Manual recording is not resumed.

### Unattended Windows launch

`run_server_task.bat` can be started at logon (shortcut in `shell:startup`). It waits while the configured port is busy, appends server output to `data/app_run.log` and restarts the server five seconds after it exits. Run only **one copy**: a busy port does not prove that this application owns it. Stop it before maintenance, otherwise the server starts again, and restart it after changing `APP_PORT`.

## 2. Connect Dahua devices

The **server**, not the browser, must reach the device. Enable RTSP and obtain its credentials/channel settings. The wizard supports a direct Dahua camera or a Dahua recorder, with CGI channel discovery or manual channels; this is not ONVIF or general network discovery.

At `/` (**Камеры**), choose **Добавить устройство**:

1. Enter a bare hostname/IP, separate RTSP port (normally 554), username and password. Do not enter a URL, credentials or port in the host field. IPv6 is accepted with or without brackets. In an edit or test, a blank password is allowed only if the host, RTSP port and username are unchanged.
2. For a recorder, set the HTTP/HTTPS scheme and port (normally 80/443) to discover channel titles through CGI, or enter channels **1–64** manually. Discovery requires an explicitly entered password; the HTTP parameters are not saved. Lack of CGI permission does not prevent manual RTSP setup. Choose a name and `main` (subtype 0) or `sub` (subtype 1) per selected channel.
3. Probe the connection, then save and inspect the live preview. The connection test probes metadata; it does not save/start a reader or prove sustained decoding. Saving an enabled camera starts its reader; disabled cameras can be saved for later. Opening preview does not itself start a stopped reader.
4. Selected recorder channels save in one atomic batch: invalid/duplicate sources reject the batch, without a partial set. Saving a camera does **not** start recording or enable time tracking.

The supported RTSP path is:

```text
rtsp://USER:ENCODED_PASSWORD@HOST:PORT/cam/realmonitor?channel=1&subtype=1
```

CGI title discovery and live RTSP are independent. HTTPS certificates are verified; redirects/system proxies are not used for CGI. Real compatibility depends on device/firmware and permissions, not merely a successful protocol fixture.

Changing host, RTSP port, credentials, channel or stream stops active recording. Cameras with history cannot be deleted: disable them.

## 3. Employees and workplaces

`/employees`: search names/external IDs, filter workplace/activity, inspect accepted-photo count and remediation flags. **Добавить сотрудника** opens `/employees/new`.

- Supply first name and surname (each 1–74 trimmed characters), optional external ID/workplace labels, and **1–15 photos**. Selecting files only builds a draft. Creation and final photo-set replacement are atomic: one rejected photo saves nothing.
- Accepted files are still JPEG/PNG, ≤15 MiB and ≤20 million pixels each. Exactly one face is required; smaller face-box dimension ≥`max(80, FACE_MIN_SIZE)` px, detector confidence ≥0.80, valid aligned 112×112 face and Laplacian variance ≥20. Bad alignment, blur, low confidence and a confident match to another active employee **reject**, not merely warn.
- The detail page has **Данные**, **Обычные фотографии**, **Эталоны с камер** and **Часы за 30 дней** (the last 30 local calendar days, with **Открыть отчёт**), explicit photo save/cancel and conflict recovery. Edit metadata/photo sets using the revision from the latest response. On 409, reload the current version, inspect the retained draft, then explicitly reapply it. Camera references (section 11) are listed separately, do not count towards the 1–15 ordinary photos and are never removed by an ordinary photo save. An employee who still has camera references or labels cannot be deleted (409): revoke them first.
- Only embeddings/aligned thumbnails are retained, not original uploads. Old incomplete records can be repaired without changing their ID/history. Employee deletion is blocked when history exists; deactivate instead.
- Pending journal identifications also block employee deletion, including commands already taken by the writer. A later lost, closed or conflicted visit still preserves the former employee through its durable identification history; clearing live identity does not permit deleting that history.
- Gallery startup retains valid matching model/alignment vectors unchanged, including samples without thumbnails. Other samples are re-embedded only from valid stored 112×112 aligned JPEGs. Unconvertible samples remain stored but cannot match. Changed owners advance their employee revision once with the gallery revision; a compatible restart writes nothing. Stored/usable counts describe provenance; readiness separately reflects face-engine and gallery availability.
- Photo preparation shares one nonblocking enrollment lease; overlapping requests return `503 ENROLLMENT_BUSY`, not concurrent unbounded CUDA work. Replaying a committed create request retains its original receipt.

Workplaces are optional labels, not schedules, time zones, geofences or attendance admission. Create one beside the selector or manage them at `/settings`; multiple assignments are supported. Archiving preserves assignments/history. An archived label may be retained or removed from an existing employee, not newly assigned; there is no hard-delete workplace action.

## 4. Attendance versus observation archives

**Current accounting** is `/presence` (**Рабочее время**) and `/api/attendance/*`. Enable **Учёт времени** on each participating camera (this also enables AI; turning AI off turns time tracking off). New cameras start with time tracking off. Zone does not restrict accounting.

Screens: `/presence` tab **На месте** shows employee tiles grouped by workplace with a count «N из M»; tab **Отчёт** (week, month, quarter, year or custom period) shows totals per employee that expand to months, days and the day's sessions; CSV/Excel use the same filters.

Continuous employee sightings no more than 60 seconds apart form a per-camera segment. Today's **LIVE** calculation bridges gaps up to `ATTENDANCE_LIVE_GAP_MINUTES` (default 35); a finished local day's **FINAL** calculation bridges up to `ATTENDANCE_DAY_GAP_MINUTES` (default 120). Longer absences are subtracted. Reports use `ATTENDANCE_UTC_OFFSET_MINUTES` (default **UTC+05:00**), not browser/server local time; midnight splits time.

Work time uses only face-confirmed presence segments. Legacy appearance-only segments remain in the database but do not count, including when past days are recalculated. JSON, CSV and Excel share that calculation and allow up to **7305** inclusive dates (JSON `group=day|month|total`); a longer or reversed range returns 422 `REPORT_RANGE_INVALID`.

**Upgrade warning:** the current schema is attendance-v4 / operator-v12. An upgrade from before operator-v9 removes retired feature data after a verified `data/backups/pre-attendance-<UTC>.db` backup, including committed WAL data. Employees, enrollment samples, cameras, camera source revisions, journal visits and events, presence segments and local recordings are retained. The v9 → v10 upgrade retains camera groups and assignments; v10 → v11 adds a camera-row marker and a presence index. The v11 → v12 upgrade adds empty face-collection tables without starting collection or changing the gallery. See [the migration details](ATTENDANCE.md#хранение-и-обновление-схемы).

**Camera-face collection is off by default.** A migration does not start a session. Set `FACE_COLLECTION_ENABLED=true` only for an authorized, access-controlled deployment. The operator request header is not authentication. Keep `FACE_COLLECTION_ROOT` private, outside `static/`, on storage dedicated to this installation; do not share it between databases. A session selects cameras without enabling their AI, attendance or recording. Restart interrupts collection rather than resuming it. Disabling operator access does not suspend cleanup of previously stored material while the application is running. A stopped application cannot enforce expiry, and deleting an active copy does not erase backups. Collection, labels and the threshold report never rewrite existing attendance segments, journal visits or hours. A camera reference that an operator explicitly adds changes the gallery at once, so it affects **future** recognition and therefore future segments and hours; revoking it does not rewrite the past either. Procedure: section 11.

`PresenceFlusher` writes memory observations every second and retries database failures, exposed as `PERSISTENCE_ERROR`. Unsaved memory is not crash-durable. There are no review queues, coverage blockers, admission checks or attendance evidence-retention setting.

**Human journal** at `/global` remains separate: generation-bound visits, including people without usable faces. UUID detail pages are `/global/visits/{uuid}`; links appear only after durable acknowledgement. The journal is not work-time authority. Restart closes open visits at their last real observation.

`JOURNAL_DEGRADED`/`JOURNAL_GAP` mean completeness is not established. Accepted work is retried in order; saturated generations close at the admitted cutoff before continuity resets. Shutdown reports unresolved work honestly. Disable cameras with history or pending journal generations instead of deleting them. `JOURNAL_IMAGE_KEEP_DAYS` defaults to 30 (1–365); new captures use the saved limit without restarting. Hourly purge removes visit images, never visit/event metadata, employee samples or the legacy archive; maintenance runs even with live AI disabled.

`/global` (**Журнал**) lists visits as cards, loaded in pages. Filters (camera group including «Без группы», camera, employee, unknown only, last-seen period in UTC) are applied before paging. A visit shows its details, saved person image, aligned face and events; the employee name comes only from face recognition and cannot be edited there, and the journal does not change work hours.

This is not a payroll-readiness guarantee. Schedules, payroll and overtime calculation are not implemented; face recognition is not anti-spoofing/liveness verification.

## 5. Local recording and playback

Recording is configured in two places that edit the same camera profile: the camera page → **Запись** tab, and **Записи** → **Управление записью** → *Камера для настройки*. Both offer **Только вручную / 24/7 / По неделе** and manual recording for **1–1440 minutes** after confirming retention. Default/max API request duration is 24 hours, not retention. Stop finalizes the last usable partial segment. Recording uses a separate FFmpeg process, copies H.264/HEVC video without audio, and does not run recognition or generate attendance events.

Automatic recording is configured by camera profile: `continuous_recording=true` selects 24/7; otherwise `recording_intervals` applies (empty means manual only). In the UI, **По неделе** edits the windows (they may cross midnight), **24/7** keeps them, and **Только вручную** clears them. Windows use the site's attendance UTC offset, not browser time. A mode save with a stale revision is refused with 409 and the draft is not applied. A disabled camera never auto-records; hidden cameras and cameras without AI can still record. One camera has one recorder; an overlapping manual start returns 409. When there is history, disable the camera instead of deleting it.

`RECORDING_ROOT` defaults to `data/recordings` (relative paths resolve from the app root). Defaults: 14-day retention, **150 GB** total media budget, **2 GB** free-space reserve. Active files and playback cache count toward the budget; safe old unoccupied files can expire earlier under pressure. If space cannot be freed safely, recording/playback stops rather than exceeding policy. Timestamps approximate server receipt, not camera exposure.

The **Записи** page opens on the last seven site-local days for all cameras. The period may be up to **366 days**; dates and times are site time (`ATTENDANCE_UTC_OFFSET_MINUTES`), not browser time. It shows recorder sessions for the period, a calendar of days with video, a camera list by group (filters: group, visible/hidden) and a one-day timeline with a lane per camera. A session shows recorder activity, not proof that video exists. Only video saved on the application computer is searched. `/recordings?camera_id=ID` preselects a camera. API timestamps require explicit UTC offsets; a timeline query covers at most 24 hours, sessions/days/cameras at most 366 days ([parameters](docs/REFERENCE.md#просмотр-видеозаписей)).

Click a lane, open a fragment by keyboard or enter an exact time to start progressive browser HLS playback; one lane plays at a time. Requires FFmpeg/ffprobe and `libx264`; H.264/HEVC are transcoded without audio. hls.js is served locally, with native HLS where supported. Only **one converter** is allowed; one playback covers at most one hour of continuous recording. ±10-second/time jumps beyond the buffer create a new request; actual gaps require choosing the next recording. Playback speed is 1×.

Cache is capped at 2 GB within the media budget. After cache expiry, resume creates a request at the saved historical time, not live. Leaving/changing playback closes only playback. On restart unfinished sessions become interrupted; scheduled cameras get new sessions when due, but manual requests are not resumed. Historical local files stay associated with their original source/time; playback never updates work hours or offers employee/face search.

Windows storage ownership and Job containment fail closed. Unsupported/unavailable containment/storage can return 503; this is not a reason to bypass isolation or run extra workers.

## 6. Settings, diagnostics and Telegram

Settings precedence is **process environment > operator JSON > root `.env` > defaults**. Deployment-only settings (such as port, DB path and stream options) still require an ordinary restart; existing operator overrides for hidden fields keep their priority. Editing files outside the UI does not itself hot-reload the running process.

`/settings` applies the exposed fields on save. A device change replaces the AI worker and enrollment models within the running process; cameras, local recording and the evidence writers keep running. If the new models cannot load or explicit CUDA cannot be used, the save is rejected and the old settings and worker are retained. The usual launchers need no special restart behavior. Recheck recognition after threshold changes. Gap changes recalculate reports from stored observations. Environment-controlled fields are locked; reset removes only the selected operator override.

The default file is `data/operator-settings.json`; `OPERATOR_SETTINGS_PATH` can place it elsewhere. Version conflicts return 409 and retain the draft for explicit reconciliation. Invalid/unknown operator JSON settings fail startup safely; unknown `.env` keys are ignored. Telegram token fields are write-only: blank keeps the secret, explicit confirmed clearing removes it. Protect the file with OS permissions.

`/debug` refreshes every 5 seconds while visible, marks disconnected data stale, and isolates section failures. Diagnostics include tool availability, loaded model providers, camera frame health/reconnects, analysis FPS/frame age/p95/queues, journal and persistence errors, recording/storage usage and media processes/playbacks. A green connection probe does not prove recognition quality or complete work-time history.

The page leads with a summary of seven subsystems (cameras, AI, face recognition, journal, recording, disk, Telegram); problem cameras are listed first and the others expand, and technical details are collapsed.

**Per-camera recognition-attempt statistics** (`/debug`, panel «Попытки распознавания лиц»; `cameras[].face_statistics` in `GET /api/debug/status`) cover **all fresh attempts on AI cameras in the last 15 minutes** (one-minute buckets in memory; no images, names or per-frame database writes), not the faces saved by collection, and do not need collection to be enabled. A restart, a model/policy change or a replaced camera opens a new window with a new start mark; old numbers are never shown under a new camera. Per camera: window start/length, frames processed, frames without usable recognition, deferred attempts and attempts, then six mutually exclusive outcomes over the attempts denominator (no face / rejected by quality or association / no candidate / below threshold / awaiting confirmation / confirmed). Reason details (e.g. small, blurry) overlap and have no total. An attempt is not a person: 12 confirmed attempts are not 12 people. Three states must not be confused: **«Камера без AI»** (not counted), **«Нет свежего измерения»** (worker not reporting, source changed, every frame of the window without recognition, or no frames yet; not a zero) and **«Измеренный ноль»** (frames processed, no attempts). `start_server.bat probe N` keeps its own one-minute format but uses the same classification.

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

**Telegram:** enable notifications, configure a BotFather bot, add it to the intended group and preferably save the chat ID explicitly. Otherwise `/start` discovery caches a chat for that bot in `data/telegram_chat_id.txt`; an old single-line file without bot identity is deliberately not trusted (it is not carried over to any bot), so send `/start` to the bot again if no explicit chat ID is saved. Blank token or disabled Telegram stops new delivery; already-started requests may finish. Use the test button to check the saved settings without revealing the token. `TELEGRAM_NOTIFY_PRESENCE` sends “На месте” after the first committed employee appearance of the organizational day; there is no departure message. HTTPS to `api.telegram.org`, a 200-item in-memory queue and three attempts do not guarantee delivery. Images leave this machine.

## 7. API safety and troubleshooting

Send **`X-Operator-Request: 1` on every mutating request**, including camera probes/discovery, recordings/playbacks and settings; any `Origin` must match the app. This is a trusted-network request guard, not authentication. Example using an actual saved camera ID:

```http
POST /api/cameras/1/test
X-Operator-Request: 1
```

Use current bodies/revisions/UUID request IDs from `/docs` and [reference examples](docs/REFERENCE.md#curl-примеры). Do not use obsolete employee JSON creation, individual photo upload/delete or global-person merge examples. Setup transfer has stricter localhost-only rules below.

| Symptom | Check |
|---|---|
| Camera test fails | Server→device access, credentials, ports, channel/stream, tool and Windows containment readiness. |
| Test passes, preview stalls | Camera status frame age, errors/reconnect count; test does not prove sustained decoding. Try a suitable substream and inspect source/network health. |
| Video but unavailable AI/photos | Actual model/provider errors, complete compatible models, `AI_ENABLED`/per-camera AI, accepted active employee photos and live face quality. |
| No automatic work time | `/api/attendance/status`: camera enabled/AI/time-tracking switches, live worker, model/gallery availability and recorder errors; then inspect real detections. |
| Recording/playback unavailable | `/debug`: containment, storage ownership, quota/free space and FFmpeg/ffprobe/libx264. |
| Config edit appears ignored | Compare active/pending values and precedence; restart. Do not reconnect every camera manually. |
| Collection start refused | `GET /api/face-collection/sessions` and the error `code`: `AI_DISABLED`, `CAMERA_DISABLED`, `CAMERA_AI_DISABLED`, `CAMERA_BUSY`, `SOURCE_CHANGED` (reselect cameras), `BASELINE_CHANGED` (gallery, owners, model or rules changed since the pilot's first start), `PILOT_WINDOW_CONFLICT`. |
| Session paused | The session `reason`: AI off, camera off/offline, gallery or policy changed (does not clear: stop it and start a new pilot), `MATERIAL_FULL` (quota/disk reserve; clears when space is freed), `MATERIAL_UNAVAILABLE`. |
| `/face-labels` says collection is disabled / API 503 `FACE_COLLECTION_UNAVAILABLE` | `FACE_COLLECTION_ENABLED` in `.env` and a restart; `FACE_COLLECTION_STORAGE_UNAVAILABLE` in the server log means the material folder is missing, empty/foreign or not bound to this database. |
| Setup import blocked | 409 `TRANSFER_FACE_COLLECTION_CLEANUP_REQUIRED`: the destination database already has collection data. Use a new empty installation (section 9). |

## 8. Backup and history protection

Stop **all application processes** (including `run_server_task.bat`) before a filesystem backup/restore. A lone copy of a live SQLite `.db` is unsafe: committed changes may still be in `-wal`. Use a consistent SQLite backup procedure or, after stopping, retain the database and any remaining `-wal`/`-shm` as one set. Never delete WAL manually.

Back up the actual `DATABASE_URL` location, `data/`, `.env`, the operator-settings file (including an external override path), and `models/`. For a restore including video, also copy the complete `RECORDING_ROOT`, even if outside `data/`; a DB/index cannot recreate missing media. Schema-migration snapshots are not a full installation backup. Verify restoration on a separate installation.

SQLite contains camera credentials, face embeddings/thumbnails, attendance history, human visits, retired learning/global tables kept for history, and recording metadata. Raw video/cache live under the media root. Protect all of them and backups with OS access controls. Employee/camera history or pending journal work prevents deletion (409): deactivate/disable instead. Workplace archiving preserves assignments. Video and visit-image retention are separate policies; the legacy/global archive is not automatically purged by age.

Face-collection material lives in `FACE_COLLECTION_ROOT` (default `data/face-collection`), bound to its database: an empty folder, a folder for another database or one without this database's owner marker is refused, and collection/cleanup then stay unavailable. Keep the folder with the database it belongs to. Backups contain the faces that were present when they were made; deleting a session, material or a camera reference in the application does not erase older backups, so agree their retention separately.

**Restoring.** Restoring the database together with a copy of its material folder works: if the copied folder (new location, new device/inode) carries the ownership marker of **the same database**, the marker is re-bound to the new location at startup and every referenced object is verified again. A folder belonging to another database, without a marker or with several markers is refused.

## 9. Encrypted setup transfer — local only, no video

Use `/settings` → **Перенос на другой компьютер** directly on the app machine through `localhost` (remote desktop is fine). LAN/public/proxy transfer requests are rejected; forwarded headers are not accepted. Export/import still requires the operator header and matching Origin when present.

Use the same application/dependency version (`cryptography>=46` is retained) and compatible declared `face_model_id` on both machines; model files themselves are not exported. V1 is a data migration decoder, not a legacy model backend. V2 checks each sample's actual provenance; compatible vectors remain unchanged, valid legacy thumbnails are re-embedded, and unusable samples remain stored without matching provenance.

1. Export a `.nmsetup` with a unique **12–1024 UTF-8-byte** passphrase, repeated in the form. Maximum file size: **64 MiB**. The passphrase cannot be recovered.
2. Move the encrypted file and communicate its password separately.
3. Start the destination with an **empty database**. Preview the file, compare counts/warnings, then explicitly confirm import. Non-empty destinations are rejected: no merge/overwrite.
4. If the response is lost, retry confirmation using the unchanged form/file/password; do not clear it and invent a different request.
5. Restart normally. Enabled camera readers restore and scheduled recording follows the imported camera profile; manual recording is not resumed, and a manual start for an imported camera is refused (409 `CAMERA_RESTART_REQUIRED`) until that restart. Check model readiness, camera AI/time-tracking switches and network reachability; there is no separate attendance commissioning step.

Included: camera connections and credentials, camera profiles (AI, time tracking, visibility and 24/7 recording settings), camera groups and weekly recording intervals, workplaces/assignments, employee records and saved face thumbnails/embeddings with model/alignment provenance. Camera references stay camera references after import: they are listed separately on the employee card, count towards their own limit (not the 1–15 ordinary photos) and can be revoked by `owner_token`; they carry their camera name and date as provenance, have no local pilot or source session and work without one.

Excluded: video, recording metadata/cache, attendance and journal history, app/operator settings, `.env`/Telegram, models, Cloudflare/WARP/VPN and routing, and all face-collection data (sessions, samples, labels, pilots, reports). Reconfigure network access separately. **This is setup migration, not a full backup.** Current export is v8; imports v1–v7 remain supported (v1–v6 ignore retired archive, calibration, scene and camera-zone settings); v1–v7 faces all become ordinary photos. Export refuses a damaged camera reference (`TRANSFER_CAMERA_REFERENCE_REPAIR_REQUIRED`) or more than 15 ordinary photos on one employee (`TRANSFER_STANDARD_FACE_REMEDIATION_REQUIRED`); import refuses a file with more camera references per employee than the local `FACE_COLLECTION_CAMERA_REFERENCE_LIMIT` (`TRANSFER_CAMERA_REFERENCE_LIMIT`).

**Cleanup-required import blocker.** If the destination database already contains any face-collection data (sessions, samples, labels, pilots, reports, camera references or `REFERENCE_LINEAGE_INCOMPLETE` marks), the transfer status and file preview report `destination_blocker: TRANSFER_FACE_COLLECTION_CLEANUP_REQUIRED` and the import is refused (409, same code); any other non-empty database gives `TRANSFER_DESTINATION_NOT_EMPTY`. Import never deletes or merges. Do not empty a working database by hand. To keep the journal or hours, import into a **separate new installation** with an empty database and its own `RECORDING_ROOT` and `FACE_COLLECTION_ROOT`. If the old installation is no longer needed, stop it, archive its database with `-wal`, material and settings in a protected place, verify the restore, then start the new one. «Удалить сеанс» removes a session's material but does not make a database with history empty.

## 10. Private offline evaluation

Use `tools/evaluate_cctv.py`, not the server entry point, for local clip evaluation. Its manifest lists local clip/annotation/enrollment paths; it must not contain camera credentials or recorder URLs. Relative paths resolve against the manifest. Keep clips, anonymous labels, thumbnails and reports under ignored `data/evaluation/`, never in Git.

The runner establishes `NA_MESTE_EVALUATION_ROOT` before importing application modules. This internal bootstrap requires an existing absolute temporary directory and bypasses deployment JSON, `.env`, ambient application settings and secret sources. SQLite/media are redirected there and Telegram is disabled. Do not set this variable for the production server.

Decode throughput, analyzed throughput and preview throughput are different measurements. Replicated copies of one view measure load, not multi-store accuracy. Without operator-confirmed enrollment-to-video labels, employee recognition is `NOT_EVALUATED`. Record the actual GPU; an RTX 4070 result cannot certify an RTX 5060 Ti.

Manifest v1 `identity_labels` must be operator-confirmed, time/visit-held-out enrollment-to-video truth, including unknown visitors. The tool trusts that input; it does not independently verify enrollment-photo dates or visit provenance. False labels or reused enrollment visits can produce optimistic metrics. Native quality eligibility is measured before live-worker admission/matching; zero admitted frames cannot remove eligible-known misses.

Recognition acceptance requires >=90% recall on eligible-known visits, zero wrong employee confirmations across known/unknown visits, and complete attributable confirmation evidence. Every published confirmed identity needs unambiguous labeled ground truth within 0.125s; an intervening unscored confirmation remains incomplete even if corrected later. Supply denser timestamps in the existing annotation format where needed; the runner never interpolates identities. Missing/partial labels, missing unknown coverage, or unattributable confirmations cannot certify acceptance. These are evaluation criteria, not an application startup or attendance-admission switch.

The runner now exercises the actual `AIWorker`, deadline scheduler, durable journal, one production preview cache and separate live/enrollment face owners. With no eligible enrollment-quality face, concurrent enrollment is `NOT_EVALUATED`, not a fabricated workload.

Run it with the application's interpreter (`.venv\Scripts\python.exe`). The evaluation inputs below are private operator-supplied files, not assets shipped with the repository.

```bat
.venv\Scripts\python.exe tools\evaluate_cctv.py --manifest data/evaluation/store-recording.json --copies 10 --duration 900 --device cuda --report data/evaluation/production-replay-10.json
```

Warmup 30s is excluded; compare analyzed FPS (>=4.5 for a target of 5), p95 receipt-to-publication <=1s, worst rolling 60s windows, OOM/queues, journal integrity and concurrent-workload prerequisites. Run 30 copies only after 10 passes. Repeated single-view load does not establish multi-store accuracy or camera-exposure latency.

### Measured provisional result — 2026-11-16

Historical measurement of the revision named below, not a benchmark of the current worker. It used two different analysis rates.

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

Remaining measured stage costs include per-camera person p95 about 37–38ms, combined face p95 109–130ms. Preview throughput, employee identity accuracy, eligible concurrent enrollment and target-GPU capacity were not established.

## 11. Camera-face collection and threshold report (stage 2)

Optional. For a limited time the app saves aligned faces that live recognition could not confidently name; an operator labels them; confirmed employee faces can be **explicitly** added to the gallery as camera references; a separate report compares the gallery before and after on an independent labeled set. Nothing is switched automatically: not the threshold, the gallery, the journal or hours.

**Acceptance meaning.** Stage 2 task S8 is accepted as «the functions work on the stand»: temporary database, synthetic faces/vectors, no real cameras, models or Telegram. It does **not** mean recognition accuracy improved; that was not measured on real cameras. The real pilot (S9) on working cameras, faces and gallery needs **separate permission** from the site owner.

### Enable

Deployment settings in `.env`, read at startup (not in `/settings`; changing them needs a restart). Off by default.

| Setting | Default | Meaning |
|---|---|---|
| `FACE_COLLECTION_ENABLED` | `false` | Enables `/face-labels` and the API. Disabled: the page says collection is off, the API returns 503 `FACE_COLLECTION_UNAVAILABLE`, references cannot be added (revoking one still works). |
| `FACE_COLLECTION_ROOT` | `data/face-collection` | Private material folder; a path inside `static/` is rejected. |
| `FACE_COLLECTION_MAX_BYTES` | 512 MiB | Material quota (1 byte – 16 GiB). |
| `FACE_COLLECTION_MIN_FREE_BYTES` | 2000000000 | Disk free-space reserve, separate from the quota. |
| `FACE_COLLECTION_TOP_N` | 3 | Best samples kept per local track (1–10). |
| `FACE_COLLECTION_CAMERA_REFERENCE_LIMIT` | 5 | Camera references per employee (1–5). |
| `FACE_COLLECTION_UNLABELED_DAYS` | 7 | Retention for unlabeled/«Пропустить» samples (1–30). |
| `FACE_COLLECTION_LABELED_DAYS` | 30 | Retention for samples labeled «Сотрудник»/«Не сотрудник» (1–90). |

Retention is stamped on a sample at capture and at every label change; lowering a setting does not shorten samples already stored. **Access control:** there is no authentication and `X-Operator-Request` identifies nobody. Enable only if an ordinary visitor of the site/network cannot reach `/face-labels` or the API (localhost, or a firewall-restricted trusted LAN/VPN), and the site owner has fixed the allowed cameras, legal basis, operators, retention and deletion procedure. If the database was ever used for collection, expiry cleanup continues while the app runs even with the flag off; a stopped app enforces nothing.

### Run a session

`/face-labels` (button **Разметка лиц** on the camera catalog, link in Diagnostics) → **Новый сеанс**: choose a **role**, duration (1–480 min, default 30), cameras (up to 200) and a pilot (new or existing). Start is refused when collection or AI is off, the model/gallery is not ready, a camera is disabled, has AI off or is already in another active session. Starting never turns on AI, time tracking or recording. If a camera was replaced or its source changed since the list was loaded, start fails as a whole (`SOURCE_CHANGED`); refresh and reselect.

- **«Для эталонов» (`REFERENCE`)**: samples are shown with the model's hint (a hint is not a label) and a face labeled «Сотрудник» can be confirmed as a reference.
- **«Для проверки» (`EVALUATION`)**: no hints; labels only, never references. These faces are the independent set for the report.

A **pilot** ties the two roles together. On its first start it freezes baseline gallery **G0** (IDs and hashes of compatible vectors, active employees, model, alignment, margin, capture rules). Later sessions of the pilot start only if all of that is unchanged (409 `BASELINE_CHANGED`); the two roles' windows must not overlap (`PILOT_WINDOW_CONFLICT`). **Collect both windows before adding the first reference.** During a pilot do not edit employee photos or the set of employees, and do not change the recognition threshold or minimum face size (the only capture settings editable in `/settings`) nor the margin, confirmation count and retry/window intervals (deployment settings in `.env` or the operator JSON, applied only by a restart): a running session pauses («Галерея изменилась» / «Условия сбора изменились»), a later session of the same pilot is refused (`BASELINE_CHANGED`), and a gallery pause never clears: stop it and begin a new pilot.

**Stop:** **Остановить сбор** ends intake at once, including the write queue (idempotent); saved samples stay. A session also ends on its own: deadline («Срок истёк»), server stop/restart («Прерван», never resumed), or a camera's source change/deletion (the camera leaves the session for good). Pauses: AI off, camera off or without AI, camera offline, gallery/policy changed, quota/disk reserve reached, material storage unavailable; all but the gallery/policy change resume by themselves. `GET /sessions` shows remaining time and `losses` (queue full, no space, …) with `losses_status` `COMPLETE`/`PARTIAL`/`UNKNOWN` (in-memory, `UNKNOWN` after restart).

**What is saved:** only the aligned 112×112 face (JPEG ≤32 KiB) and its vector, from the same attempt that live recognition already ran; never full frames, video or RTSP URLs. A face qualifies when its native smaller side is ≥ `max(48, LIVE_FACE_MIN_SIZE)`, detector ≥0.80, sharpness ≥20, the face-to-person association is unambiguous and the match is **weak or unknown**: best score below the live threshold or in `[threshold; 0.65)`, insufficient margin to the second employee, or an empty gallery. Confident matches are not saved. The best N per local track are ranked by size, sharpness, then detector score; once a label is saved the group is closed to new samples. The write queue is bounded (64 items, 8 MiB); on overflow or disk error the material is dropped, never visit events or hours.

### Label

**Очередь разметки** filters by camera, session, status and candidate (candidates exist only for `REFERENCE` sessions). A group is one local track of one camera. Select the faces that belong together (a track can mix people: deselect others), then choose **«Сотрудник»** (active employee list), **«Не сотрудник»** or **«Пропустить»**. If unsure, skip: skipping is not «not an employee». Outside input fields keys 1/2/3 choose the decision. The page shows how many faces change and asks to confirm. A group is accepted whole or returns 409 `LABEL_CONFLICT`; replaying the same UUID is safe. Correcting a label raises its revision; a sample already turned into a reference is locked until the reference is revoked (`SAMPLE_PROMOTED`).

### Label versus camera reference

| | Label | Camera reference |
|---|---|---|
| What it is | A record in the labeling queue. | A vector + thumbnail in the employee's gallery under **Эталоны с камер**. |
| How it appears | **Сохранить метку**. | Separate **Подтвердить эталон** on a sample labeled «Сотрудник» in a `REFERENCE` session, plus an explicit confirmation. Bulk labeling never creates references. |
| Changes the gallery | **Never.** | Yes: employee and gallery revisions advance and the live gallery is republished, so it affects **future** recognition (and the future segments and hours that follow from it); existing segments, visits and hours are never rewritten. `published: false` means committed but not yet live: repeat the same request or press **Обновить распознавание**. |
| Minimum face | `max(48, LIVE_FACE_MIN_SIZE)` px, with `LIVE_FACE_MIN_SIZE` as it was when the pilot started (not a fixed 48 px) | The same pilot value, `max(48, LIVE_FACE_MIN_SIZE at pilot start)` px, versus **80 px** for ordinary photos (`max(80, FACE_MIN_SIZE)`). |
| Limit | none | **5** per employee (`FACE_COLLECTION_CAMERA_REFERENCE_LIMIT`, at most 5), on top of 1–15 ordinary photos. A sixth is refused (`CAMERA_REFERENCE_LIMIT`); there is no automatic replacement: revoke one explicitly. |
| Revoke | Relabel (while not a reference). | **Удалить эталон** on the employee card, or `DELETE` with `owner_token`: removes only that vector; ordinary photos stay; the sample's label becomes editable again. |
| Lifetime | The sample's retention. | Independent of the material: survives its deletion until revoked. |

A refusal never loses the label. Other promotion refusals: employee revision conflict, inactive employee, label revision conflict, not a `REFERENCE` session, not labeled «Сотрудник», already a reference, sample unavailable/damaged, quality (`CAMERA_REFERENCE_QUALITY`), model/alignment changed (`FACE_MODEL_CONFLICT`), face matches another active employee (`CAMERA_REFERENCE_IDENTITY_CONFLICT`).

### Stop and delete material

- **Stop** only ends intake. Samples and labels stay until the samples expire; reports stay indefinitely.
- **Удалить сеанс** (button on a finished session; `DELETE /api/face-collection/sessions/{id}`) removes the session, its groups, samples with labels and the files. If saved reports depend on it, an explicit acknowledgement is required (`acknowledge_report_loss=true`, otherwise 409 `REPORT_DEPENDENCY`): the numbers stay but the report stops being current and reproducible. If a file could not be removed at once (503 `MATERIAL_DELETE_PENDING`) the session is already deleted and cleanup is retried.
- **Expiry** runs every few seconds while the app runs (also with AI off): 7 days unlabeled/skipped, 30 days labeled, by default. Only samples have an expiry.
- **Quota and reserve.** Material (face, vector, overhead, temporary files) is capped by `FACE_COLLECTION_MAX_BYTES` and a write must leave `FACE_COLLECTION_MIN_FREE_BYTES` free on disk. The database, backups, accepted references and video are not part of the quota and are never evicted. When a new sample does not fit, running sessions pause («Не хватает места для образцов») and resume by themselves once space is freed.

**What survives** stop, expiry and deletion: accepted references (vector and thumbnail on the employee card) with their provenance record; the identity of the track a reference came from and the hashes of its faces (so those frames can never enter evaluation); `REFERENCE_LINEAGE_INCOMPLETE` marks, an opaque «track history is incomplete» bit left when a not-yet-referenced track's material is removed (expiry, deletion, replacement by a better sample, lost file) — later faces of that track are refused in `REFERENCE` sessions because the deleted frames can no longer be checked against evaluation; the aggregates of saved reports (counts, periods, composition, revisions, input hash; no images or vectors), the pilot's G0 snapshot and request receipts. **Only samples carry an expiry:** reports, pilots with their G0 snapshot, request receipts, `REFERENCE_LINEAGE_INCOMPLETE` marks and reference-crop hashes are kept indefinitely and the application never deletes them, so «the retention period removes everything» is wrong. Ordinary photos, the journal, hours and video are untouched. **Backups keep their own copies** of faces made before deletion.

### Threshold report

**Отчёты по порогам** → choose a pilot → **Рассчитать отчёт** (an explicit command, never on page load; replaying the same UUID is safe). Preconditions: all pilot sessions finished, windows of both roles without overlap, baseline photos and active employees unchanged (`BASELINE_CHANGED`), the pilot's accepted references intact. The report reads stored vectors and **never changes the threshold, the gallery or any setting**; choosing a threshold stays an operator decision.

- **Unit = one aligned face attempt that an operator labeled**, not a visit, a person or a confirmed track. Distinct tracks and distinct employees are shown too; unique employees are not added across cameras as different people.
- **G0 vs G1.** G0 is the gallery frozen at the pilot's first start; G1 is G0 plus only this pilot's accepted references. Both are scored on the **same** faces and stored vectors: a new reference can change the leader and the runner-up.
- **Four thresholds:** 0.50 / 0.55 / 0.60 / 0.65. A name is given when the employee's best score (maximum over that employee's photos) reaches the threshold and the gap to the second employee is at least the pilot's `LIVE_FACE_MARGIN`. Multi-frame confirmation is not reproduced.
- **Employees and outsiders are separate, with numerators and denominators.** Employee faces: correct name / wrong name / no decision (they sum to all employee faces). «Не сотрудник» faces: false name / rejected (they sum to all outsiders). Plus how many distinct employees got at least one correct name. A wrong employee name is not mixed with a false acceptance of an outsider. A zero denominator is shown as «нет данных», not 0 %.
- **Exclusions** (before scoring, per camera and in total): unlabeled or skipped; reference track or reference copy; duplicate in the evaluation set; conflicting labels on identical crops; damaged or incompatible; employee outside the comparable roster. Only labeled faces of `EVALUATION` sessions count.
- **No outsiders in the set means false acceptance of outsiders was not measured** (outsider columns read «нет данных»), not «no errors».
- **Selection bias:** only weak and unknown faces are saved, not the whole stream; detector misses and multi-frame voting are not measured. A change of 0 → 1 on a small set is an observation, not proof for the whole site.
- A label correction, a deleted session or an expired sample marks the report not current/not reproducible; the stored numbers are never rewritten.

### Return to the original gallery

1. Stop the pilot's sessions.
2. Before the pilot, note each affected employee's camera-reference count. At promotion time **record the `face_id` (and `owner_token`) returned by the promote response**: the employee card and `GET /api/employees/{id}` show only «Эталон №id», creation time, thumbnail and `owner_token` per reference, not which pilot it belongs to. Revoke exactly the recorded ids: employee card → **Эталоны с камер** → **Удалить эталон**, or `DELETE /api/employees/{id}/camera-faces/{face_id}` with `request_id`, `expected_employee_revision` and the `owner_token` from `GET /api/employees/{id}`. Only these references are removed; ordinary photos are untouched and existing journal and hours are not rewritten. It works with collection disabled. The gallery revision advances; it does not go back to its old number.
3. Verify: the recorded ids are gone from `camera_faces`, the employee's reference count equals the count before the pilot (**not necessarily zero**: references from other pilots or imported ones stay; the card says «Эталонов с камер пока нет. Лимит: N.» only when none remain) and the ordinary photo count (`faces_count`) is the original. A new report for the pilot shows identical G0 and G1 rows; if the original photos changed it refuses to build (`BASELINE_CHANGED`).
4. Delete the pilot's sessions (or wait for sample expiry) to erase material and labels; reports, the pilot snapshot and the other records listed above stay. If you changed the threshold by hand, restore it in `/settings`: the report did not.
5. Earlier backups still hold pilot data until they are deleted.

### API summary

Mutations need `X-Operator-Request: 1`; label/report responses are `no-store`; errors are `{"detail":{"code","message"}}`. Full parameters: [REFERENCE](docs/REFERENCE.md#api-этапа-2).

- `POST /api/face-collection/sessions` — `request_id`, optional `pilot_id`, `role` (`REFERENCE`/`EVALUATION`), `duration_minutes` 1–480, `cameras` 1–200 × `{camera_id, incarnation, source_revision}` (from `GET /api/cameras?include_hidden=true`: `incarnation`, `attendance.source_revision`) → 201 `{session_id, pilot_id}`.
- `GET /api/face-collection/sessions`; `POST …/sessions/{id}/stop`; `DELETE …/sessions/{id}?acknowledge_report_loss=true|false` → 204.
- `GET …/groups` — `camera_id`, `session_id`, `group_id`, `status`, `candidate_id`, `cursor`, `limit` 1–100; `GET …/candidates`; `GET …/employees`; `GET …/groups/{id}/samples`; `GET …/samples/{id}/image` (`image/jpeg`).
- `POST …/labels` — `request_id`, `group_id`, `samples` 1–100 × `{id, label_revision}`, `decision`, and for `EMPLOYEE` `employee_id` + `employee_created_at` → `{changed}`.
- `POST …/samples/{id}/promote` — `request_id`, `expected_label_revision`, `expected_employee_revision`; `DELETE /api/employees/{employee_id}/camera-faces/{face_id}` — `request_id`, `expected_employee_revision`, `owner_token`.
- `POST …/reports` — `request_id`, `pilot_id` → 201; `GET …/reports?pilot_id=`; `GET …/reports/{id}`.
- `GET /api/debug/status` → `cameras[].face_statistics`.
