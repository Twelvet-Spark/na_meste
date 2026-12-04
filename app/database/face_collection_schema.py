"""Frozen SQLite DDL for operator-v12 face collection, in creation order."""

# Internal bootstrap receipts are not operator requests or transferable material.
ROOT_BINDING_ID = "material-root-v1"
ROOT_BOUND_ID = "material-root-bound-v1"

TABLES = {
    "face_collection_pilots": """CREATE TABLE face_collection_pilots (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        created_at DATETIME NOT NULL,
        g0_revision INTEGER NOT NULL CHECK (g0_revision >= 0),
        g0_faces JSON NOT NULL CHECK (json_valid(g0_faces)),
        active_owners JSON NOT NULL CHECK (json_valid(active_owners)),
        model_id VARCHAR(64) NOT NULL CHECK (length(model_id) = 64),
        alignment_id VARCHAR(40) NOT NULL CHECK (length(alignment_id) BETWEEN 1 AND 40),
        min_margin FLOAT NOT NULL CHECK (min_margin BETWEEN 0 AND 2),
        capture_policy JSON NOT NULL CHECK (json_valid(capture_policy))
    )""",
    "face_collection_sessions": """CREATE TABLE face_collection_sessions (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        pilot_id VARCHAR(36) NOT NULL REFERENCES face_collection_pilots (id) ON DELETE RESTRICT,
        role VARCHAR(10) NOT NULL CHECK (role IN ('REFERENCE','EVALUATION')),
        start_utc DATETIME NOT NULL,
        end_utc DATETIME NOT NULL CHECK (start_utc < end_utc),
        state VARCHAR(16) NOT NULL DEFAULT 'ACTIVE' CHECK (state IN ('ACTIVE','STOPPED','EXPIRED','INTERRUPTED')),
        stopped_at DATETIME,
        stop_reason VARCHAR(64),
        CHECK ((state = 'ACTIVE' AND stopped_at IS NULL AND stop_reason IS NULL)
               OR (state != 'ACTIVE' AND stopped_at IS NOT NULL AND stopped_at >= start_utc))
    )""",
    # A historical source is not a child of the live camera catalog.
    "face_collection_session_cameras": """CREATE TABLE face_collection_session_cameras (
        session_id VARCHAR(36) NOT NULL REFERENCES face_collection_sessions (id) ON DELETE CASCADE,
        camera_id INTEGER NOT NULL,
        incarnation VARCHAR(32) NOT NULL,
        source_revision INTEGER NOT NULL CHECK (source_revision >= 1),
        camera_name VARCHAR(100) NOT NULL,
        released_at DATETIME,
        release_reason VARCHAR(64),
        PRIMARY KEY (session_id, camera_id),
        CHECK (released_at IS NOT NULL OR release_reason IS NULL)
    )""",
    # A track key omits the session, so continuing tracks cannot cross the holdout boundary.
    "face_collection_tracks": """CREATE TABLE face_collection_tracks (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        pilot_id VARCHAR(36) NOT NULL REFERENCES face_collection_pilots (id) ON DELETE CASCADE,
        camera_incarnation VARCHAR(32) NOT NULL,
        source_revision INTEGER NOT NULL CHECK (source_revision >= 1),
        stream_id VARCHAR(36) NOT NULL,
        tracking_generation VARCHAR(36) NOT NULL,
        track_id INTEGER NOT NULL CHECK (track_id >= 0),
        reference_seen BOOLEAN NOT NULL DEFAULT 0 CHECK (reference_seen IN (0,1)),
        UNIQUE (pilot_id, camera_incarnation, source_revision, stream_id, tracking_generation, track_id)
    )""",
    "face_collection_groups": """CREATE TABLE face_collection_groups (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        session_id VARCHAR(36) NOT NULL,
        camera_id INTEGER NOT NULL,
        track_key_id VARCHAR(36) NOT NULL REFERENCES face_collection_tracks (id) ON DELETE RESTRICT,
        created_at DATETIME NOT NULL,
        closed_at DATETIME CHECK (closed_at IS NULL OR closed_at >= created_at),
        UNIQUE (session_id, camera_id, track_key_id),
        FOREIGN KEY (session_id, camera_id) REFERENCES face_collection_session_cameras (session_id, camera_id)
            ON DELETE CASCADE
    )""",
    # Candidate snapshots remain historical; only *_employee_id is a live reference.
    "face_collection_samples": """CREATE TABLE face_collection_samples (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        group_id VARCHAR(36) NOT NULL REFERENCES face_collection_groups (id) ON DELETE CASCADE,
        seq INTEGER NOT NULL CHECK (seq >= 0),
        captured_at DATETIME NOT NULL,
        camera_name VARCHAR(100) NOT NULL,
        native_width INTEGER NOT NULL CHECK (native_width >= 48),
        native_height INTEGER NOT NULL CHECK (native_height >= 48),
        sharpness FLOAT NOT NULL CHECK (sharpness >= 0),
        det_score FLOAT NOT NULL CHECK (det_score BETWEEN 0 AND 1),
        selection_reason VARCHAR(64) NOT NULL,
        model_id VARCHAR(64) NOT NULL CHECK (length(model_id) = 64),
        alignment_id VARCHAR(40) NOT NULL CHECK (length(alignment_id) BETWEEN 1 AND 40),
        gallery_revision INTEGER NOT NULL CHECK (gallery_revision >= 0),
        best_candidate_id INTEGER,
        best_candidate_name VARCHAR(150),
        best_employee_id INTEGER REFERENCES employees (id) ON DELETE SET NULL,
        best_score FLOAT CHECK (best_score BETWEEN -1.002 AND 1.002),
        second_candidate_id INTEGER,
        second_candidate_name VARCHAR(150),
        second_employee_id INTEGER REFERENCES employees (id) ON DELETE SET NULL,
        second_score FLOAT CHECK (second_score BETWEEN -1.002 AND 1.002),
        margin FLOAT CHECK (margin BETWEEN 0 AND 2.004),
        crop_sha256 VARCHAR(64) NOT NULL CHECK (length(crop_sha256) = 64),
        material_key VARCHAR(64) NOT NULL UNIQUE,
        material_bytes INTEGER NOT NULL CHECK (material_bytes > 0),
        expires_at DATETIME NOT NULL CHECK (expires_at > captured_at),
        decision VARCHAR(12) NOT NULL DEFAULT 'UNLABELED'
            CHECK (decision IN ('UNLABELED','EMPLOYEE','NON_EMPLOYEE','SKIPPED')),
        labeled_employee_id INTEGER REFERENCES employees (id) ON DELETE RESTRICT,
        label_revision INTEGER NOT NULL DEFAULT 0 CHECK (label_revision >= 0),
        labeled_at DATETIME CHECK (labeled_at IS NULL OR labeled_at >= captured_at),
        promoted BOOLEAN NOT NULL DEFAULT 0 CHECK (promoted IN (0,1)),
        UNIQUE (group_id, seq),
        UNIQUE (group_id, crop_sha256),
        CHECK ((best_candidate_id IS NULL) = (best_candidate_name IS NULL)
               AND (best_candidate_id IS NULL) = (best_score IS NULL)
               AND (best_employee_id IS NULL OR best_employee_id IS best_candidate_id)),
        CHECK ((second_candidate_id IS NULL) = (second_candidate_name IS NULL)
               AND (second_candidate_id IS NULL) = (second_score IS NULL)
               AND (second_candidate_id IS NULL) = (margin IS NULL)
               AND (second_employee_id IS NULL OR second_employee_id IS second_candidate_id)
               AND (second_candidate_id IS NULL OR (best_candidate_id IS NOT NULL
                    AND second_candidate_id != best_candidate_id AND second_score <= best_score))),
        CHECK ((decision = 'EMPLOYEE') = (labeled_employee_id IS NOT NULL)),
        CHECK ((label_revision = 0) = (labeled_at IS NULL) AND (label_revision > 0 OR decision = 'UNLABELED')),
        CHECK (promoted = 0 OR decision = 'EMPLOYEE')
    )""",
    # Retained hashes protect the evaluation after the temporary reference crop is purged.
    "face_collection_reference_crops": """CREATE TABLE face_collection_reference_crops (
        pilot_id VARCHAR(36) NOT NULL REFERENCES face_collection_pilots (id) ON DELETE CASCADE,
        crop_sha256 VARCHAR(64) NOT NULL CHECK (length(crop_sha256) = 64),
        PRIMARY KEY (pilot_id, crop_sha256)
    )""",
    # Local origin IDs outlive the queue. Imported origins have no local pilot or source.
    "face_collection_origins": """CREATE TABLE face_collection_origins (
        face_id INTEGER NOT NULL PRIMARY KEY REFERENCES employee_faces (id) ON DELETE RESTRICT,
        employee_id INTEGER NOT NULL REFERENCES employees (id) ON DELETE RESTRICT,
        origin_key VARCHAR(36) NOT NULL UNIQUE,
        pilot_id VARCHAR(36) REFERENCES face_collection_pilots (id) ON DELETE RESTRICT,
        source_sample_id VARCHAR(36) UNIQUE,
        source_track_id VARCHAR(36) REFERENCES face_collection_tracks (id) ON DELETE RESTRICT,
        crop_sha256 VARCHAR(64) CHECK (length(crop_sha256) = 64),
        camera_name VARCHAR(100),
        created_at DATETIME NOT NULL,
        CHECK ((pilot_id IS NULL) = (source_sample_id IS NULL)
               AND (pilot_id IS NULL) = (source_track_id IS NULL)
               AND (pilot_id IS NULL) = (crop_sha256 IS NULL)
               AND (pilot_id IS NULL OR camera_name IS NOT NULL))
    )""",
    # Request receipts deliberately do not cascade with the resource in the response.
    "face_collection_requests": """CREATE TABLE face_collection_requests (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        operation VARCHAR(64) NOT NULL,
        payload_sha256 VARCHAR(64) NOT NULL CHECK (length(payload_sha256) = 64),
        result JSON NOT NULL CHECK (json_valid(result)),
        created_at DATETIME NOT NULL
    )""",
    "face_collection_reports": """CREATE TABLE face_collection_reports (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        pilot_id VARCHAR(36) NOT NULL REFERENCES face_collection_pilots (id) ON DELETE RESTRICT,
        created_at DATETIME NOT NULL,
        input_sha256 VARCHAR(64) NOT NULL CHECK (length(input_sha256) = 64),
        input_manifest JSON NOT NULL CHECK (json_valid(input_manifest)),
        aggregates JSON NOT NULL CHECK (json_valid(aggregates)),
        is_current BOOLEAN NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
        reproducible BOOLEAN NOT NULL DEFAULT 1 CHECK (reproducible IN (0,1))
    )""",
    # Versioned input IDs are audit evidence, not foreign keys to temporary material.
    "face_collection_report_inputs": """CREATE TABLE face_collection_report_inputs (
        report_id VARCHAR(36) NOT NULL REFERENCES face_collection_reports (id) ON DELETE CASCADE,
        sample_id VARCHAR(36) NOT NULL,
        label_revision INTEGER NOT NULL CHECK (label_revision >= 0),
        PRIMARY KEY (report_id, sample_id)
    )""",
    # Hashes are calculated in the same read snapshot as the comparison.
    "face_collection_report_faces": """CREATE TABLE face_collection_report_faces (
        report_id VARCHAR(36) NOT NULL REFERENCES face_collection_reports (id) ON DELETE CASCADE,
        gallery VARCHAR(2) NOT NULL CHECK (gallery IN ('G0','G1')),
        face_id INTEGER NOT NULL,
        embedding_sha256 VARCHAR(64) NOT NULL CHECK (
            length(embedding_sha256) = 64 AND embedding_sha256 NOT GLOB '*[^0-9a-f]*'),
        PRIMARY KEY (report_id, gallery, face_id)
    )""",
}

INDEXES = {
    "ix_face_collection_sessions_pilot": """CREATE INDEX ix_face_collection_sessions_pilot
        ON face_collection_sessions (pilot_id, start_utc, id)""",
    "uq_face_collection_active_camera": """CREATE UNIQUE INDEX uq_face_collection_active_camera
        ON face_collection_session_cameras (camera_id) WHERE released_at IS NULL""",
    "ix_face_collection_groups_queue": """CREATE INDEX ix_face_collection_groups_queue
        ON face_collection_groups (session_id, camera_id, created_at, id)""",
    "ix_face_collection_groups_track": """CREATE INDEX ix_face_collection_groups_track
        ON face_collection_groups (track_key_id)""",
    "ix_face_collection_samples_expiry": """CREATE INDEX ix_face_collection_samples_expiry
        ON face_collection_samples (expires_at, id)""",
    "ix_face_collection_samples_candidate": """CREATE INDEX ix_face_collection_samples_candidate
        ON face_collection_samples (best_candidate_name, id)""",
    "ix_face_collection_samples_best_employee": """CREATE INDEX ix_face_collection_samples_best_employee
        ON face_collection_samples (best_employee_id) WHERE best_employee_id IS NOT NULL""",
    "ix_face_collection_samples_second_employee": """CREATE INDEX ix_face_collection_samples_second_employee
        ON face_collection_samples (second_employee_id) WHERE second_employee_id IS NOT NULL""",
    "ix_face_collection_samples_labeled_employee": """CREATE INDEX ix_face_collection_samples_labeled_employee
        ON face_collection_samples (labeled_employee_id) WHERE labeled_employee_id IS NOT NULL""",
    "ix_face_collection_origins_pilot": """CREATE INDEX ix_face_collection_origins_pilot
        ON face_collection_origins (pilot_id) WHERE pilot_id IS NOT NULL""",
    "ix_face_collection_origins_employee": """CREATE INDEX ix_face_collection_origins_employee
        ON face_collection_origins (employee_id)""",
    "ix_face_collection_origins_track": """CREATE INDEX ix_face_collection_origins_track
        ON face_collection_origins (source_track_id) WHERE source_track_id IS NOT NULL""",
    "ix_face_collection_reports_pilot": """CREATE INDEX ix_face_collection_reports_pilot
        ON face_collection_reports (pilot_id, created_at, id)""",
    "ix_face_collection_report_inputs_sample": """CREATE INDEX ix_face_collection_report_inputs_sample
        ON face_collection_report_inputs (sample_id, report_id)""",
    "ix_face_collection_report_faces_face": """CREATE INDEX ix_face_collection_report_faces_face
        ON face_collection_report_faces (face_id, report_id)""",
}

TRIGGERS = {
    "face_collection_pilots_no_replace": """CREATE TRIGGER face_collection_pilots_no_replace
        BEFORE INSERT ON face_collection_pilots
        WHEN EXISTS (SELECT 1 FROM face_collection_pilots WHERE id = NEW.id)
        BEGIN
            SELECT RAISE(ABORT, 'Pilot already exists');
        END""",
    "face_collection_pilots_immutable": """CREATE TRIGGER face_collection_pilots_immutable
        BEFORE UPDATE ON face_collection_pilots
        BEGIN
            SELECT RAISE(ABORT, 'Pilot baseline is immutable');
        END""",
    "face_collection_sessions_no_replace": """CREATE TRIGGER face_collection_sessions_no_replace
        BEFORE INSERT ON face_collection_sessions
        WHEN EXISTS (SELECT 1 FROM face_collection_sessions WHERE id = NEW.id)
        BEGIN
            SELECT RAISE(ABORT, 'Collection session already exists');
        END""",
    "face_collection_sessions_immutable": """CREATE TRIGGER face_collection_sessions_immutable
        BEFORE UPDATE ON face_collection_sessions
        WHEN NEW.id IS NOT OLD.id OR NEW.pilot_id IS NOT OLD.pilot_id OR NEW.role IS NOT OLD.role
            OR NEW.start_utc IS NOT OLD.start_utc OR NEW.end_utc IS NOT OLD.end_utc
            OR (OLD.state != 'ACTIVE' AND (NEW.state IS NOT OLD.state OR NEW.stopped_at IS NOT OLD.stopped_at
                OR NEW.stop_reason IS NOT OLD.stop_reason))
        BEGIN
            SELECT RAISE(ABORT, 'Collection session identity or terminal state cannot change');
        END""",
    "face_collection_sessions_release_cameras": """CREATE TRIGGER face_collection_sessions_release_cameras
        AFTER UPDATE OF state ON face_collection_sessions
        WHEN OLD.state = 'ACTIVE' AND NEW.state != 'ACTIVE'
        BEGIN
            UPDATE face_collection_session_cameras
            SET released_at = NEW.stopped_at, release_reason = NEW.stop_reason
            WHERE session_id = NEW.id AND released_at IS NULL;
        END""",
    "face_collection_camera_revision_changed": """CREATE TRIGGER face_collection_camera_revision_changed
        AFTER UPDATE OF source_revision ON camera_profiles
        WHEN OLD.source_revision != NEW.source_revision
        BEGIN
            UPDATE face_collection_session_cameras SET released_at = strftime('%Y-%m-%d %H:%M:%f','now'),
                release_reason = 'SOURCE_CHANGED' WHERE camera_id = NEW.camera_id AND released_at IS NULL;
        END""",
    "face_collection_camera_deleted": """CREATE TRIGGER face_collection_camera_deleted
        BEFORE DELETE ON cameras
        BEGIN
            UPDATE face_collection_session_cameras SET released_at = strftime('%Y-%m-%d %H:%M:%f','now'),
                release_reason = 'CAMERA_DELETED' WHERE camera_id = OLD.id AND released_at IS NULL;
        END""",
    "face_collection_session_cameras_admit": """CREATE TRIGGER face_collection_session_cameras_admit
        BEFORE INSERT ON face_collection_session_cameras
        BEGIN
            SELECT RAISE(ABORT, 'Collection camera does not match an active source')
            WHERE NEW.released_at IS NOT NULL OR NOT EXISTS (
                SELECT 1 FROM face_collection_sessions s
                JOIN operator_camera_incarnations i ON i.camera_id = NEW.camera_id
                JOIN camera_profiles p ON p.camera_id = i.camera_id
                JOIN cameras c ON c.id = i.camera_id
                WHERE s.id = NEW.session_id AND s.state = 'ACTIVE' AND c.name = NEW.camera_name
                    AND i.incarnation = NEW.incarnation AND p.source_revision = NEW.source_revision
            );
            SELECT RAISE(ABORT, 'Collection camera is already selected')
            WHERE EXISTS (SELECT 1 FROM face_collection_session_cameras
                WHERE camera_id = NEW.camera_id AND released_at IS NULL)
                OR EXISTS (SELECT 1 FROM face_collection_session_cameras
                    WHERE session_id = NEW.session_id AND camera_id = NEW.camera_id);
        END""",
    "face_collection_session_cameras_immutable": """CREATE TRIGGER face_collection_session_cameras_immutable
        BEFORE UPDATE ON face_collection_session_cameras
        WHEN NEW.session_id IS NOT OLD.session_id OR NEW.camera_id IS NOT OLD.camera_id
            OR NEW.incarnation IS NOT OLD.incarnation OR NEW.source_revision IS NOT OLD.source_revision
            OR NEW.camera_name IS NOT OLD.camera_name
            OR (OLD.released_at IS NOT NULL AND (NEW.released_at IS NOT OLD.released_at
                OR NEW.release_reason IS NOT OLD.release_reason))
        BEGIN
            SELECT RAISE(ABORT, 'Collection camera source or release cannot change');
        END""",
    "face_collection_tracks_keep_identity": """CREATE TRIGGER face_collection_tracks_keep_identity
        BEFORE INSERT ON face_collection_tracks
        WHEN EXISTS (
            SELECT 1 FROM face_collection_tracks t WHERE t.reference_seen = 1
            AND (t.id = NEW.id OR (t.pilot_id, t.camera_incarnation, t.source_revision, t.stream_id,
                 t.tracking_generation, t.track_id) = (NEW.pilot_id, NEW.camera_incarnation, NEW.source_revision,
                 NEW.stream_id, NEW.tracking_generation, NEW.track_id))
        )
        BEGIN
            SELECT RAISE(ABORT, 'Reference track history already exists');
        END""",
    "face_collection_tracks_immutable": """CREATE TRIGGER face_collection_tracks_immutable
        BEFORE UPDATE ON face_collection_tracks
        WHEN NEW.id IS NOT OLD.id OR NEW.pilot_id IS NOT OLD.pilot_id
            OR NEW.camera_incarnation IS NOT OLD.camera_incarnation OR NEW.source_revision IS NOT OLD.source_revision
            OR NEW.stream_id IS NOT OLD.stream_id OR NEW.tracking_generation IS NOT OLD.tracking_generation
            OR NEW.track_id IS NOT OLD.track_id OR NEW.reference_seen < OLD.reference_seen
        BEGIN
            SELECT RAISE(ABORT, 'Origin track identity or reference history cannot change');
        END""",
    "face_collection_tracks_keep_reference": """CREATE TRIGGER face_collection_tracks_keep_reference
        BEFORE DELETE ON face_collection_tracks
        WHEN OLD.reference_seen = 1 AND EXISTS (SELECT 1 FROM face_collection_pilots WHERE id = OLD.pilot_id)
        BEGIN
            SELECT RAISE(ABORT, 'Reference track history belongs to its pilot');
        END""",
    "face_collection_groups_admit": """CREATE TRIGGER face_collection_groups_admit
        BEFORE INSERT ON face_collection_groups
        WHEN NEW.closed_at IS NOT NULL
            OR EXISTS (SELECT 1 FROM face_collection_groups WHERE id = NEW.id)
            OR EXISTS (SELECT 1 FROM face_collection_groups WHERE session_id = NEW.session_id
                AND camera_id = NEW.camera_id AND track_key_id = NEW.track_key_id)
            OR NOT EXISTS (
                SELECT 1 FROM face_collection_session_cameras c
                JOIN face_collection_sessions s ON s.id = c.session_id
                JOIN face_collection_tracks t ON t.id = NEW.track_key_id
                JOIN operator_camera_incarnations i ON i.camera_id = c.camera_id AND i.incarnation = c.incarnation
                JOIN camera_profiles p ON p.camera_id = c.camera_id AND p.source_revision = c.source_revision
                WHERE c.session_id = NEW.session_id AND c.camera_id = NEW.camera_id AND c.released_at IS NULL
                    AND s.state = 'ACTIVE' AND s.pilot_id = t.pilot_id
                    AND c.incarnation = t.camera_incarnation AND c.source_revision = t.source_revision
            )
        BEGIN
            SELECT RAISE(ABORT, 'Collection group does not match an active source track');
        END""",
    "face_collection_groups_immutable": """CREATE TRIGGER face_collection_groups_immutable
        BEFORE UPDATE ON face_collection_groups
        WHEN NEW.id IS NOT OLD.id OR NEW.session_id IS NOT OLD.session_id OR NEW.camera_id IS NOT OLD.camera_id
            OR NEW.track_key_id IS NOT OLD.track_key_id OR NEW.created_at IS NOT OLD.created_at
            OR (OLD.closed_at IS NOT NULL AND NEW.closed_at IS NOT OLD.closed_at)
        BEGIN
            SELECT RAISE(ABORT, 'Collection group identity or closure cannot change');
        END""",
    "face_collection_groups_mark_reference": """CREATE TRIGGER face_collection_groups_mark_reference
        AFTER INSERT ON face_collection_groups
        WHEN EXISTS (SELECT 1 FROM face_collection_sessions WHERE id = NEW.session_id AND role = 'REFERENCE')
        BEGIN
            UPDATE face_collection_tracks SET reference_seen = 1 WHERE id = NEW.track_key_id AND reference_seen = 0;
        END""",
    "face_collection_samples_admit": """CREATE TRIGGER face_collection_samples_admit
        BEFORE INSERT ON face_collection_samples
        WHEN NEW.label_revision != 0 OR NEW.promoted != 0
            OR EXISTS (SELECT 1 FROM face_collection_samples WHERE id = NEW.id)
            OR EXISTS (SELECT 1 FROM face_collection_samples WHERE material_key = NEW.material_key)
            OR EXISTS (SELECT 1 FROM face_collection_samples WHERE group_id = NEW.group_id AND seq = NEW.seq)
            OR EXISTS (SELECT 1 FROM face_collection_samples
                WHERE group_id = NEW.group_id AND crop_sha256 = NEW.crop_sha256)
            OR EXISTS (SELECT 1 FROM face_collection_origins WHERE source_sample_id = NEW.id)
            OR EXISTS (SELECT 1 FROM face_collection_report_inputs WHERE sample_id = NEW.id)
            OR NOT EXISTS (
                SELECT 1 FROM face_collection_groups g
                JOIN face_collection_session_cameras c ON c.session_id = g.session_id AND c.camera_id = g.camera_id
                JOIN face_collection_sessions s ON s.id = c.session_id
                JOIN face_collection_pilots b ON b.id = s.pilot_id
                JOIN operator_camera_incarnations i ON i.camera_id = c.camera_id AND i.incarnation = c.incarnation
                JOIN camera_profiles p ON p.camera_id = c.camera_id AND p.source_revision = c.source_revision
                WHERE g.id = NEW.group_id AND g.closed_at IS NULL AND c.released_at IS NULL AND s.state = 'ACTIVE'
                    AND NEW.captured_at >= s.start_utc AND NEW.captured_at < s.end_utc
                    AND NEW.model_id = b.model_id AND NEW.alignment_id = b.alignment_id
                    AND NEW.gallery_revision = b.g0_revision
            )
        BEGIN
            SELECT RAISE(ABORT, 'Sample requires an open group, fresh source and capture window');
        END""",
    "face_collection_samples_immutable_capture": """CREATE TRIGGER face_collection_samples_immutable_capture
        BEFORE UPDATE OF id, group_id, seq, captured_at, camera_name, native_width, native_height, sharpness, det_score,
            selection_reason, model_id, alignment_id, gallery_revision, best_candidate_id, best_candidate_name,
            best_score, second_candidate_id, second_candidate_name, second_score, margin, crop_sha256,
            material_key, material_bytes ON face_collection_samples
        BEGIN
            SELECT RAISE(ABORT, 'Sample capture data is immutable');
        END""",
    "face_collection_samples_detach_candidate": """CREATE TRIGGER face_collection_samples_detach_candidate
        BEFORE UPDATE OF best_employee_id, second_employee_id ON face_collection_samples
        WHEN (NEW.best_employee_id IS NOT NULL AND NEW.best_employee_id IS NOT OLD.best_employee_id)
            OR (NEW.second_employee_id IS NOT NULL AND NEW.second_employee_id IS NOT OLD.second_employee_id)
        BEGIN
            SELECT RAISE(ABORT, 'Historical candidate cannot be rebound');
        END""",
    "face_collection_samples_revision": """CREATE TRIGGER face_collection_samples_revision
        BEFORE UPDATE OF decision, labeled_employee_id, label_revision, labeled_at ON face_collection_samples
        WHEN OLD.promoted = 1 OR NEW.label_revision != OLD.label_revision + 1
        BEGIN
            SELECT RAISE(ABORT, 'Revoke promoted face before advancing label revision');
        END""",
    "face_collection_samples_close_group": """CREATE TRIGGER face_collection_samples_close_group
        AFTER UPDATE OF label_revision ON face_collection_samples
        BEGIN
            UPDATE face_collection_groups SET closed_at = NEW.labeled_at WHERE id = NEW.group_id AND closed_at IS NULL;
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_inputs WHERE sample_id = NEW.id);
        END""",
    "face_collection_samples_invalidate_reports": """CREATE TRIGGER face_collection_samples_invalidate_reports
        AFTER DELETE ON face_collection_samples
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_inputs WHERE sample_id = OLD.id);
        END""",
    "face_collection_samples_keep_reference_crop": """CREATE TRIGGER face_collection_samples_keep_reference_crop
        AFTER INSERT ON face_collection_samples
        BEGIN
            INSERT INTO face_collection_reference_crops (pilot_id, crop_sha256)
            SELECT s.pilot_id, NEW.crop_sha256 FROM face_collection_groups g
            JOIN face_collection_sessions s ON s.id = g.session_id
            WHERE g.id = NEW.group_id AND s.role = 'REFERENCE'
            ON CONFLICT (pilot_id, crop_sha256) DO NOTHING;
        END""",
    "face_collection_reference_crops_keep_history": """CREATE TRIGGER face_collection_reference_crops_keep_history
        BEFORE DELETE ON face_collection_reference_crops
        WHEN EXISTS (SELECT 1 FROM face_collection_pilots WHERE id = OLD.pilot_id)
        BEGIN
            SELECT RAISE(ABORT, 'Reference crop history belongs to its pilot');
        END""",
    "face_collection_reference_crops_immutable": """CREATE TRIGGER face_collection_reference_crops_immutable
        BEFORE UPDATE ON face_collection_reference_crops
        BEGIN
            SELECT RAISE(ABORT, 'Reference crop history is immutable');
        END""",
    "face_collection_samples_check_promotion": """CREATE TRIGGER face_collection_samples_check_promotion
        BEFORE UPDATE OF promoted ON face_collection_samples
        WHEN NEW.promoted != EXISTS (SELECT 1 FROM face_collection_origins WHERE source_sample_id = NEW.id)
        BEGIN
            SELECT RAISE(ABORT, 'Sample promotion requires a camera face origin');
        END""",
    "face_collection_origins_admit": """CREATE TRIGGER face_collection_origins_admit
        BEFORE INSERT ON face_collection_origins
        WHEN NOT EXISTS (SELECT 1 FROM employee_faces WHERE id = NEW.face_id AND employee_id = NEW.employee_id)
            OR EXISTS (SELECT 1 FROM face_collection_origins
                WHERE face_id = NEW.face_id OR origin_key = NEW.origin_key OR source_sample_id = NEW.source_sample_id)
            OR (NEW.source_sample_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM face_collection_samples sample
                JOIN face_collection_groups g ON g.id = sample.group_id
                JOIN face_collection_sessions s ON s.id = g.session_id
                WHERE sample.id = NEW.source_sample_id AND sample.decision = 'EMPLOYEE'
                    AND sample.labeled_employee_id = NEW.employee_id AND sample.crop_sha256 = NEW.crop_sha256
                    AND sample.camera_name = NEW.camera_name
                    AND s.role = 'REFERENCE' AND s.pilot_id = NEW.pilot_id AND g.track_key_id = NEW.source_track_id
            ))
        BEGIN
            SELECT RAISE(ABORT, 'Camera origin requires the face owner and its confirmed reference source');
        END""",
    "face_collection_origins_immutable": """CREATE TRIGGER face_collection_origins_immutable
        BEFORE UPDATE ON face_collection_origins
        BEGIN
            SELECT RAISE(ABORT, 'Camera origin is immutable');
        END""",
    "face_collection_origins_mark_sample": """CREATE TRIGGER face_collection_origins_mark_sample
        AFTER INSERT ON face_collection_origins WHEN NEW.source_sample_id IS NOT NULL
        BEGIN
            UPDATE face_collection_samples SET promoted = 1 WHERE id = NEW.source_sample_id;
        END""",
    "face_collection_origins_release_sample": """CREATE TRIGGER face_collection_origins_release_sample
        AFTER DELETE ON face_collection_origins WHEN OLD.source_sample_id IS NOT NULL
        BEGIN
            UPDATE face_collection_samples SET promoted = 0 WHERE id = OLD.source_sample_id;
        END""",
    "face_collection_requests_no_replace": """CREATE TRIGGER face_collection_requests_no_replace
        BEFORE INSERT ON face_collection_requests
        WHEN EXISTS (SELECT 1 FROM face_collection_requests WHERE id = NEW.id)
        BEGIN
            SELECT RAISE(ABORT, 'Collection request has already been recorded');
        END""",
    "face_collection_requests_immutable": """CREATE TRIGGER face_collection_requests_immutable
        BEFORE UPDATE ON face_collection_requests
        BEGIN
            SELECT RAISE(ABORT, 'Collection request receipt is immutable');
        END""",
    "face_collection_reports_no_replace": """CREATE TRIGGER face_collection_reports_no_replace
        BEFORE INSERT ON face_collection_reports
        WHEN EXISTS (SELECT 1 FROM face_collection_reports WHERE id = NEW.id)
        BEGIN
            SELECT RAISE(ABORT, 'Report already exists');
        END""",
    "face_collection_reports_immutable": """CREATE TRIGGER face_collection_reports_immutable
        BEFORE UPDATE ON face_collection_reports
        WHEN NEW.id IS NOT OLD.id OR NEW.pilot_id IS NOT OLD.pilot_id OR NEW.created_at IS NOT OLD.created_at
            OR NEW.input_sha256 IS NOT OLD.input_sha256 OR NEW.input_manifest IS NOT OLD.input_manifest
            OR NEW.aggregates IS NOT OLD.aggregates OR NEW.is_current > OLD.is_current
            OR NEW.reproducible > OLD.reproducible
        BEGIN
            SELECT RAISE(ABORT, 'Report inputs, aggregates and invalidation are immutable');
        END""",
    "face_collection_report_inputs_admit": """CREATE TRIGGER face_collection_report_inputs_admit
        BEFORE INSERT ON face_collection_report_inputs
        WHEN NOT EXISTS (
            SELECT 1 FROM face_collection_reports r
            JOIN face_collection_samples sample ON sample.id = NEW.sample_id
            JOIN face_collection_groups g ON g.id = sample.group_id
            JOIN face_collection_sessions s ON s.id = g.session_id
            WHERE r.id = NEW.report_id AND r.pilot_id = s.pilot_id AND s.role = 'EVALUATION'
                AND sample.label_revision = NEW.label_revision
        )
        OR EXISTS (SELECT 1 FROM face_collection_report_inputs
            WHERE report_id = NEW.report_id AND sample_id = NEW.sample_id)
        BEGIN
            SELECT RAISE(ABORT, 'Report input must be a versioned evaluation sample of its pilot');
        END""",
    "face_collection_report_inputs_immutable": """CREATE TRIGGER face_collection_report_inputs_immutable
        BEFORE UPDATE ON face_collection_report_inputs
        BEGIN
            SELECT RAISE(ABORT, 'Report input is immutable');
        END""",
    "face_collection_report_inputs_keep_history": """CREATE TRIGGER face_collection_report_inputs_keep_history
        BEFORE DELETE ON face_collection_report_inputs
        WHEN EXISTS (SELECT 1 FROM face_collection_reports WHERE id = OLD.report_id)
        BEGIN
            SELECT RAISE(ABORT, 'Report input history belongs to its report');
        END""",
    "face_collection_report_faces_admit": """CREATE TRIGGER face_collection_report_faces_admit
        BEFORE INSERT ON face_collection_report_faces
        WHEN NOT EXISTS (
            SELECT 1 FROM face_collection_reports r
            JOIN face_collection_pilots p ON p.id = r.pilot_id
            JOIN employee_faces f ON f.id = NEW.face_id
            JOIN face_model_metadata m ON m.face_id = f.id
            WHERE r.id = NEW.report_id AND p.model_id = m.model_id AND p.alignment_id = m.alignment_id
        ) OR EXISTS (SELECT 1 FROM face_collection_report_faces WHERE report_id = NEW.report_id
            AND gallery = NEW.gallery AND face_id = NEW.face_id)
        BEGIN
            SELECT RAISE(ABORT, 'Report face must identify a compatible gallery input');
        END""",
    "face_collection_report_faces_immutable": """CREATE TRIGGER face_collection_report_faces_immutable
        BEFORE UPDATE ON face_collection_report_faces
        BEGIN
            SELECT RAISE(ABORT, 'Report face history is immutable');
        END""",
    "face_collection_report_faces_keep_history": """CREATE TRIGGER face_collection_report_faces_keep_history
        BEFORE DELETE ON face_collection_report_faces
        WHEN EXISTS (SELECT 1 FROM face_collection_reports WHERE id = OLD.report_id)
        BEGIN
            SELECT RAISE(ABORT, 'Report face history belongs to its report');
        END""",
    "face_collection_gallery_face_added": """CREATE TRIGGER face_collection_gallery_face_added
        AFTER INSERT ON employee_faces
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_faces WHERE face_id = NEW.id)
                AND (is_current = 1 OR reproducible = 1);
        END""",
    "face_collection_gallery_face_removed": """CREATE TRIGGER face_collection_gallery_face_removed
        AFTER DELETE ON employee_faces
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_faces WHERE face_id = OLD.id)
                AND (is_current = 1 OR reproducible = 1);
        END""",
    "face_collection_gallery_face_changed": """CREATE TRIGGER face_collection_gallery_face_changed
        AFTER UPDATE OF id, employee_id, embedding ON employee_faces
        WHEN NEW.id IS NOT OLD.id OR NEW.employee_id IS NOT OLD.employee_id OR NEW.embedding IS NOT OLD.embedding
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_faces WHERE face_id IN (OLD.id, NEW.id))
                AND (is_current = 1 OR reproducible = 1);
        END""",
    "face_collection_gallery_metadata_replaced": """CREATE TRIGGER face_collection_gallery_metadata_replaced
        AFTER INSERT ON face_model_metadata
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_faces WHERE face_id = NEW.face_id)
                AND EXISTS (SELECT 1 FROM face_collection_pilots WHERE id = face_collection_reports.pilot_id
                    AND (model_id IS NOT NEW.model_id OR alignment_id IS NOT NEW.alignment_id))
                AND (is_current = 1 OR reproducible = 1);
        END""",
    "face_collection_gallery_metadata_removed": """CREATE TRIGGER face_collection_gallery_metadata_removed
        AFTER DELETE ON face_model_metadata
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_faces WHERE face_id = OLD.face_id)
                AND (is_current = 1 OR reproducible = 1);
        END""",
    "face_collection_gallery_metadata_changed": """CREATE TRIGGER face_collection_gallery_metadata_changed
        AFTER UPDATE OF face_id, model_id, alignment_id ON face_model_metadata
        WHEN NEW.face_id IS NOT OLD.face_id OR NEW.model_id IS NOT OLD.model_id OR NEW.alignment_id IS NOT OLD.alignment_id
        BEGIN
            UPDATE face_collection_reports SET is_current = 0, reproducible = 0
            WHERE id IN (SELECT report_id FROM face_collection_report_faces WHERE face_id IN (OLD.face_id, NEW.face_id))
                AND (is_current = 1 OR reproducible = 1);
        END""",
}
