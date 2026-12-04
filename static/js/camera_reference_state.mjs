export function canPromoteSample(role, sample) {
  return role === 'REFERENCE' && sample.decision === 'EMPLOYEE' && Boolean(sample.labeled_employee_id) && !sample.promoted;
}

function attempt(url, method, payload) {
  return { url, method, body: JSON.stringify(payload) };
}

export function createPromotionAttempt(sample, employee, requestId) {
  return attempt(`/api/face-collection/samples/${encodeURIComponent(sample.id)}/promote`, 'POST', {
    request_id: requestId, expected_label_revision: sample.label_revision, expected_employee_revision: employee.revision,
  });
}

export function createCameraRemovalAttempt(employee, face, requestId) {
  return attempt(`/api/employees/${encodeURIComponent(employee.id)}/camera-faces/${encodeURIComponent(face.id)}`, 'DELETE', {
    request_id: requestId, expected_employee_revision: employee.revision, owner_token: face.owner_token,
  });
}

export async function submitCameraMutation(api, { url, method, body }) {
  try {
    const result = await api(url, { method, body, headers: { 'Content-Type': 'application/json' } });
    return { result, retry: !result.published };
  } catch (error) {
    // No readable reply, a truncated 2xx, or an upstream error can hide a commit.
    return { error, retry: !error.status || error.status < 300 || error.status >= 500 };
  }
}

export function applyCameraRemovalReceipt(employee, result) {
  // A revocation changes only this reference and the revisions. Do not adopt a
  // receipt from a replay if the current view already belongs to a later version.
  if (result.employee_id !== employee.id || result.employee_revision !== employee.revision + 1) return employee;
  const removed = employee.camera_faces.find((face) => face.id === result.face_id);
  if (!removed || removed.owner_token !== result.owner_token) return employee;
  const cameraFaces = employee.camera_faces.filter((face) => face !== removed);
  return { ...employee, revision: result.employee_revision, gallery_revision: result.gallery_revision,
    camera_faces: cameraFaces, camera_faces_count: cameraFaces.length };
}

export function updateCameraPublication(pending, attempt, result) {
  if (pending && pending.revision > result.gallery_revision) return pending;
  // Publishing a later revision refreshes the entire gallery, including earlier changes.
  return result.published ? null : { attempt, revision: result.gallery_revision };
}
