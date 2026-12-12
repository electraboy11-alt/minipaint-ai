// How a request on this computer ended when it did not give a picture: stopped by the user
// (İptal) is not a model error and is not shown as one. The backend answers 409 with this
// text (app.py CANCELLED).

export const CANCELLED = 'işlem iptal edildi';

/** True when the backend's answer says the user stopped the request. */
export function endedByUser(status, detail) {
	return status === 409 && detail === CANCELLED;
}

// The cage stops a Python tool itself (cage/cage.js: 90 s to start Python, 20 s to run). The
// page waits a little longer than both and then gives up on its own, so a cage that never
// answers (the frame gone, a lost message) does not leave the chat waiting for ever.
export const CAGE_WAIT_MS = 90000 + 20000 + 15000;

/** Whether a request may start now: while a plan runs its steps one after another, only its
 * own steps (fromPlan); a message or button in between would run on a half-made picture. */
export function mayStart(planRunning, fromPlan) {
	return !planRunning || fromPlan;
}
