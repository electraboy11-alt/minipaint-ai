// How a request on this computer ended when it did not give a picture: stopped by the user
// (İptal) is not a model error and is not shown as one. The backend answers 409 with this
// text (app.py CANCELLED).

export const CANCELLED = 'işlem iptal edildi';

/**
 * True when the backend's answer says the user stopped the request.
 * @param {number} status
 * @param {string} detail
 * @returns {boolean}
 */
export function endedByUser(status, detail) {
	return status === 409 && detail === CANCELLED;
}

// The cage stops a Python tool itself (cage/cage.js: 90 s to start Python, 20 s to run). The
// page waits a little longer than both and then gives up on its own, so a cage that never
// answers (the frame gone, a lost message) does not leave the chat waiting for ever.
export const CAGE_WAIT_MS = 90000 + 20000 + 15000;

/** Whether a request may start now: while a plan runs its steps one after another, only its
 * own steps (fromPlan); a message or button in between would run on a half-made picture.
 * @param {boolean} planRunning
 * @param {boolean} fromPlan
 * @returns {boolean}
 */
export function mayStart(planRunning, fromPlan) {
	return !planRunning || fromPlan;
}

/** The one step offered under a failed request, from the backend's `action` (app.py
 * error_code), or null: "speed_fast" offers the next lighter speed (none when already the
 * lightest, or the speed is not known: the AI not on this computer); "retry" the same request
 * again. { label, speed } or { label, retry: true }.
 * @param {string | null | undefined} action
 * @param {string} speed
 * @returns {{ label: string, speed?: string, retry?: boolean } | null}
 */
export function fixFor(action, speed) {
	if (action === 'speed_fast') {
		if (speed === 'balanced' || speed === 'quality' || speed === 'draft') return { label: 'Hızı “Hızlı” yap', speed: 'fast' };
		if (speed === 'fast') return { label: 'Hızı “Süper hızlı” yap', speed: 'superfast' };
		return null;
	}
	if (action === 'retry') return { label: 'Bir daha dene', retry: true };
	return null;
}
