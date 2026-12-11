// How a request on this computer ended when it did not give a picture: stopped by the user
// (İptal) is not a model error and is not shown as one. The backend answers 409 with this
// text (app.py CANCELLED).

export const CANCELLED = 'işlem iptal edildi';

/** True when the backend's answer says the user stopped the request. */
export function endedByUser(status, detail) {
	return status === 409 && detail === CANCELLED;
}
