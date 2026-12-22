/**
 * Short notices in a corner of the editor ("Saved", "Size is too big"): our own, in place of
 * alertifyjs (GPL-3.0). error, success, warning and message show a line of plain text (never
 * HTML) for `wait` seconds (5 unless given; 0: until dismissed or clicked), and return
 * { element, dismiss }. Errors are announced at once (role alert), the rest politely (status).
 */

export const WAIT = 5;

export function createNotifier(doc, timers = globalThis) {
	let box = null;
	const holder = () => {
		if (!box || !box.isConnected) {
			box = doc.createElement('div');
			box.className = 'notify';
			doc.body.appendChild(box);
		}
		return box;
	};
	const show = (kind) => (text, wait = WAIT) => {
		const element = doc.createElement('div');
		element.className = 'notify-item notify-' + kind;
		element.setAttribute('role', kind === 'error' ? 'alert' : 'status');
		element.textContent = String(text);
		let timer = null;
		const dismiss = () => {
			if (timer !== null) timers.clearTimeout(timer);
			timer = null;
			element.remove();
		};
		element.addEventListener('click', dismiss);
		holder().appendChild(element);
		const seconds = Number(wait);
		if (seconds > 0) timer = timers.setTimeout(dismiss, seconds * 1000);
		return { element, dismiss };
	};
	return { error: show('error'), success: show('success'), warning: show('warning'), message: show('message') };
}

let shared = null;
const lazy = (kind) => (text, wait) => {
	shared = shared || createNotifier(document);
	return shared[kind](text, wait);
};

/** The editor's notices, on its page. */
export default { error: lazy('error'), success: lazy('success'), warning: lazy('warning'), message: lazy('message') };
