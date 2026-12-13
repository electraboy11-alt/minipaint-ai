import test from 'node:test';
import assert from 'node:assert/strict';
import { WAIT, createNotifier } from './notify.js';

/** A few DOM pieces, enough for the notices. */
function page() {
	const node = (tag) => ({
		tag, children: [], parent: null, attrs: {}, listeners: {}, className: '', textContent: '',
		get isConnected() { let n = this; while (n.parent) n = n.parent; return n.tag === 'body'; },
		appendChild(c) { c.parent = this; this.children.push(c); return c; },
		remove() { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); this.parent = null; },
		setAttribute(k, v) { this.attrs[k] = v; },
		addEventListener(k, f) { this.listeners[k] = f; },
	});
	const body = node('body');
	return { body, createElement: node };
}

function clock() {
	let now = 0;
	let next = 1;
	const due = new Map();
	return {
		setTimeout(f, ms) { due.set(next, [now + ms, f]); return next++; },
		clearTimeout(id) { due.delete(id); },
		pass(ms) {
			now += ms;
			for (const [id, [at, f]] of [...due]) if (at <= now) { due.delete(id); f(); }
		},
	};
}

test('a notice shows its words as plain text and goes after its time', () => {
	const doc = page();
	const time = clock();
	const notify = createNotifier(doc, time);
	const { element } = notify.success('<b>Saved</b>');
	assert.equal(element.textContent, '<b>Saved</b>'); // text, never HTML
	assert.equal(element.attrs.role, 'status');
	assert.equal(element.isConnected, true);
	time.pass(WAIT * 1000 - 1);
	assert.equal(element.isConnected, true);
	time.pass(1);
	assert.equal(element.isConnected, false);
});

test('an error is announced at once, and a notice with no time stays until dismissed or clicked', () => {
	const doc = page();
	const time = clock();
	const notify = createNotifier(doc, time);
	assert.equal(notify.error('Size is too big').element.attrs.role, 'alert');
	const working = notify.message('Working with AI…', 0);
	time.pass(60 * 60 * 1000);
	assert.equal(working.element.isConnected, true);
	working.dismiss();
	assert.equal(working.element.isConnected, false);
	const clicked = notify.warning('Careful', 0);
	clicked.element.listeners.click();
	assert.equal(clicked.element.isConnected, false);
	// Several at once share one corner.
	notify.error('a');
	notify.error('b');
	assert.equal(doc.body.children.length, 1);
});
