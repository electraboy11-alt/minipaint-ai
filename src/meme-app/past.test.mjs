import test from 'node:test';
import assert from 'node:assert/strict';
import { PAST_MAX, readPast, withPast, stepPast } from './past.js';

test('arrows walk through what was typed, and back to an empty box', () => {
	const list = ['a', 'b'];
	const one = stepPast(list, 2, '', true);
	assert.deepEqual(one, { at: 1, text: 'b' });
	assert.deepEqual(stepPast(list, 1, 'b', true), { at: 0, text: 'a' });
	assert.equal(stepPast(list, 0, 'a', true), null);
	assert.deepEqual(stepPast(list, 0, 'a', false), { at: 1, text: 'b' });
	assert.deepEqual(stepPast(list, 1, 'b', false), { at: 2, text: '' });
	assert.equal(stepPast(list, 2, '', false), null);
	// Emptied after one was recalled: from the newest again.
	assert.deepEqual(stepPast(list, 0, '', true), { at: 1, text: 'b' });
});

test('words typed or changed in the box are never replaced', () => {
	assert.equal(stepPast(['a', 'b'], 2, 'yeni', true), null);
	assert.equal(stepPast(['a', 'b'], 1, 'b biraz', true), null);
});

test('a repeated request stands once, as the newest; the oldest drop out', () => {
	assert.deepEqual(withPast(['a', 'b'], ' a '), ['b', 'a']);
	let list = [];
	for (let i = 0; i < PAST_MAX + 5; i++) list = withPast(list, 'istek ' + i);
	assert.equal(list.length, PAST_MAX);
	assert.equal(list[list.length - 1], 'istek ' + (PAST_MAX + 4));
});

test('a broken saved list is an empty one', () => {
	for (const bad of [null, '', '{', '5', '{"a":1}']) assert.deepEqual(readPast(bad), []);
	assert.deepEqual(readPast('["a",5,"","b"]'), ['a', 'b']);
});
