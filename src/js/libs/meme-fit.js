/*
 * Meme caption sizing, shared by the editor's AI > Meme Caption... and the chat page (meme.html).
 * No imports, so the chat page can load it as a plain ES module.
 */
export const LINE_HEIGHT = 1.2;
export const MAX_BOX_SHARE = 0.3;
export const MAX_SIZE_SHARE = 0.13;
export const MIN_SIZE = 8;

/**
 * Wraps `text` into lines no wider than `max_width` with `measure(str)` giving a width.
 * Returns null when a single word is wider than the line, since it would have to be broken.
 */
export function wrap_words(text, max_width, measure) {
	var lines = [];
	var paragraphs = String(text).split('\n');
	for (var p = 0; p < paragraphs.length; p++) {
		var words = paragraphs[p].split(/\s+/).filter(function (w) { return w !== ''; });
		var line = '';
		for (var i = 0; i < words.length; i++) {
			if (measure(words[i]) > max_width) return null;
			var next = line === '' ? words[i] : line + ' ' + words[i];
			if (measure(next) <= max_width || line === '') {
				line = next;
			} else {
				lines.push(line);
				line = words[i];
			}
		}
		lines.push(line);
	}
	return lines;
}

/**
 * The largest font size (px) at which `text` fits a box `max_width` x `max_height`, stepping
 * down from `start`, and its wrapped lines. `measure_at(size)` returns a measure function.
 */
export function fit_caption(text, max_width, max_height, start, measure_at) {
	var size = Math.max(MIN_SIZE, start);
	for (;;) {
		var lines = wrap_words(text, max_width, measure_at(size));
		if (lines !== null && lines.length * size * LINE_HEIGHT <= max_height) {
			return {size: size, lines: lines};
		}
		if (size <= MIN_SIZE) {
			return {size: MIN_SIZE, lines: lines || [text]};
		}
		size = Math.max(MIN_SIZE, Math.floor(size * 0.92));
	}
}
