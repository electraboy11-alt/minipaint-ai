import test from 'node:test';
import assert from 'node:assert/strict';
import { MAX_REFERENCE_BYTES, colourName, layoutOf, layoutWords, recipeLines, referenceFileProblem, referenceForBrain, referenceLink, referenceRecipe } from './reference.js';
import { heard } from './router.js';

test('only a PNG, JPEG or WebP of at most 10 MB can be a reference picture', () => {
	assert.equal(referenceFileProblem({ type: 'image/png', size: 2000 }), null);
	assert.equal(referenceFileProblem({ type: 'image/webp', size: MAX_REFERENCE_BYTES }), null);
	for (const file of [{ type: 'image/svg+xml', size: 10 }, { type: 'text/html', size: 10 }, { type: 'image/gif', size: 10 },
		{ type: 'image/png', size: 0 }, { type: 'image/jpeg', size: MAX_REFERENCE_BYTES + 1 }, null]) {
		assert.notEqual(referenceFileProblem(file), null, JSON.stringify(file));
	}
});

test('the brain gets the reference\'s words only, never its picture', () => {
	const canvas = { toDataURL: () => 'data:image/png;base64,AAAA' };
	const sent = referenceForBrain({ title: 'Drake', uri: 'https://example.com/d', query: 'drake', summary: 'iki panel', image: canvas });
	assert.deepEqual(sent, { title: 'Drake', uri: 'https://example.com/d', query: 'drake', summary: 'iki panel' });
	assert.equal(referenceForBrain({ title: 'x', uri: 'javascript:alert(1)' }), null);
	assert.equal(referenceForBrain(null), null);
	assert.equal(referenceForBrain({ title: 'x'.repeat(500), uri: 'https://a.example/' }).title.length, 100);
});

test('a link the user gives as a reference is found; without "referans" or https, none', () => {
	const at = (text) => referenceLink(text, heard(text));
	assert.equal(at('bu bağlantıdaki görseli referans al https://i.example.com/m.png.'), 'https://i.example.com/m.png');
	assert.equal(at('Referans: https://www.youtube.com/watch?v=abc123'), 'https://www.youtube.com/watch?v=abc123');
	assert.equal(at('https://i.example.com/m.png bunu kullan'), null);
	assert.equal(at('bu görseli referans al http://i.example.com/m.png'), null);
});

/** A picture of width × height filled by paint(x, y) → [r, g, b]. */
function picture(width, height, paint) {
	const data = new Uint8ClampedArray(width * height * 4);
	for (let y = 0; y < height; y++) {
		for (let x = 0; x < width; x++) {
			const i = 4 * (y * width + x);
			[data[i], data[i + 1], data[i + 2]] = paint(x, y);
			data[i + 3] = 255;
		}
	}
	return { data, width, height };
}

const grey = () => [128, 128, 128];

test('a reference\'s shape is told as the nearest usual ratio, or as unusual', () => {
	assert.equal(layoutOf(picture(160, 160, grey)).aspect, '1:1');
	assert.equal(layoutOf(picture(160, 90, grey)).aspect, '16:9');
	assert.equal(layoutOf(picture(90, 160, grey)).aspect, '9:16');
	assert.equal(layoutOf(picture(160, 40, grey)).aspect, 'other');
});

test('a white band above the picture is seen, and the picture under it is what is described', () => {
	const banded = layoutOf(picture(120, 120, (x, y) => (y < 24 ? [255, 255, 255] : [200, 30, 30])));
	assert.equal(banded.bar_top, 'white');
	assert.equal(banded.bar_bottom, 'none');
	assert.deepEqual(banded.colours, ['kırmızı']); // the band's white is not the picture's colour
	assert.equal(layoutOf(picture(120, 120, grey)).bar_top, 'none');
});

test('outlined letters in the top and bottom fifths read as a classic caption, a smooth picture as none', () => {
	// White strokes with black edges across a band: what impact-style letters look like small.
	const letters = (x) => (x % 6 < 3 ? [255, 255, 255] : x % 6 === 3 ? [0, 0, 0] : [110, 120, 130]);
	const both = (x, y) => ((y >= 4 && y < 12) || (y >= 108 && y < 116) ? letters(x) : [110, 120, 130]);
	assert.equal(layoutOf(picture(120, 120, both)).caption, 'top_bottom');
	assert.equal(layoutOf(picture(120, 120, (x, y) => (y >= 4 && y < 12 ? letters(x) : [110, 120, 130]))).caption, 'top');
	assert.equal(layoutOf(picture(120, 120, (x, y) => [x, y, 128])).caption, 'none');
	// Letters only at one edge of the band are not a caption across it.
	assert.equal(layoutOf(picture(120, 120, (x, y) => (y >= 4 && y < 12 && x < 20 ? letters(x) : [110, 120, 130]))).caption, 'none');
});

test('two halves split by a straight edge are two panels, side by side or one over the other', () => {
	assert.equal(layoutOf(picture(160, 120, (x) => (x < 80 ? [200, 30, 30] : [30, 30, 200]))).panels, 'side_by_side');
	assert.equal(layoutOf(picture(120, 160, (x, y) => (y < 80 ? [200, 30, 30] : [30, 30, 200]))).panels, 'stacked');
	assert.equal(layoutOf(picture(160, 120, (x, y) => [x, y, 128])).panels, 'single'); // a gradient has no edge
	assert.equal(layoutOf(picture(160, 120, (x) => (x < 10 ? [200, 30, 30] : [30, 30, 200]))).panels, 'single'); // not near the middle
});

test('colours and mood are named from the picture', () => {
	assert.equal(colourName(250, 250, 250), 'beyaz');
	assert.equal(colourName(10, 10, 10), 'siyah');
	assert.equal(colourName(220, 40, 40), 'kırmızı');
	assert.equal(colourName(40, 60, 220), 'mavi');
	assert.equal(colourName(40, 200, 60), 'yeşil');
	const warm = layoutOf(picture(100, 100, () => [240, 150, 40]));
	assert.equal(warm.warmth, 'warm');
	assert.equal(warm.saturation, 'vivid');
	const night = layoutOf(picture(100, 100, () => [20, 25, 60]));
	assert.equal(night.light, 'dark');
	assert.equal(night.warmth, 'cold');
});

test('the user is shown the measured layout in words, marked as a guess', () => {
	const words = layoutWords(layoutOf(picture(160, 120, (x) => (x < 80 ? [200, 30, 30] : [30, 30, 200]))));
	assert.match(words, /iki panel yan yana/);
	assert.match(words, /tahmin/);
	assert.match(words, /renkler: .*kırmızı/);
	assert.equal(layoutWords(null), '');
});

test('the brain gets the reference\'s measured labels, still never its picture', () => {
	const layout = layoutOf(picture(160, 160, grey));
	const look = { width: 160, height: 160, faces: [] };
	const sent = referenceForBrain({ title: 'Drake', uri: 'https://example.com/d', layout, look, image: { toDataURL: () => 'data:' } });
	assert.deepEqual(sent.layout, layout);
	assert.deepEqual(sent.look, look);
	assert.equal('image' in sent, false);
	assert.doesNotMatch(JSON.stringify(sent), /data:/);
});

test('a plan after a reference is shown as a recipe: what it takes from it, and the user\'s face and hair kept', () => {
	const reference = { title: 'Drake', uri: 'https://example.com/d', layout: { aspect: '1:1', panels: 'side_by_side', caption: 'top', colours: ['kırmızı'] } };
	const recipe = referenceRecipe(reference, [{ tool: 'ratio', ratio: '1:1' }, { tool: 'caption', top: 'A' }, { tool: 'effect', look: 'vhs' }]);
	assert.deepEqual(recipe.adapt_from_reference, ['crop', 'caption_layout', 'color_mood']);
	assert.deepEqual(recipe.preserve, ['face_identity', 'hair_identity', 'hair_color', 'hair_curl_pattern']);
	assert.deepEqual(recipe.changes, []);
	assert.equal(recipe.source_url, 'https://example.com/d');
	const lines = recipeLines(recipe).join('\n');
	assert.match(lines, /Kaynak: Drake/);
	assert.match(lines, /Korunan: yüzün .*saç rengin/);
	assert.match(lines, /yüzü ve saçı sana konmaz/);
});

test('a hair step in a reference plan is told as the user\'s own change, not kept as if untouched', () => {
	const recipe = referenceRecipe({ title: 'x', uri: 'https://example.com/x', layout: {} }, [{ tool: 'hair', description: 'short' }]);
	assert.equal(recipe.preserve.includes('hair_color'), false);
	assert.deepEqual(recipe.changes, ['hair_identity', 'hair_color', 'hair_curl_pattern']);
	assert.match(recipeLines(recipe).join('\n'), /Değişen \(senin isteğinle, referanstan değil\): saç modelin/);
	// Nothing in the plan uses the reference's layout: said so, not claimed.
	assert.match(recipeLines(recipe).join('\n'), /Referanstan alınan: hiçbir şey/);
	assert.equal(referenceRecipe({ title: 'x', uri: 'javascript:alert(1)' }, []).source_url, '');
});
