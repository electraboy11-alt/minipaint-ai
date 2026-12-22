/* The inside of the Python cage (backend/cage.py says what the walls are). This page has no
 * origin of its own (sandboxed iframe) and may fetch only the Pyodide files. It starts a
 * worker that runs Pyodide and the brain's code, gives it one picture at a time, and stops
 * it when it takes longer than the time limit. The app's page talks to it by postMessage:
 *   app -> cage  { type: 'run', id, code, args, face, width, height, pixels, fonts }
 *   cage -> app  { type: 'loaded' } once, then { type: 'result', id, width, height, pixels }
 *                or { type: 'error', id, error } for each run. */
'use strict';

const BASE = new URL('pyodide/', location.href).href;
const TIME_LIMIT = 20000;
const BOOT_LIMIT = 90000;

/* The worker's own script (a blob: a page with no origin cannot start a worker from a URL). */
const WORKER = `'use strict';
const BASE = __BASE__;
importScripts(BASE + 'pyodide.js');
let py = null;
const PRELUDE = [
	'import json, math, random, traceback',
	'import numpy as np',
	'from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps',
	'def _cage_run(code, buf, w, h, args_json, face_json):',
	'    try:',
	'        img = np.frombuffer(bytes(buf.to_py()), dtype=np.uint8).reshape(h, w, 4)[..., :3].copy()',
	'        ns = {"np": np, "numpy": np, "math": math, "random": random, "Image": Image, "ImageDraw": ImageDraw,',
	'              "ImageEnhance": ImageEnhance, "ImageFilter": ImageFilter, "ImageFont": ImageFont, "ImageOps": ImageOps,',
	'              "FONTS": {"anton": "/fonts/anton.ttf", "bangers": "/fonts/bangers.ttf", "bebas": "/fonts/bebas.ttf"}}',
	'        random.seed(w * 7919 + h)',
	'        exec(compile(code, "<tool>", "exec"), ns)',
	'        out = ns["run"](img, json.loads(args_json), json.loads(face_json))',
	'        if isinstance(out, Image.Image):',
	'            out = np.asarray(out.convert("RGBA"))',
	'        out = np.asarray(out)',
	'        if out.ndim == 2:',
	'            out = np.stack([out] * 3, axis=-1)',
	'        if out.ndim != 3 or out.shape[2] not in (3, 4):',
	'            return None, "run must return a picture: an array (height, width, 3 or 4) or a PIL Image, not shape " + str(out.shape)',
	'        if out.dtype != np.uint8:',
	'            out = np.clip(np.nan_to_num(out), 0, 255).astype(np.uint8)',
	'        if out.shape[2] == 3:',
	'            out = np.concatenate([out, np.full(out.shape[:2] + (1,), 255, np.uint8)], axis=2)',
	'        if max(out.shape[:2]) > 4096 or min(out.shape[:2]) < 1:',
	'            return None, "the picture run returned is too big or empty: " + str(out.shape)',
	'        return (np.ascontiguousarray(out).tobytes(), out.shape[1], out.shape[0]), ""',
	'    except BaseException:',
	'        return None, "".join(traceback.format_exc().splitlines(True)[-12:])[-1500:]',
].join('\\n');

async function boot(fonts) {
	py = await loadPyodide({ indexURL: BASE, packages: ['numpy', 'pillow'] });
	py.FS.mkdir('/fonts');
	for (const [name, data] of Object.entries(fonts || {})) py.FS.writeFile('/fonts/' + name + '.ttf', new Uint8Array(data));
	py.runPython(PRELUDE);
}

onmessage = async (e) => {
	const m = e.data;
	if (m.type === 'boot') {
		try { await boot(m.fonts); postMessage({ type: 'booted' }); } catch (err) { postMessage({ type: 'failed', error: String(err && err.message || err) }); }
		return;
	}
	if (m.type !== 'run') return;
	const answer = py.globals.get('_cage_run')(m.code, m.pixels, m.width, m.height, JSON.stringify(m.args || {}), JSON.stringify(m.face || null));
	const [made, error] = answer.toJs();
	answer.destroy();
	if (!made) { postMessage({ type: 'error', id: m.id, error }); return; }
	const pixels = made[0];
	postMessage({ type: 'result', id: m.id, width: made[1], height: made[2], pixels: pixels.buffer }, [pixels.buffer]);
};
`;

let worker = null;
let booted = null;
let fonts = null;

function stop() {
	if (worker) worker.terminate();
	worker = null;
	booted = null;
}

/* A worker with Pyodide loaded; a new one after a stop. */
function started() {
	if (booted) return booted;
	const url = URL.createObjectURL(new Blob([WORKER.replace('__BASE__', JSON.stringify(BASE))], { type: 'text/javascript' }));
	worker = new Worker(url);
	const w = worker;
	booted = new Promise((resolve, reject) => {
		const timer = setTimeout(() => { stop(); reject(new Error('Python kafesi açılamadı (süre doldu)')); }, BOOT_LIMIT);
		w.onmessage = (e) => {
			clearTimeout(timer);
			if (e.data.type === 'booted') resolve(w);
			else { stop(); reject(new Error('Python kafesi açılamadı: ' + e.data.error)); }
		};
		w.onerror = (e) => { clearTimeout(timer); stop(); reject(new Error('Python kafesi açılamadı: ' + (e.message || 'hata'))); };
	});
	w.postMessage({ type: 'boot', fonts });
	return booted;
}

/* One run at a time: the worker answers or is stopped at the time limit. */
let queue = Promise.resolve();
function run(m) {
	const job = queue.then(async () => {
		const w = await started();
		return new Promise((resolve) => {
			const timer = setTimeout(() => { stop(); resolve({ type: 'error', error: 'TimeoutError: the tool ran longer than ' + TIME_LIMIT / 1000 + ' seconds and was stopped; make it faster (use numpy on whole arrays, no Python loops over pixels)' }); }, TIME_LIMIT);
			w.onmessage = (e) => { clearTimeout(timer); resolve(e.data); };
			w.onerror = (e) => { clearTimeout(timer); stop(); resolve({ type: 'error', error: String(e.message || 'the worker failed') }); };
			w.postMessage({ type: 'run', id: m.id, code: String(m.code), args: m.args, face: m.face, width: m.width, height: m.height, pixels: m.pixels }, [m.pixels]);
		});
	});
	queue = job.catch(() => null);
	return job;
}

addEventListener('message', async (e) => {
	if (e.source !== parent) return;
	const m = e.data;
	if (!m || m.type !== 'run') return;
	if (m.fonts && !fonts) fonts = m.fonts;
	let answer;
	try {
		answer = await run(m);
	} catch (err) {
		answer = { type: 'error', error: String(err && err.message || err) };
	}
	answer.id = m.id;
	parent.postMessage(answer, '*', answer.pixels ? [answer.pixels] : []);
});

parent.postMessage({ type: 'loaded' }, '*');
