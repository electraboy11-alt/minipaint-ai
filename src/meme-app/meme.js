/*
 * Hombi Şop (once Meme Atölyesi): a one-box chat page. Type what you want; with a photo attached the AI edits
 * it, without one it creates an image. Each result becomes the photo for the next message, so
 * you can keep refining. "Meme yazısı" mode draws top | bottom captions in the browser (no AI,
 * no cost). Talks to the same Python backend as the editor (backend/), which holds the key.
 */
import { LINE_HEIGHT, MAX_BOX_SHARE, MAX_SIZE_SHARE, fit_caption } from '../js/libs/meme-fit.js';
import { route, heard, faceFrom, people, swapSays, wantsBrain, wantsErase, fromBrain, mergeCaption, recipeIn, capitals, EFFECTS, EXPRESSIONS, localPlan, adjusted, keepsIn } from './router.js';
import { readZip, sortPack } from './pack.js';
import { CAGE_WAIT_MS, endedByUser, fixFor, mayStart } from './ended.js';
import { faceTips, poseTips } from './facetips.js';
import { shownWhenFolded, foldLabel } from './more.js';
import { GUIDE_KEY, STEPS, stepAfter } from './guide.js';
import { aboutWords, keep } from './kept.js';
import { batchSummary, batchTargets, repeatable } from './batch.js';
import { LAYOUT_SIDE, REFERENCE_SIDE, layoutOf, layoutWords, recipeLines, referenceFileProblem, referenceForBrain, referenceLink, referenceRecipe } from './reference.js';

const BACKEND_KEY = 'ai_backend_url';
// Served by the backend itself (the desktop launcher): talk to the same address. Served by
// the editor's dev server (npm run server, port 8080): the backend's default port.
const DEFAULT_BACKEND = location.protocol.startsWith('http') && location.port !== '8080' ? location.origin : 'http://localhost:8787';
const MAX_SIDE = 1536;
const FALLBACK_FONTS = '"Meme Anton", Impact, "Arial Black", "Helvetica Neue", sans-serif';
/** Caption fonts: Impact comes with Windows; the others are in src/meme-app/fonts (OFL). */
const CAPTION_FONTS = {
	impact: 'Impact, ' + FALLBACK_FONTS,
	anton: FALLBACK_FONTS,
	bebas: '"Meme Bebas Neue", ' + FALLBACK_FONTS,
	bangers: '"Meme Bangers", ' + FALLBACK_FONTS,
};
const FONT_KEY = 'caption_font';
function captionFont() {
	return CAPTION_FONTS[document.getElementById('caption-font').value] || CAPTION_FONTS.impact;
}

const $ = (id) => document.getElementById(id);
const chat = $('chat');
const empty = $('empty');
const form = $('composer');
const prompt = $('prompt');
const send = $('send');
const file = $('file');

/** The photo the next message works on (a canvas), or null. */
let current = null;
/** What the user painted on `current` (same size; painted pixels are opaque), or null. */
let paintMask = null;
let captionMode = false;
let busy = false;
// A plan (runPlan) running its steps; planStep: the next submit is one of them.
let planRunning = false;
let planStep = false;

function backendUrl() {
	let url = null;
	try { url = localStorage.getItem(BACKEND_KEY); } catch (e) { url = null; }
	return (url || DEFAULT_BACKEND).replace(/\/+$/, '');
}

function scrollDown() {
	chat.scrollTop = chat.scrollHeight;
}

function addMessage(kind, build) {
	empty.hidden = true;
	const el = document.createElement('div');
	el.className = 'msg ' + kind;
	build(el);
	chat.appendChild(el);
	scrollDown();
	return el;
}

/** face: a second photo shown beside it (the face a face swap puts on). */
function userMessage(text, canvas, face = null) {
	addMessage('user', (el) => {
		for (const [c, alt] of [[canvas, 'Gönderilen fotoğraf'], [face, 'Yüzü gelecek fotoğraf']]) {
			if (!c) continue;
			const img = document.createElement('img');
			img.src = c.toDataURL('image/png');
			img.alt = alt;
			if (face) img.className = 'pair';
			el.appendChild(img);
		}
		if (text) el.appendChild(document.createTextNode(text));
	});
}

/** Set from /api/health: the AI runs on this computer, so the first answer waits for the model to load. */
let localAI = false;
/** The prompt the local model was actually given (translated to English), from the last answer. */
let lastPromptUsed = null;
/** What would make the last face swap better (from the backend), said under its result. */
let lastAdvice = [];
let localAIUsed = false;

function workingMessage(note) {
	return addMessage('bot', (el) => {
		el.setAttribute('aria-label', 'Hazırlanıyor');
		el.innerHTML = '<span class="working" aria-hidden="true"><i></i><i></i><i></i></span><span class="sr-only">Hazırlanıyor…</span>';
		if (note) {
			const p = document.createElement('span');
			p.className = 'note';
			p.textContent = note;
			el.appendChild(p);
		}
	});
}

/** While the computer works: how far it is ("Adım 7/20 · ~12 sn kaldı"), from /api/progress. Returns a stop function. */
function watchProgress(el) {
	const bar = document.createElement('progress');
	bar.max = 1;
	bar.hidden = true;
	bar.setAttribute('aria-label', 'İlerleme');
	const text = document.createElement('span');
	text.className = 'note';
	// Stops the request on this computer (its worker is ended); the request then ends with "iptal edildi".
	const cancel = document.createElement('button');
	cancel.type = 'button';
	cancel.className = 'cancel-btn';
	cancel.textContent = 'İptal';
	cancel.hidden = true;
	cancel.addEventListener('click', () => {
		cancel.disabled = true;
		text.textContent = 'İptal ediliyor…';
		cancelLocal();
	});
	el.append(bar, text, cancel);
	let stopped = false;
	let firstStep = null;
	const tick = async () => {
		if (stopped) return;
		let s = null;
		try { s = await (await fetch(backendUrl() + '/api/progress')).json(); } catch (e) { s = null; }
		if (stopped) return;
		cancel.hidden = !(s && s.busy);
		if (s && s.busy && !cancel.disabled) {
			if (s.stage === 'load') {
				text.textContent = 'Model yükleniyor… (' + Math.round(s.seconds) + ' sn)';
				bar.hidden = true;
				firstStep = null;
			} else if (s.stage === 'steps' && s.steps > 0) {
				if (firstStep === null || s.step < firstStep.step) firstStep = { step: s.step, seconds: s.seconds };
				const done = s.step - firstStep.step;
				const per = done > 0 ? (s.seconds - firstStep.seconds) / done : 0;
				const left = per > 0 ? Math.max(1, Math.round(per * (s.steps - s.step))) : null;
				text.textContent = (s.phase === 'refine' ? 'Son rötuş · ' : '') + 'Adım ' + s.step + '/' + s.steps + (left ? ' · yaklaşık ' + left + ' sn kaldı' : '');
				bar.hidden = false;
				bar.value = s.step / s.steps;
			}
		}
		setTimeout(tick, 1000);
	};
	setTimeout(tick, 700);
	return () => { stopped = true; cancel.remove(); };
}

/** Asks the backend to stop what this computer is drawing or training. */
async function cancelLocal() {
	try {
		await fetch(backendUrl() + '/api/cancel', { method: 'POST' });
	} catch (e) {
		/* the request itself reports how it ended */
	}
}

/** A failure as a card (DESIGN.md): a mark beside the words, and "Olmadı:" for a screen
 * reader, so the red edge is never the only sign. */
function showError(el, text) {
	el.className = 'msg bot error';
	el.removeAttribute('aria-label');
	el.textContent = '';
	const mark = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
	mark.setAttribute('viewBox', '0 0 24 24');
	mark.setAttribute('aria-hidden', 'true');
	mark.innerHTML = '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.01"/>';
	const words = document.createElement('p');
	const said = document.createElement('span');
	said.className = 'sr-only';
	said.textContent = 'Olmadı: ';
	words.append(said, text);
	el.append(mark, words);
	scrollDown();
}

/** A request that gave no picture: an error, or a quiet note when the user stopped it. */
function showFailure(el, e) {
	if (e && e.cancelled) {
		el.className = 'msg bot';
		el.removeAttribute('aria-label');
		el.textContent = 'İptal ettin, bir şey değişmedi.';
		el.setAttribute('role', 'status');
		scrollDown();
		return;
	}
	showError(el, (e && e.message) || String(e));
	const fix = fixFor(e && e.action, $('speed-box').hidden ? '' : $('speed').value);
	if (!fix) return;
	// The one step the error suggests, as a button (a lighter speed, or the same request again).
	const actions = document.createElement('div');
	actions.className = 'actions';
	const button = document.createElement('button');
	button.type = 'button';
	button.textContent = fix.label;
	button.addEventListener('click', () => {
		if (busy) return;
		button.disabled = true;
		if (fix.speed) {
			$('speed').value = fix.speed;
			$('speed').dispatchEvent(new Event('change'));  // saved and told as when picked by hand
		} else {
			prompt.value = 'bir daha';
			submit();
		}
	});
	actions.append(button);
	el.appendChild(actions);
	scrollDown();
}

function showNote(el) {
	if (!resultNote) return;
	noteShown = resultNote;
	const p = document.createElement('p');
	p.className = 'note';
	p.setAttribute('role', 'status');
	p.textContent = resultNote;
	el.appendChild(p);
	resultNote = null;
	scrollDown();
}

/** adopt false: the photo edited was changed while this was made (another one picked): the
 * result is shown, not edited on (stale), unless the user takes it ("Bununla devam et"). */
function showResult(el, canvas, label, adopt = true) {
	el.className = 'msg bot';
	el.removeAttribute('aria-label');
	el.textContent = '';
	const img = document.createElement('img');
	img.src = canvas.toDataURL('image/png');
	img.alt = label;
	img.className = 'result';
	el.appendChild(img);
	const actions = document.createElement('div');
	actions.className = 'actions';
	const dl = document.createElement('a');
	dl.href = img.src;
	dl.download = 'meme.png';
	dl.textContent = 'İndir';
	const again = document.createElement('button');
	again.type = 'button';
	again.textContent = 'Bununla devam et';
	again.addEventListener('click', () => {
		setCurrent(canvas, 'Bu fotoğraf düzenlenecek');
		prompt.focus();
	});
	actions.append(dl, again);
	if (resultFit) {
		// A new head: the user can move, size and turn it themselves.
		const fit = resultFit;
		const adjust = document.createElement('button');
		adjust.type = 'button';
		adjust.textContent = 'Kafayı ayarla';
		adjust.addEventListener('click', () => openFit(fit));
		actions.appendChild(adjust);
		resultFit = null;
	}
	if (resultBefore) {
		// A swapped face: what was in front of it (a hand, a cup) the app missed can be painted
		// back from the photo before.
		const before = resultBefore;
		const keep = document.createElement('button');
		keep.type = 'button';
		keep.textContent = 'Önündekini koru';
		keep.addEventListener('click', () => { if (current === canvas) openPainter(before); else say('Önce bu sonuçla devam et (“Bununla devam et”), sonra koru.'); });
		actions.appendChild(keep);
		resultBefore = null;
	}
	el.appendChild(actions);
	scrollDown();
	if (!adopt) {
		const p = document.createElement('p');
		p.className = 'note';
		p.setAttribute('role', 'status');
		p.textContent = 'Bu iş sürerken başka bir fotoğraf seçtin: sonuç burada, ama seçtiğin fotoğraf düzenlenmeye devam ediyor. Bu sonucu kullanmak için “Bununla devam et”.';
		el.appendChild(p);
		return;
	}
	if (current) history.push(current);
	if (history.length > HISTORY) history.shift();
	setCurrent(canvas, 'Son sonuç düzenlenecek');
	addToResults(el, img, canvas, label);
}

/** The results of this session, the newest first, as small pictures in the toolbox: one click
 * goes to that result in the chat. Only in this page: nothing is saved or sent. */
const RESULTS_KEPT = 30;
const results = [];
let resultCount = 0;

function addToResults(el, img, canvas, label) {
	resultCount += 1;
	const side = 112;
	const scale = Math.min(1, side / Math.max(canvas.width, canvas.height));
	const small = document.createElement('canvas');
	small.width = Math.max(1, Math.round(canvas.width * scale));
	small.height = Math.max(1, Math.round(canvas.height * scale));
	const ctx = small.getContext('2d');
	if (ctx) ctx.drawImage(canvas, 0, 0, small.width, small.height);
	results.unshift({ el, img, label, n: resultCount, thumb: small.toDataURL('image/png') });
	if (results.length > RESULTS_KEPT) results.length = RESULTS_KEPT;
	renderResults();
}

function renderResults() {
	const list = $('result-list');
	list.textContent = '';
	for (const r of results) {
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'result-thumb';
		b.setAttribute('aria-label', r.n + '. sonuç: ' + r.label + ' (sohbette göster)');
		const pic = document.createElement('img');
		pic.src = r.thumb;
		pic.alt = '';
		b.appendChild(pic);
		b.addEventListener('click', () => goToResult(r));
		list.appendChild(b);
	}
	$('results').hidden = !results.length;
	foldGroup(list);
}

function goToResult(r) {
	openMenu(false);
	if (!r.el.isConnected) { say('Bu sonuç artık sohbette yok.'); return; }
	const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
	r.img.tabIndex = -1;
	r.img.scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'center' });
	r.img.focus({ preventScroll: true });
	r.el.classList.remove('found');
	void r.el.offsetWidth; // the mark shows again on a second click
	r.el.classList.add('found');
	setTimeout(() => r.el.classList.remove('found'), 1600);
}

/** The photos edited before each result, the last one last ("geri al" goes back to it). */
const HISTORY = 20;
const history = [];
/** The last request: what was asked, on which photo and face, for "bir daha"; its tool or
 * look too (`tool`, `mode`), for "daha hafif" / "daha güçlü". */
let lastRun = null;
/** What stays as it is in every change from now on ("yüzü koru"): 'face', 'hair', 'background'. */
const preserved = new Set();
const PART_NAMES = { face: 'yüz', hair: 'saç', background: 'arka plan' };

/** "Referans al" under a search: that source is the reference of the next requests. */
function pickReference(source, found) {
	offerReference({ title: String(source.title || '').slice(0, 100), uri: String(source.uri || '').slice(0, 500),
		query: String(found.query || '').slice(0, 200), summary: String(found.summary || '').slice(0, 400) });
}

/** `picked` is the reference of the next requests (see `reference`), until another is picked or
 * it is taken off; the message offers to add its picture: a file the user chooses, or the
 * picture at a link (a direct picture link, or a YouTube video's thumbnail), each only when
 * clicked. link: one the user wrote, filled in. */
function offerReference(picked, link = '') {
	if (reference && reference.image && reference !== picked) reference.image = null;
	reference = picked;
	addMessage('bot', (el) => {
		const words = document.createElement('p');
		words.textContent = 'Referans seçildi: “' + picked.title + '”. Beyin yalnızca başlığını, bağlantısını ve arama özetini görür; '
			+ 'ondan düzeni, yazı yerleşimini ve renk havasını alır (yüzün ve saçın senin kalır). İstersen görselini de ekle: '
			+ 'yalnızca bu sayfada durur, hiçbir yere gönderilmez. Sonra ne yapılacağını yaz, ör. “bu düzende yap”.';
		el.appendChild(words);
		const preview = document.createElement('div');
		preview.className = 'ref-preview';
		el.appendChild(preview);
		const status = document.createElement('p');
		status.className = 'note';
		status.setAttribute('role', 'status');
		el.appendChild(status);
		const show = (canvas, from) => {
			if (reference !== picked) { status.textContent = 'Bu referans artık seçili değil.'; return; }
			picked.image = canvas;
			preview.textContent = '';
			const img = document.createElement('img');
			img.src = canvas.toDataURL('image/png');
			img.alt = 'Referans görseli: ' + picked.title;
			preview.appendChild(img);
			// Measured here: its layout from its pixels, its faces' places on this computer
			// (/api/look); only these labels and numbers go to the brain, never the picture.
			const scale = Math.min(1, LAYOUT_SIDE / Math.max(canvas.width, canvas.height));
			const tiny = document.createElement('canvas');
			tiny.width = Math.max(1, Math.round(canvas.width * scale));
			tiny.height = Math.max(1, Math.round(canvas.height * scale));
			const ctx = tiny.getContext('2d', { willReadFrequently: true });
			ctx.drawImage(canvas, 0, 0, tiny.width, tiny.height);
			picked.layout = layoutOf(ctx.getImageData(0, 0, tiny.width, tiny.height));
			picked.look = null;
			status.textContent = 'Referans görseli eklendi (' + from + '); yalnızca bu sayfada duruyor. Bu bilgisayarda ölçülen düzeni: '
				+ layoutWords(picked.layout) + '.';
			lookAt(canvas).then((facts) => {
				if (reference !== picked || picked.image !== canvas || !facts) return;
				picked.look = facts;
				const count = Array.isArray(facts.faces) ? facts.faces.length : 0;
				status.textContent += ' Yüz: ' + (count ? count : 'yok') + '. Bu referansla yapılan her plan önce sana gösterilir.';
			});
		};
		const small = (img) => {
			const scale = Math.min(1, REFERENCE_SIDE / Math.max(img.width, img.height));
			const c = document.createElement('canvas');
			c.width = Math.max(1, Math.round(img.width * scale));
			c.height = Math.max(1, Math.round(img.height * scale));
			c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
			return c;
		};
		const actions = document.createElement('div');
		actions.className = 'actions';
		const file = document.createElement('input');
		file.type = 'file';
		file.accept = 'image/png,image/jpeg,image/webp';
		file.hidden = true;
		file.addEventListener('change', async () => {
			const chosen = file.files && file.files[0];
			file.value = '';
			const problem = referenceFileProblem(chosen);
			if (problem) { status.textContent = problem; return; }
			const url = URL.createObjectURL(chosen);
			try {
				show(small(await loadImage(url)), 'dosyadan');
			} catch (e) {
				status.textContent = 'Görsel açılamadı.';
			} finally {
				URL.revokeObjectURL(url);
			}
		});
		const add = document.createElement('button');
		add.type = 'button';
		add.textContent = 'Referans görseli ekle';
		add.addEventListener('click', () => file.click());
		const linkBox = document.createElement('input');
		linkBox.type = 'url';
		linkBox.className = 'ref-link';
		linkBox.placeholder = 'https://… görsel ya da YouTube bağlantısı';
		linkBox.setAttribute('aria-label', 'Referans görselinin bağlantısı');
		linkBox.value = link;
		const take = document.createElement('button');
		take.type = 'button';
		take.textContent = 'Bağlantıdan görseli al';
		take.addEventListener('click', async () => {
			const url = linkBox.value.trim();
			if (!url.startsWith('https://')) { status.textContent = 'Yalnızca https:// ile başlayan bir bağlantı alınır.'; return; }
			take.disabled = true;
			status.textContent = 'Görsel alınıyor… (yalnızca bu bağlantı, korumalı)';
			try {
				const r = await fetch(backendUrl() + '/api/reference/fetch', {
					method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url }),
				});
				const j = await r.json().catch(() => null);
				if (!r.ok || !j || !j.image) throw new Error(j && typeof j.detail === 'string' ? j.detail : 'HTTP ' + r.status);
				show(small(await loadImage('data:image/png;base64,' + j.image)), 'bağlantıdan');
			} catch (e) {
				status.textContent = 'Görsel alınamadı: ' + e.message;
			} finally {
				take.disabled = false;
			}
		});
		const off = document.createElement('button');
		off.type = 'button';
		off.textContent = 'Referansı kaldır';
		off.addEventListener('click', () => {
			picked.image = null;
			picked.layout = null;
			picked.look = null;
			if (reference === picked) reference = null;
			preview.textContent = '';
			for (const b of [add, take, off]) b.disabled = true;
			linkBox.disabled = true;
			say('Referans kaldırıldı.');
		});
		actions.append(add, file, linkBox, take, off);
		el.appendChild(actions);
	});
}

/** A short answer from the bot. */
function say(text) {
	addMessage('bot', (el) => { el.textContent = text; });
}

/** "Geri al": the photo before the last result is edited again. */
function undo() {
	const before = history.pop();
	if (!before) { say('Geri alınacak bir değişiklik yok.'); return; }
	setCurrent(before, 'Önceki hâli düzenlenecek');
	say('Geri aldım: bir önceki hâline döndü.');
}

/** The photos added (pasted or chosen, at most MAX_PHOTOS), in the order added: the one
 * edited (current), the face for a face swap (facePhoto) and others to switch to. */
const MAX_PHOTOS = 10;
let photos = [];
/** The saved tests (see useTest), read from this browser at start. */
let tests = [];

/** canvas as the photo edited: it takes the place of the one edited before (a result), or is
 * added to the photos. null takes all photos away. */
function setCurrent(canvas, label) {
	if (!canvas) photos = [];
	else if (!photos.includes(canvas)) {
		const at = photos.indexOf(current);
		if (at >= 0) photos[at] = canvas;
		else photos.push(canvas);
	}
	current = canvas;
	if (!canvas) setFacePhoto(null);
	renderTray();
	setPaintMask(null);
	$('attachment').hidden = !canvas;
	updateModes();
	if (canvas) {
		$('attachment-img').src = canvas.toDataURL('image/png');
		$('attachment-label').textContent = label;
	}
	updatePlaceholder();
}

function setCaptionMode(on) {
	captionMode = on;
	$('mode').hidden = !on;
	$('caption-toggle').setAttribute('aria-pressed', on ? 'true' : 'false');
	updateModes();
	updatePlaceholder();
}

function updatePlaceholder() {
	if (captionMode) prompt.placeholder = 'Üst yazı | Alt yazı';
	else if (current && paintMask) prompt.placeholder = 'Boyadığın yere ne gelsin? (ör. kaslı kollar)';
	else if (current) prompt.placeholder = 'Fotoğrafta neyi değiştireyim?';
	else prompt.placeholder = 'Ne istediğini yaz…';
}

/** An image (or canvas) copied to a canvas, scaled down so its longer side is at most MAX_SIDE. */
function toCanvas(source, width, height) {
	const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
	const c = document.createElement('canvas');
	c.width = Math.max(1, Math.round(width * scale));
	c.height = Math.max(1, Math.round(height * scale));
	c.getContext('2d').drawImage(source, 0, 0, c.width, c.height);
	return c;
}

function loadImage(src) {
	return new Promise((resolve, reject) => {
		const img = new Image();
		img.onload = () => resolve(img);
		img.onerror = () => reject(new Error('Görsel okunamadı.'));
		img.src = src;
	});
}

function apiSize(canvas) {
	if (!canvas) return '1024x1024';
	const r = canvas.width / canvas.height;
	if (r > 1.2) return '1536x1024';
	if (r < 1 / 1.2) return '1024x1536';
	return '1024x1024';
}

async function callBackend(path, options) {
	let r;
	try {
		r = await fetch(backendUrl() + path, options);
	} catch (e) {
		throw new Error(localAI
			? 'Uygulama kapandı: yapay zekâ çalışırken çökmüş olabilir. Masaüstündeki simgeden yeniden aç. Yine olursa uygulama klasöründeki backend\\launch.log dosyasının son satırlarını gönder.'
			: 'Yapay zekâ sunucusuna ulaşılamadı (' + backendUrl() + '). Uygulama kapalı olabilir: masaüstündeki simgeden yeniden aç.');
	}
	let j = null;
	try { j = await r.json(); } catch (e) { j = null; }
	if (!r.ok) {
		const detail = j && j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : 'HTTP ' + r.status;
		if (endedByUser(r.status, detail)) {
			const stopped = new Error('İptal ettin.');
			stopped.cancelled = true;
			throw stopped;
		}
		const failed = new Error('İstek başarısız: ' + detail);
		failed.action = j && typeof j.action === 'string' ? j.action : null;  // app.py error_code
		throw failed;
	}
	if (!j || !j.image) throw new Error('Sunucu görsel döndürmedi.');
	lastPromptUsed = j.prompt_used || null;
	lastChecks = j.checks && typeof j.checks === 'object' ? j.checks : null;
	lastAdvice = Array.isArray(j.advice) ? j.advice.map(String) : [];
	const img = await loadImage('data:image/png;base64,' + j.image);
	return toCanvas(img, img.width, img.height);
}

/** The face (the biggest, or the one at tool.who) with another expression (tool.expression,
 * router EXPRESSIONS), the person kept; tool.level 'less' or 'more'. */
async function expressionRequest(tool) {
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	const body = new FormData();
	body.append('image', await new Promise((res) => current.toBlob(res, 'image/png')), 'image.png');
	body.append('expression', tool.expression);
	if (tool.who) body.append('person', tool.who);
	if (tool.level) body.append('level', tool.level);
	return callBackend('/api/expression', { method: 'POST', body });
}

/** text goes to the model; with a photo, mask (painted pixels = change) and strength may be given. */
/** The photo redrawn sharper (and twice as big when small) by the super-resolution network. */
async function sharpenRequest() {
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	const body = new FormData();
	body.append('image', await new Promise((res) => current.toBlob(res, 'image/png')), 'image.png');
	return callBackend('/api/sharpen', { method: 'POST', body });
}

/** Saçı düzelt (backend /api/hair-fix): the hair's rough edge cleaned; what was done (or that
 * nothing rough was found) is said under the result. */
async function hairFixRequest() {
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	const body = new FormData();
	body.append('image', await new Promise((res) => current.toBlob(res, 'image/png')), 'image.png');
	const out = await callBackend('/api/hair-fix', { method: 'POST', body });
	resultNote = lastAdvice.join(' ') || null;
	return out;
}

/** What a request the rules don't understand means (backend /api/meaning, on this computer):
 * { route, say, score } or null, also when it can't be asked. */
async function meaningOf(text) {
	const body = new FormData();
	body.append('text', text);
	try {
		busy = true;
		send.disabled = true;
		const r = await fetch(backendUrl() + '/api/meaning', { method: 'POST', body });
		return r.ok ? (await r.json()).match || null : null;
	} catch (e) {
		return null;
	} finally {
		busy = false;
		send.disabled = false;
	}
}

/** The caption (tool.where) or the painted part (tool.painted) taken away and filled in. */
async function eraseRequest(tool) {
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	const body = new FormData();
	body.append('image', await new Promise((res) => current.toBlob(res, 'image/png')), 'image.png');
	if (tool.painted && paintMask) body.append('mask', await new Promise((res) => maskForBackend(paintMask).toBlob(res, 'image/png')), 'mask.png');
	else body.append('where', tool.where || 'all');
	return callBackend('/api/erase', { method: 'POST', body });
}

/* One rule for every tool: it changes only its own area, and what it doesn't change keeps its
 * lines. lines: what the line-keeping model follows while the area is repainted:
 *   'photo'   a look (body, clothes, retouch): the person's lines and the room's, so nothing is
 *             invented in the room around a bigger arm
 *   'person'  a character: the person's lines only, the costume's scene may replace the room
 *   false     the area is meant to be new (background, a hand-painted area)
 * source: the picture to change (a step's result for the next step). keepPrint: the print and
 * writing on the clothes in the area are put back from the photo after. */
async function aiRequest(text, mask = paintMask, strength = null, lines = false, source = current, keepPrint = false) {
	if (source) {
		const blob = await new Promise((res) => source.toBlob(res, 'image/png'));
		const body = new FormData();
		body.append('prompt', text);
		body.append('size', apiSize(source));
		body.append('image', blob, 'image.png');
		if (mask) body.append('mask', await new Promise((res) => maskForBackend(mask).toBlob(res, 'image/png')), 'mask.png');
		if (strength !== null) body.append('strength', String(strength));
		if (lines) body.append('lines', lines);
		if (keepPrint) body.append('keep_print', 'true');
		return callBackend('/api/edit', { method: 'POST', body });
	}
	return callBackend('/api/generate', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ prompt: text, size: '1024x1024' }),
	});
}

/** Capitals for a caption: Turkish rules, English for plainly English text (router capitals). */
function upper(text) {
	return capitals(text);
}

/** `current` with the top | bottom captions drawn on it, as a new canvas. */
export function drawCaptions(source, text, font = captionFont()) {
	const parts = text.split('|');
	const top = upper((parts[0] || '').trim());
	const bottom = upper(parts.slice(1).join('|').trim());
	const W = source.width;
	const H = source.height;
	const out = document.createElement('canvas');
	out.width = W;
	out.height = H;
	const ctx = out.getContext('2d');
	ctx.drawImage(source, 0, 0);
	const margin = Math.max(2, Math.round(Math.min(W, H) * 0.03));
	const boxW = Math.max(1, W - 2 * margin);
	const boxH = Math.max(1, H * MAX_BOX_SHARE);
	const measureAt = (size) => {
		ctx.font = 'bold ' + size + 'px ' + font;
		return (s) => ctx.measureText(s).width;
	};
	for (const [edge, caption] of [['top', top], ['bottom', bottom]]) {
		if (!caption) continue;
		const fit = fit_caption(caption, boxW, boxH, Math.round(H * MAX_SIZE_SHARE), measureAt);
		const lineH = fit.size * LINE_HEIGHT;
		const blockH = fit.lines.length * lineH;
		let y = edge === 'top' ? margin : H - margin - blockH;
		ctx.font = 'bold ' + fit.size + 'px ' + font;
		ctx.textAlign = 'center';
		ctx.textBaseline = 'top';
		ctx.lineJoin = 'round';
		ctx.lineWidth = Math.max(2, fit.size / 8);
		ctx.strokeStyle = '#000';
		ctx.fillStyle = '#fff';
		for (const line of fit.lines) {
			const ty = y + (lineH - fit.size) / 2;
			ctx.strokeText(line, W / 2, ty);
			ctx.fillText(line, W / 2, ty);
			y += lineH;
		}
	}
	return out;
}

/** The last caption drawn: on which photo, its words and the result. */
let lastCaption = null;

/** `after` with the parts kept (preserved) put back from `before`, the photo it was made from;
 * not the part the change itself is about (`what`: its tool or look), which is said. */
async function keptBack(before, after, what) {
	if (!preserved.size || !before || !after || before.width !== after.width || before.height !== after.height) return after;
	const kind = what ? (what.tool || '') : '';
	if (['effect', 'combine', 'border', 'ratio', 'use_tool', 'caption', 'sharpen'].includes(kind) || (what && what.area === 'sharpen')) return after;
	const about = new Set();
	if (what && (['face', 'expression', 'swap'].includes(what.area) || ['face', 'expression', 'swap'].includes(kind))) about.add('face');
	if (what && (what.area === 'hair' || kind === 'hair' || what.mode === 'head')) about.add('hair');
	if (what && (what.area === 'background' || kind === 'background')) about.add('background');
	const parts = [...preserved].filter((p) => !about.has(p));
	const said = [];
	if (parts.length < preserved.size) said.push('İstediğin değişiklik korunan ' + [...preserved].filter((p) => about.has(p)).map((p) => PART_NAMES[p]).join(', ') + ' üzerine, o bu sefer korunmadı.');
	const mask = document.createElement('canvas');
	mask.width = before.width;
	mask.height = before.height;
	const m = mask.getContext('2d');
	const found = [];
	try {
		if (parts.includes('face')) {
			for (const face of await findFaces(before)) m.drawImage(lookArea(before.width, before.height, face, 'face'), 0, 0);
			found.push('face');
		}
		if (parts.includes('hair') || parts.includes('background')) {
			const person = await findPerson(before, parts.includes('background') ? PERSON_MARGIN : null);
			if (parts.includes('hair') && person.faces.length) {
				m.drawImage(hairArea(person.person, person.faces[0]), 0, 0);
				found.push('hair');
			}
			if (parts.includes('background')) {
				m.drawImage(backgroundArea(person.person), 0, 0);
				found.push('background');
			}
		}
	} catch (e) {
		said.push('Korunacak yer bulunamadı (' + ((e && e.message) || e) + ').');
	}
	if (found.length && hasPaint(mask)) {
		// The kept part of the photo before, its edge softened, over the result.
		const back = document.createElement('canvas');
		back.width = before.width;
		back.height = before.height;
		const b = back.getContext('2d');
		b.filter = 'blur(' + Math.max(2, Math.round(Math.min(before.width, before.height) / 200)) + 'px)';
		b.drawImage(mask, 0, 0);
		b.filter = 'none';
		b.globalCompositeOperation = 'source-in';
		b.drawImage(before, 0, 0);
		const out = document.createElement('canvas');
		out.width = after.width;
		out.height = after.height;
		const o = out.getContext('2d');
		o.drawImage(after, 0, 0);
		o.drawImage(back, 0, 0);
		said.push('Korundu: ' + found.map((p) => PART_NAMES[p]).join(', ') + ' (fotoğraftaki hâli geri kondu).');
		after = out;
	}
	if (said.length) resultNote = (resultNote ? resultNote + ' ' : '') + said.join(' ');
	return after;
}

/** chosen: a mode picked from its button (else the typed text, which may name a mode).
 * planned: a step the brain planned (router fromBrain, with its `text` to show). True when a
 * result came. */
async function submit(chosen = null, planned = null) {
	const text = planned ? planned.text : chosen ? chosen.name : prompt.value.trim();
	const fromPlan = planStep;
	planStep = false;
	if (busy || !text) return false;
	if (!mayStart(planRunning, fromPlan)) {
		say('Önceki isteğin adımları sürüyor; bitince yeniden dene.');
		return false;
	}
	if (captionMode && !current) {
		const el = addMessage('bot', () => {});
		showError(el, 'Önce + ile bir fotoğraf ekle ya da bir görsel oluştur.');
		return;
	}
	// A face swap needs the photo of the face: the one added beside the photo, else asked for
	// first, with a button (opening the file picker needs a click); the swap starts when it is chosen.
	let swapLook = null;
	// The request as the rules read it: with the words of what it means added (see meaningOf)
	// when the rules alone did not understand it.
	let heardAs = text;
	let meant = null;
	if (!chosen && !planned && !captionMode) {
		// "Bu bağlantıdaki görseli referans al https://…": a reference of the user's own link; its
		// picture is taken only when they click (offerReference).
		const link = referenceLink(text, heard(text));
		if (link) {
			userMessage(text, null);
			prompt.value = '';
			autoGrow();
			let host = link;
			try { host = new URL(link).hostname; } catch (e) { /* the link itself */ }
			offerReference({ title: host, uri: link, query: '', summary: '' }, link);
			return true;
		}
		// "…ama yüzü aynen kalsın": the part to keep remembered, the rest asked as usual.
		const kept = keepsIn(text);
		if (kept.keep.length) {
			for (const part of kept.keep) preserved.add(part);
			const names = [...preserved].map((p) => PART_NAMES[p]).join(', ');
			prompt.value = kept.rest;
			autoGrow();
			if (!kept.rest) {
				userMessage(text, null);
				say('Tamam: bundan sonraki değişikliklerde korunacak: ' + names + '. Kaldırmak için “korumayı bırak”.');
				return true;
			}
			say('Korunacak: ' + names + ' (“korumayı bırak” ile kalkar). İstek: “' + kept.rest + '”');
			return submit();
		}
		let asked = route(text);
		if (asked.tool === 'unkeep') {
			userMessage(text, null);
			prompt.value = '';
			say(preserved.size ? 'Korunanlar bırakıldı (' + [...preserved].map((p) => PART_NAMES[p]).join(', ') + '); artık her yer değişebilir.' : 'Korunan bir şey yoktu.');
			preserved.clear();
			return true;
		}
		if (asked.tool === 'adjust') {
			prompt.value = '';
			const how = asked.way === 'less' ? 'daha hafif' : 'daha güçlü';
			const base = lastRun && (lastRun.tool || lastRun.mode);
			const next = adjusted(base, asked.way);
			if (!next) {
				userMessage(text, null);
				const knob = base && (typeof base.strength === 'number' || base.tool === 'expression' || base.tool === 'effect' || base.area === 'expression');
				say(!lastRun ? 'Önce bir değişiklik iste; sonra “' + how + '” ile ayarlarım.'
					: knob ? 'Son değişiklik zaten en ' + (asked.way === 'less' ? 'hafif' : 'güçlü') + ' hâlinde.'
						: 'Son işlemin gücü ayarlanamıyor (yüz değiştirme, karakter ve bütün fotoğraf düzenlemesinde yok); “bir daha” ile yeniden deneyebilirsin.');
				return true;
			}
			// The same change, on the same photo it was made on, lighter or stronger.
			if (lastRun.input) setCurrent(lastRun.input, 'Bu fotoğraf düzenlenecek');
			if (lastRun.face) setFacePhoto(lastRun.face);
			if (lastRun.tool) return submit(null, { ...next, text: (lastRun.tool.label || lastRun.text) + ' (' + how + ')' });
			return submit(next);
		}
		if (asked.tool === 'noop') {
			userMessage(text, current);
			say(asked.label);
			return true;
		}
		if (asked.tool === 'undo') {
			userMessage(text, null);
			prompt.value = '';
			undo();
			return;
		}
		if (asked.tool === 'repeat') {
			prompt.value = '';
			if (!lastRun) { userMessage(text, null); say('Tekrarlanacak bir istek yok; önce bir şey iste.'); return; }
			// The same request on the same photo again: another try (another seed).
			if (lastRun.input) setCurrent(lastRun.input, 'Bu fotoğraf düzenlenecek');
			if (lastRun.face) setFacePhoto(lastRun.face);
			if (lastRun.planned) return submit(null, lastRun.planned);
			if (lastRun.chosen) return submit(lastRun.chosen);
			prompt.value = lastRun.text;
			return submit();
		}
		// A recipe named ("önce sonra yap"): its steps, here, without the brain.
		const recipe = !paintMask && !skipBrain && recipeIn(text, recipeList);
		if (recipe) {
			userMessage(text, current);
			prompt.value = '';
			autoGrow();
			say('Tarif: ' + recipe.name + ' (' + recipe.steps.length + ' adım)');
			return runPlan(recipe.steps.map((step) => ({ step, tool: fromBrain(step) })));
		}
		// Several known actions: run them locally in order, without a language-model request.
		const offlinePlan = !paintMask && !skipBrain ? localPlan(text) : null;
		if (offlinePlan) {
			userMessage(text, current);
			prompt.value = '';
			autoGrow();
			const el = addMessage('bot', (m) => { m.textContent = 'Yerel plan: ' + offlinePlan.map((tool) => tool.label).join(' → '); });
			if (!(await approved(el))) return false;
			return runPlan(offlinePlan.map((tool) => ({ step: tool, tool })));
		}
		// Not understood by the words: matched by meaning on this computer ("spor salonundan
		// çıkmış gibi" is "kaslı yap"), only when the match is clear; else as before.
		if (current && !paintMask && !skipBrain && localAI && asked.tool === 'edit') {
			const found = await meaningOf(text);
			const again = found && found.say ? route(text + ' ' + found.say) : null;
			if (again && again.tool !== 'edit') {
				heardAs = text + ' ' + found.say;
				meant = found;
				asked = again;
			}
		}
		// Several steps, ideas, a question, or not understood: the brain plans it (when it is on).
		if (brainOn && !paintMask && !skipBrain && wantsBrain(heardAs, current ? asked : null)) {
			if (Date.now() < brainPausedUntil) {
				const minutes = Math.ceil((brainPausedUntil - Date.now()) / 60000);
				say('Beyin ücretsiz sınır yüzünden ' + (minutes >= 90 ? 'yaklaşık ' + Math.round(minutes / 60) + ' saat' : minutes + ' dakika')
					+ ' bekliyor; kendi kurallarımla deniyorum.');
			} else {
				prompt.value = '';
				autoGrow();
				return askBrain(text);
			}
		}
	}
	const shownAlready = skipBrain;
	skipBrain = false;
	if (!chosen && !planned && !captionMode && current && !paintMask) {
		const asked = route(heardAs);
		// People in this photo ("soldakinin yüzünü sağdakine koy", "yüzlerini değiştir"): the
		// face is taken from the photo itself. With two photos or more the places name photos.
		if (asked.tool === 'swap' && (asked.both || (asked.from && photos.length < 2))) {
			const other = { left: 'right', right: 'left' }[asked.from] || null;
			swapLook = {
				...LOOKS.find((l) => l.area === 'swap' && l.mode === asked.mode), face: null, samePhoto: true,
				everyone: false, both: asked.both, person: asked.to || other, sourcePerson: asked.from,
				edit_prompt: asked.edit_prompt, unused_prompt: asked.unused_prompt, keep_hair: asked.keep_hair,
			};
		}
		const pick = !swapLook && asked.tool === 'swap' && photos.length > 1 ? faceFrom(heardAs, photos.length) : null;
		if (pick && pick.from && photos[pick.from - 1]) {
			// "Soldakinin yüzünü sağdakine koy", "üçüncüdeki yüzü ilkine koy": the photo named is
			// the face, the other one named (else the one edited, else the next) is edited.
			const face = photos[pick.from - 1];
			const target = (pick.to && pick.to !== pick.from && photos[pick.to - 1])
				|| (current !== face ? current : photos.find((p) => p !== face));
			if (target !== current) setCurrent(target, 'Düzenlenecek fotoğraf');
			setFacePhoto(face);
		}
		if (swapLook) {
			// done above
		} else if (asked.tool === 'swap' && facePhoto) {
			// "benim yüzümü ortadakine koy": the face photo's face on the person named.
			const person = pick && pick.from ? null : asked.to;
			swapLook = {
				...LOOKS.find((l) => l.area === 'swap' && l.mode === asked.mode), face: facePhoto, everyone: asked.everyone, person,
				edit_prompt: asked.edit_prompt, unused_prompt: asked.unused_prompt, keep_hair: asked.keep_hair,
			};
		} else if (asked.tool === 'swap') {
			userMessage(text, current);
			prompt.value = '';
			autoGrow();
			faceTarget = asked.to;
			faceWords = { edit_prompt: asked.edit_prompt, unused_prompt: asked.unused_prompt, keep_hair: asked.keep_hair };
			askForFace(asked.everyone, asked.mode);
			return;
		}
	}
	busy = true;
	send.disabled = true;
	lastRun = { text, chosen, planned, input: current, face: facePhoto, caption: captionMode };
	const startedOn = current;
	const mode = captionMode || planned ? null : chosen || swapLook || modeIn(text);
	// A photo and free text: pick the tool for it (background, hair, body, a caption, ...).
	const routed = planned || (!captionMode && !mode && current ? route(heardAs) : null);
	const tool = planned ? (['edit', 'create'].includes(planned.tool) ? null : planned)
		// "Sil" over a painted part: that part taken away and filled in, not drawn anew.
		: !mode && paintMask && current && wantsErase(text) ? { tool: 'erase', painted: true, label: 'Boyanan yer siliniyor, yeri arkasındaki gibi doldurulur' }
		: routed && (routed.tool === 'caption' || (!paintMask && routed.tool !== 'edit')) ? routed : null;
	// What the request was taken for, so a misunderstanding shows at once.
	lastRun.tool = tool;
	lastRun.mode = mode;
	const shown = planned ? text
		: tool ? text + ' → ' + tool.label + (meant ? ' (anlamından: “' + meant.say + '”)' : '')
		: mode && mode.area === 'swap' && (mode.samePhoto || mode.face) ? text + ' → ' + swapSays(mode, photos.indexOf(mode.face) + 1, photos.indexOf(current) + 1, photos.length)
		: mode && current && !paintMask ? text + (mode.area ? '' : ' (yüz aynı kalır)')
		: routed && routed.tool === 'edit' && !paintMask ? text + ' → tüm fotoğraf değişiyor (yüz, vücut, saç ya da arka plan isteği diye anlamadım)'
		: text;
	if (planned) say(shown);
	else if (!shownAlready) userMessage(shown, captionMode ? null : current && paintMask ? withPaint(current, paintMask) : current, mode && mode.face);
	if (!chosen && !planned) prompt.value = '';
	autoGrow();
	let note = null;
	if (!captionMode) await healthChecked.catch(() => null);
	if (localAI && !captionMode) {
		note = localAIUsed
			? 'Bilgisayarında hazırlanıyor…'
			: 'Bilgisayarında hazırlanıyor. İlk seferde model yüklenir, bir dakika kadar sürebilir.';
		localAIUsed = true;
	}
	const el = workingMessage(note);
	const stopProgress = localAI && !captionMode ? watchProgress(el) : () => {};
	let ok = false;
	let failed = null;
	noteShown = null;
	lastChecks = null;
	try {
		if (captionMode || (tool && tool.tool === 'caption')) {
			if (document.fonts && document.fonts.load) {
				await document.fonts.load('bold 40px ' + captionFont()).catch(() => null);
			}
			// Right after a caption: drawn again on the photo before it, not over the old words.
			const again = lastCaption && lastCaption.result === current;
			const base = again ? lastCaption.base : current;
			const words = again ? mergeCaption(lastCaption.words, tool ? tool.caption : text) : tool ? tool.caption : text;
			const drawn = drawCaptions(base, words);
			showResult(el, drawn, 'Meme: ' + words);
			lastCaption = { base, words, result: drawn };
			ok = true;
		} else if (tool) {
			lastPromptUsed = null;
			resultNote = null;
			const out = await keptBack(startedOn, await toolRequest(tool), tool);
			ok = current === startedOn;
			showResult(el, out, 'Yapay zekâ sonucu: ' + text, ok);
			showNote(el);
		} else {
			lastPromptUsed = null;
			resultNote = null;
			resultFit = null;  // set again by a head swap (swapRequest)
			const made = mode ? modeRequest(mode, text)
				: planned ? aiRequest(planned.prompt, null, null, false, planned.tool === 'create' ? null : current)
					: aiRequest(text);
			const out = await keptBack(startedOn, await made, mode);
			ok = current === startedOn;
			showResult(el, out, 'Yapay zekâ sonucu: ' + text, ok);
			showNote(el);
			if (!planned && lastPromptUsed && lastPromptUsed !== text) {
				const used = document.createElement('p');
				used.className = 'note';
				used.textContent = 'Modele İngilizce gitti: “' + lastPromptUsed + '”';
				el.appendChild(used);
				scrollDown();
			}
		}
	} catch (e) {
		failed = e && e.cancelled ? 'kullanıcı iptal etti' : (e && e.message) || String(e);
		showFailure(el, e);
	} finally {
		stopProgress();
		busy = false;
		send.disabled = false;
		prompt.focus();
	}
	remember({ what: shown, ok: ok && !failed, note: noteShown, error: failed, checks: lastChecks });
	if (ok && !failed && !batchRun) offerBatch(el);
	return ok;
}

/* "Diğerlerine de uygula": the request just done, run again on each other photo in the tray,
 * one after another (never two at once), with the same face photo and caption mode. Each
 * result comes in the chat as usual; "Durdur" lets the one running finish and skips the rest. */
/** @type {{ stop: boolean } | null} */
let batchRun = null;

function offerBatch(el) {
	const run = lastRun;
	const n = batchTargets(photos, { current, face: facePhoto, moreFaces }).length;
	const actions = el.querySelector('.actions');
	if (!n || !repeatable(run) || !actions) return;
	const b = document.createElement('button');
	b.type = 'button';
	b.textContent = 'Diğerlerine de uygula (' + n + ')';
	b.addEventListener('click', () => { b.disabled = true; runBatch(run); });
	actions.appendChild(b);
}

async function runBatch(run) {
	if (busy || batchRun) { say('Önce süren iş bitsin, sonra yeniden dene.'); return; }
	const targets = batchTargets(photos, { current, face: facePhoto, moreFaces });
	if (!targets.length) { say('Tepside başka fotoğraf kalmadı.'); return; }
	const state = { stop: false };
	batchRun = state;
	const captionBefore = captionMode;  // set for each photo as the request had it, then back
	const total = targets.length;
	let done = 0;
	let failed = 0;
	let status = null;
	let stop = null;
	const box = addMessage('bot', (m) => {
		status = document.createElement('p');
		status.setAttribute('role', 'status');
		m.appendChild(status);
		const actions = document.createElement('div');
		actions.className = 'actions';
		stop = document.createElement('button');
		stop.type = 'button';
		stop.textContent = 'Durdur';
		stop.addEventListener('click', () => {
			state.stop = true;
			stop.disabled = true;
			status.textContent = 'Toplu iş bu fotoğraf bitince duracak.';
		});
		actions.appendChild(stop);
		m.appendChild(actions);
	});
	try {
		for (let i = 0; i < total && !state.stop; i++) {
			// Kept just above the photo being worked on, so "Durdur" stays in sight.
			if (box.parentNode) box.parentNode.appendChild(box);
			status.textContent = 'Toplu iş: ' + (i + 1) + '/' + total + ' (“' + run.text + '”)';
			setCurrent(targets[i], 'Toplu iş ' + (i + 1) + '/' + total + ': bu fotoğraf düzenleniyor');
			if (run.face && photos.includes(run.face)) setFacePhoto(run.face);
			setCaptionMode(!!run.caption);
			let ok;
			if (run.chosen) ok = await submit(run.chosen);
			else {
				prompt.value = run.text;
				ok = await submit();
			}
			if (ok) done += 1;
			else failed += 1;
		}
	} finally {
		batchRun = null;
		box.remove();
		setCaptionMode(captionBefore);
		say(batchSummary({ total, done, failed, stopped: state.stop }));
	}
}

/* What the brain is told besides the words (see backend brain._facts): how the last steps
 * went, and what the photos are like as measured on this computer (backend /api/look). The
 * photos themselves never leave this computer. */
const outcomes = [];
/** What was said under the last result (resultNote, once shown) and how alike its new face is. */
let noteShown = null;
let lastChecks = null;

function remember(outcome) {
	outcomes.push({ ...outcome, what: String(outcome.what || '').slice(0, 120) });
	while (outcomes.length > 3) outcomes.shift();
}

/** Each photo is measured once (the measurement is kept with the photo, dropped with it). */
const looks = new WeakMap();

async function lookAt(canvas) {
	if (!canvas) return null;
	if (looks.has(canvas)) return looks.get(canvas);
	let facts = null;
	try {
		const body = new FormData();
		body.append('image', await new Promise((res) => canvas.toBlob(res, 'image/png')), 'image.png');
		const r = await fetch(backendUrl() + '/api/look', { method: 'POST', body, signal: AbortSignal.timeout(10000) });
		facts = r.ok ? await r.json() : null;
	} catch (e) {
		facts = null;  // not measured: the brain plans without it, as before
	}
	if (facts) looks.set(canvas, facts);
	return facts;
}

/* The brain (backend /api/brain, Gemini): what the word rules can't do is planned there as
 * steps of the tools here, run one after another, each on the last result. Only text goes
 * out: the message, the last messages, how many photos there are and what they are like as
 * measured here (lookAt), never a photo. */
let brainOn = false;
/** The recipes (backend /api/recipes): the app's and the user's own. */
let recipeList = [];
/** The tools the user saved (backend /api/tools): drawing steps, or Python run in the cage. */
let toolList = [];
/** Tools the brain made in this session and the user has not saved: used by their plans, kept
 * only while the page is open ("Aracı kaydet" under the plan saves one). */
let madeTools = [];
/** The conversation with the brain so far (text only), for "yazıyı değiştir" and the like. */
const brainHistory = [];
/** The web source the user picked under a search ("Referans al") or gave as a link:
 * { title, uri, query, summary, image? }, in this page's memory only (not in history, not
 * saved). Its picture (image: a small canvas) is taken only when the user asks (a file they
 * choose, or a link the backend fetches, guarded) and is never sent anywhere: the brain gets
 * the words alone (referenceForBrain), and takes only the layout, caption place, shape and mood. */
let reference = null;
/** Set to run a message with the word rules after the brain could not answer it. */
let skipBrain = false;
/** When a free limit of the brain is over (ms; the backend says how long it waits). Until
 * then messages go to the word rules, without asking. */
let brainPausedUntil = 0;

/** A Python tool's error in the cage, sent back to the brain once to be fixed. */
let cageFailure = null;

async function askBrain(text, fixing = false) {
	if (fixing) say('Araç çalışırken hata verdi; beyin hatayı görüp düzeltiyor…');
	else userMessage(text, current);
	busy = true;
	send.disabled = true;
	const el = workingMessage('Beyin düşünüyor…');
	let answer = null;
	let why = null;
	const look = { current: await lookAt(current), face: facePhoto && facePhoto !== current ? await lookAt(facePhoto) : null };
	// The reference as words and labels only; a plan made with its picture's layout is always shown first.
	const sentReference = referenceForBrain(reference);
	const withReference = !!(sentReference && sentReference.layout);
	try {
		const r = await fetch(backendUrl() + '/api/brain', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({
				message: text.slice(0, 1000),
				context: {
					photos: photos.length, current: photos.indexOf(current) + 1 || null, face_photo: !!facePhoto, recipes: recipeList.map((r) => r.name),
					look, results: outcomes.slice(-3), reference: sentReference,
				},
				history: brainHistory.slice(-10),
			}),
		});
		const j = await r.json().catch(() => null);
		if (r.ok && j) answer = j;
		else why = j && j.detail ? (j.detail.message || (typeof j.detail === 'string' ? j.detail : 'HTTP ' + r.status)) : 'HTTP ' + r.status;
		if (!answer && j && j.detail && j.detail.kind === 'limit' && j.detail.seconds > 0) brainPausedUntil = Date.now() + j.detail.seconds * 1000;
	} catch (e) {
		why = 'uygulamaya ulaşılamadı';
	}
	busy = false;
	send.disabled = false;
	if (!answer) {
		// The brain is not there (no key, the free limit, offline): the word rules do what they can.
		el.className = 'msg bot note-only';
		el.removeAttribute('aria-label');
		el.textContent = 'Beyin şu an cevap veremedi: ' + why + '. Kendi kurallarımla deniyorum.';
		skipBrain = true;
		prompt.value = text;
		return submit();
	}
	const steps = (answer.steps || []).map((step) => ({ step, tool: fromBrain(step) }));
	brainHistory.push({ role: 'user', text });
	brainHistory.push({ role: 'model', text: [answer.reply, steps.length ? '[adımlar: ' + steps.map(({ step }) => JSON.stringify(step)).join(', ') + ']' : '',
		answer.request ? '[talep: ' + answer.request.title + ']' : '',
		answer.question ? '[soru: ' + answer.question.text + ' ' + (answer.question.options || []).join(' / ') + ']' : ''].filter(Boolean).join(' ') });
	while (brainHistory.length > 20) brainHistory.shift();
	for (const t of answer.made || []) {
		const key = t.name.toLocaleLowerCase('tr');
		madeTools = madeTools.filter((m) => m.name.toLocaleLowerCase('tr') !== key).concat([t]).slice(-10);
	}
	showPlan(el, answer, steps, text);
	cageFailure = null;
	// Several steps: shown first, run when the user says so (one step runs at once).
	// Two steps or more, or any plan made after a reference picture (the user sees what is taken from it).
	const planned = steps.filter(({ tool }) => tool).length;
	if (planned >= 1 && withReference && !fixing) recipeCard(el, referenceRecipe(sentReference, answer.steps));
	if ((planned >= 2 || (planned >= 1 && withReference)) && !fixing && !(await approved(el))) return false;
	const ok = await runPlan(steps);
	if (!ok && cageFailure && !fixing) {
		const failed = cageFailure;
		cageFailure = null;
		return askBrain('[Araç hatası] “' + failed.name + '” Python aracı çalışırken hata verdi:\n' + failed.error
			+ '\nAynı adla make_code_tool ile düzelt, sonra use_tool ile yeniden kullan.', true);
	}
	// Several steps that worked: kept as a recipe if the user wants (never on its own).
	const keepable = steps.length >= 2 && steps.every(({ tool }) => tool && !['undo', 'recipe', 'create'].includes(tool.tool));
	if (ok && keepable) offerRecipe(el, answer.steps);
	return ok;
}

/** A name kept already (409): "Güncelle" (that one, its version one up) or "Yeni adla kaydet"
 * (both kept, the new one "ad-2"), as buttons in `actions`; resolves to 'update', 'new' or null. */
function chooseSameName(actions, what) {
	return (detail) => new Promise((resolve) => {
		actions.textContent = '';
		const p = document.createElement('p');
		p.textContent = '“' + (detail.name || '') + '” adında kayıtlı bir ' + what + ' var. Ne yapayım?';
		const pick = (label, mode) => {
			const b = document.createElement('button');
			b.type = 'button';
			b.textContent = label;
			b.addEventListener('click', () => { actions.textContent = ''; resolve(mode); });
			return b;
		};
		const update = pick('Güncelle (eskisinin yerine)', 'update');
		actions.append(p, update, pick('Yeni adla kaydet (ikisi de kalsın)', 'new'), pick('Vazgeç', null));
		update.focus();
	});
}

/** "Aracı kaydet" under a plan that made a tool: kept in the + menu (Araçlar) only when the
 * user says so. A saved tool of the same name is never replaced unasked (chooseSameName). */
function offerTool(el, tool) {
	const actions = document.createElement('div');
	actions.className = 'actions';
	const save = document.createElement('button');
	save.type = 'button';
	save.textContent = 'Aracı kaydet: ' + tool.name;
	save.addEventListener('click', async () => {
		save.disabled = true;
		try {
			const j = await keep(backendUrl() + '/api/tools', { name: tool.name, description: tool.description || '',
				params: tool.params || [], ops: tool.ops || [], kind: tool.kind || 'ops', code: tool.code || '' },
			chooseSameName(actions, 'araç'));
			if (!j) { actions.remove(); say('Araç kaydedilmedi; kayıtlı olana dokunmadım.'); return; }
			const key = tool.name.toLocaleLowerCase('tr');
			madeTools = madeTools.filter((m) => m.name.toLocaleLowerCase('tr') !== key);
			await loadTools();
			actions.remove();
			say(j.tool.version > 1 ? '“' + j.tool.name + '” aracı güncellendi (sürüm ' + j.tool.version + ').'
				: j.tool.name === tool.name ? '“' + tool.name + '” aracı kaydedildi (+ menüsünde, Araçlar).'
					: 'Aynı adda bir araç vardı, ona dokunmadım; yenisi “' + j.tool.name + '” adıyla kaydedildi (+ menüsünde, Araçlar).');
		} catch (e) {
			save.disabled = false;
			say('Araç kaydedilemedi: ' + e.message);
		}
	});
	actions.appendChild(save);
	el.appendChild(actions);
}

/** "Tarif olarak kaydet" under the brain's plan: a name, then the steps are kept (backend). */
function offerRecipe(el, steps) {
	const actions = document.createElement('div');
	actions.className = 'actions';
	const open = document.createElement('button');
	open.type = 'button';
	open.textContent = 'Tarif olarak kaydet';
	open.addEventListener('click', () => {
		actions.textContent = '';
		const label = document.createElement('label');
		label.className = 'field inline';
		label.textContent = 'Tarifin adı';
		const input = document.createElement('input');
		input.type = 'text';
		input.maxLength = 60;
		input.placeholder = 'ör. Pazartesi modu';
		label.appendChild(input);
		const save = document.createElement('button');
		save.type = 'button';
		save.textContent = 'Kaydet';
		const done = async () => {
			const name = input.value.trim();
			if (name.length < 2) { input.focus(); return; }
			save.disabled = true;
			try {
				const j = await keep(backendUrl() + '/api/recipes', { name, steps }, chooseSameName(actions, 'tarif'));
				if (!j) { actions.remove(); say('Tarif kaydedilmedi; kayıtlı olana dokunmadım.'); return; }
				await loadRecipes();
				actions.remove();
				say('“' + j.recipe.name + '” tarifi ' + (j.recipe.version > 1 ? 'güncellendi (sürüm ' + j.recipe.version + ')' : 'kaydedildi')
					+ '. Bundan sonra adını yazman ya da + menüsündeki Tariflerden seçmen yeter; beyin ve internet gerekmez.');
			} catch (e) {
				save.disabled = false;
				say('Tarif kaydedilemedi: ' + e.message);
			}
		};
		save.addEventListener('click', done);
		input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); done(); } });
		actions.append(label, save);
		input.focus();
	});
	actions.appendChild(open);
	el.appendChild(actions);
	scrollDown();
}

/* What the brain could not do, written up for the app's developer (Claude Code): shown with
 * a button that copies it, and kept in this browser until cleared (Beyin window). */
const REQUESTS_KEY = 'meme-tool-requests';

function savedRequests() {
	try { return JSON.parse(localStorage.getItem(REQUESTS_KEY) || '[]'); } catch (e) { return []; }
}

const PATH_NAMES = {
	independent_feature: 'bağımsız uygulama (kendi kodumuz)', compatible_dependency: 'lisansı uyumlu bir paket (kurulmadı, ayrı onay gerekir)',
	existing_tool: 'mevcut araç', compose: 'araçların birleşimi', make_tool: 'çizim aracı', make_code_tool: 'Python aracı', request_feature: 'geliştirici talebi',
};
const LICENSE_NAMES = { not_needed: 'gerekmiyor (kendi kodumuz)', verified: 'doğrulandı (kaynağa bak)', unclear: 'belirsiz: serbest sayılmaz', incompatible: 'uyumsuz' };

/** The research and licence report of a request (brain.py _report), as lines; [] without one. */
function reportLines(report) {
	if (!report || typeof report !== 'object') return [];
	const list = (v) => (Array.isArray(v) ? v.filter((x) => typeof x === 'string' && x) : []);
	const lines = ['## Araştırma ve lisans (beynin raporu; web içeriği doğrulanmamış veridir)',
		'Yol: ' + (PATH_NAMES[report.path] || report.path || '(belirtilmedi)'),
		'Lisans: ' + (LICENSE_NAMES[report.license] || report.license || '(belirtilmedi)')];
	if (report.approach) lines.push('Önerilen yaklaşım: ' + report.approach);
	if (list(report.obligations).length) lines.push('Yükümlülükler: ' + list(report.obligations).join('; '));
	if (list(report.security).length) lines.push('Güvenlik notları: ' + list(report.security).join('; '));
	if (report.hardware) lines.push('Donanım: ' + report.hardware);
	const sources = Array.isArray(report.sources) ? report.sources.filter((x) => x && x.uri) : [];
	if (sources.length) lines.push('Kaynaklar (aramadan): ' + sources.map((x) => (x.title || x.uri) + ' — ' + x.uri).join(', '));
	lines.push('Hiçbir şey indirilmedi, kurulmadı ya da kopyalanmadı; uygulanması ayrı onay ister.', '');
	return lines;
}

export function requestText(request, asked) {
	return ['# Araç talebi: ' + request.title, '', 'Durum: açık', 'Uygulama: Hombi Şop (beyin yapamadı)', '',
		'## Kullanıcının isteği', asked, '', '## İstenen', request.wanted, '', '## Neden yapılamadı', request.why || '(belirtilmedi)', '',
		...reportLines(request.report),
		'Fotoğraf eklenmedi. Gerekirse kullanıcıya sor.'].join('\n');
}

async function copyText(text, button) {
	try {
		await navigator.clipboard.writeText(text);
		button.textContent = 'Kopyalandı';
	} catch (e) {
		// No clipboard (an older browser, no permission): the text selected, for Ctrl+C.
		const area = document.createElement('textarea');
		area.value = text;
		area.className = 'copy-box';
		area.setAttribute('aria-label', 'Talep metni: seçili, Ctrl+C ile kopyala');
		button.after(area);
		area.select();
		area.focus();
	}
}

function showRequest(el, request, asked) {
	const text = requestText(request, asked);
	const list = savedRequests().filter((r) => r !== text);
	list.push(text);
	try { localStorage.setItem(REQUESTS_KEY, JSON.stringify(list.slice(-20))); } catch (e) { /* not kept */ }
	const box = document.createElement('div');
	box.className = 'request';
	const p = document.createElement('p');
	const report = request.report && typeof request.report === 'object' ? request.report : null;
	p.textContent = 'Bunu henüz yapamıyorum: “' + request.title + '”. Uygulamaya eklenmesi için bir talep hazırladım; kopyalayıp Claude\'a (bana) gönderebilirsin.'
		+ (report ? ' Yol: ' + (PATH_NAMES[report.path] || report.path) + '. Lisans: ' + (LICENSE_NAMES[report.license] || report.license)
			+ '. Hiçbir şey indirilmedi ya da kurulmadı.' : '');
	const b = document.createElement('button');
	b.type = 'button';
	b.className = 'chip-btn';
	b.textContent = 'Talebi kopyala';
	b.addEventListener('click', () => copyText(text, b));
	box.append(p, b);
	el.appendChild(box);
}

/** The recipes from the backend, and their buttons. */
async function loadRecipes() {
	try {
		const r = await fetch(backendUrl() + '/api/recipes');
		if (!r.ok) return;
		recipeList = (await r.json()).recipes || [];
	} catch (e) {
		return;
	}
	renderRecipes();
}

function renderRecipes() {
	const list = $('recipe-list');
	list.textContent = '';
	for (const recipe of recipeList) {
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'chip-btn';
		b.textContent = recipe.name;
		b.title = [recipe.description, aboutWords(recipe)].filter(Boolean).join(' — ');
		b.addEventListener('click', () => {
			if (busy) return;
			say('Tarif: ' + recipe.name + ' (' + recipe.steps.length + ' adım)');
			runPlan(recipe.steps.map((step) => ({ step, tool: fromBrain(step) })));
		});
		list.appendChild(b);
		if (recipe.own) {
			const x = document.createElement('button');
			x.type = 'button';
			x.className = 'chip-x';
			x.textContent = '×';
			x.setAttribute('aria-label', 'Tarifi sil: ' + recipe.name);
			x.addEventListener('click', async () => {
				if (!window.confirm('“' + recipe.name + '” tarifi silinsin mi?')) return;
				const r = await fetch(backendUrl() + '/api/recipes/' + encodeURIComponent(recipe.id), { method: 'DELETE' }).catch(() => null);
				if (!r || !r.ok) { say('Tarif silinemedi.'); return; }
				await loadRecipes();
				$('recipe-list').querySelector('button')?.focus();
			});
			list.appendChild(x);
		}
	}
	$('recipes').dataset.loaded = 'true';
	updateModes();
}

/** The brain's tools from the backend, and their buttons (+ menu, Araçlar). */
async function loadTools() {
	try {
		const r = await fetch(backendUrl() + '/api/tools');
		if (!r.ok) return;
		toolList = (await r.json()).tools || [];
	} catch (e) {
		return;
	}
	renderTools();
}

function renderTools() {
	const list = $('tool-list');
	list.textContent = '';
	for (const t of toolList) {
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'chip-btn';
		b.textContent = t.name;
		b.title = [t.description, aboutWords(t)].filter(Boolean).join(' — ');
		b.addEventListener('click', () => {
			if (busy) return;
			const args = {};
			for (const p of t.params || []) {
				const v = window.prompt((p.description || p.name) + ' (' + t.name + ')', p.default || '');
				if (v === null) return;
				args[p.name] = v;
			}
			const tool = fromBrain({ tool: 'use_tool', name: t.id, args });
			submit(null, { ...tool, saved: true, label: 'Araç: ' + t.name, text: 'Araç: ' + t.name });
		});
		list.appendChild(b);
		const x = document.createElement('button');
		x.type = 'button';
		x.className = 'chip-x';
		x.textContent = '×';
		x.setAttribute('aria-label', 'Aracı sil: ' + t.name);
		x.addEventListener('click', async () => {
			if (!window.confirm('“' + t.name + '” aracı silinsin mi?')) return;
			const r = await fetch(backendUrl() + '/api/tools/' + encodeURIComponent(t.id), { method: 'DELETE' }).catch(() => null);
			if (!r || !r.ok) { say('Araç silinemedi.'); return; }
			await loadTools();
			$('tool-list').querySelector('button')?.focus();
		});
		list.appendChild(x);
	}
	updateModes();
}

/** A tool the brain made, run on the photo: drawing steps by the backend (/api/tool), Python
 * in the cage. No AI either way. */
async function useToolRequest(tool) {
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	const key = tool.name.toLocaleLowerCase('tr');
	// One the brain just made comes first (a saved one of the same name is older), unless the
	// user picked a saved one from the list.
	const made = tool.saved ? null : madeTools.find((t) => t.name.toLocaleLowerCase('tr') === key);
	const saved = made || toolList.find((t) => t.id === tool.name || t.name.toLocaleLowerCase('tr') === key);
	if (saved && saved.kind === 'python') return cageToolRequest(saved, tool);
	const body = new FormData();
	if (made) body.append('tool', JSON.stringify(made));
	body.append('image', await new Promise((res) => current.toBlob(res, 'image/png')), 'image.png');
	body.append('name', tool.name);
	body.append('args', JSON.stringify(tool.args || {}));
	if (tool.who) body.append('who', tool.who);
	return callBackend('/api/tool', { method: 'POST', body });
}

/* The Python cage (backend cage.py, cage/cage.js): a sandboxed frame with no origin, which
 * may fetch only the Pyodide files; the brain's Python runs in a worker inside it. */
const CAGE_SIDE = 2048;
let cageFrame = null;
let cageLoaded = null;
let cageFontsSent = false;
let cageJob = 0;
const cageWaiting = new Map();

function cageReady() {
	if (cageLoaded) return cageLoaded;
	cageFrame = document.createElement('iframe');
	cageFrame.setAttribute('sandbox', 'allow-scripts');
	cageFrame.setAttribute('aria-hidden', 'true');
	cageFrame.tabIndex = -1;
	cageFrame.title = 'Python kafesi';
	cageFrame.hidden = true;
	cageFrame.src = backendUrl() + '/cage/cage.html';
	cageLoaded = new Promise((resolve, reject) => {
		const timer = setTimeout(() => reject(new Error('Python kafesi yüklenemedi.')), 15000);
		window.addEventListener('message', (e) => {
			if (!cageFrame || e.source !== cageFrame.contentWindow || !e.data) return;
			if (e.data.type === 'loaded') { clearTimeout(timer); resolve(); return; }
			const done = cageWaiting.get(e.data.id);
			if (done) { cageWaiting.delete(e.data.id); done(e.data); }
		});
	});
	document.body.appendChild(cageFrame);
	return cageLoaded;
}

/** The cage's files on this computer: downloaded once (about 10 MB) when missing. */
async function cageInstalled() {
	const status = async () => { try { return await (await fetch(backendUrl() + '/api/cage')).json(); } catch (e) { return null; } };
	let s = await status();
	if (!s) throw new Error('Uygulamaya ulaşılamadı.');
	if (s.ready) return;
	say('Python kafesi ilk kez kuruluyor (yaklaşık 10 MB, bir kez). Biraz sürebilir…');
	const r = await fetch(backendUrl() + '/api/cage/setup', { method: 'POST' }).catch(() => null);
	if (!r || !r.ok) throw new Error('Python kafesi kurulamadı.');
	for (let i = 0; i < 600; i++) {
		await new Promise((res) => setTimeout(res, 1000));
		s = await status();
		if (s && s.ready) return;
		if (s && !s.running && s.error) throw new Error(s.error);
	}
	throw new Error('Python kafesinin kurulumu çok uzun sürdü; internet bağlantını kontrol et.');
}

async function cageFonts() {
	const fonts = {};
	for (const [name, file] of [['anton', 'Anton-Regular.ttf'], ['bangers', 'Bangers-Regular.ttf'], ['bebas', 'BebasNeue-Regular.ttf']]) {
		try { fonts[name] = await (await fetch(backendUrl() + '/src/meme-app/fonts/' + file)).arrayBuffer(); } catch (e) { /* no such font in the cage */ }
	}
	return fonts;
}

/** A Python tool run on the photo in the cage; a failure is kept for the brain to fix. */
async function cageToolRequest(saved, tool) {
	await cageInstalled();
	await cageReady();
	let face = null;
	try {
		const faces = await findFaces(current);
		if (faces.length) {
			const f = placed(faces, tool.who);
			face = { x: Math.round(f.x), y: Math.round(f.y), w: Math.round(f.w), h: Math.round(f.h) };
		}
	} catch (e) { face = null; }
	let source = current;
	const scale = Math.min(1, CAGE_SIDE / Math.max(current.width, current.height));
	if (scale < 1) {
		source = document.createElement('canvas');
		source.width = Math.round(current.width * scale);
		source.height = Math.round(current.height * scale);
		source.getContext('2d').drawImage(current, 0, 0, source.width, source.height);
		if (face) face = { x: Math.round(face.x * scale), y: Math.round(face.y * scale), w: Math.round(face.w * scale), h: Math.round(face.h * scale) };
	}
	const pixels = source.getContext('2d').getImageData(0, 0, source.width, source.height).data.buffer;
	const args = {};
	for (const p of saved.params || []) args[p.name] = (tool.args && tool.args[p.name]) || p.default || '';
	const id = ++cageJob;
	const message = { type: 'run', id, code: saved.code, args, face, width: source.width, height: source.height, pixels };
	if (!cageFontsSent) { message.fonts = await cageFonts(); cageFontsSent = true; }
	const answer = await new Promise((resolve) => {
		const timer = setTimeout(() => {
			// No answer at all: the frame is made again for the next tool.
			cageWaiting.delete(id);
			if (cageFrame) cageFrame.remove();
			cageFrame = null;
			cageLoaded = null;
			cageFontsSent = false;
			resolve({ type: 'error', error: 'TimeoutError: the Python cage did not answer in ' + CAGE_WAIT_MS / 1000 + ' seconds; it was started again' });
		}, CAGE_WAIT_MS);
		cageWaiting.set(id, (data) => { clearTimeout(timer); resolve(data); });
		cageFrame.contentWindow.postMessage(message, '*', [pixels]);
	});
	if (answer.type !== 'result') {
		cageFailure = { name: saved.name, error: String(answer.error || 'bilinmeyen hata').slice(-1500) };
		throw new Error('“' + saved.name + '” Python aracı hata verdi: ' + String(answer.error || '').split('\n').filter(Boolean).pop());
	}
	const w = answer.width;
	const h = answer.height;
	if (!(w > 0 && h > 0 && w <= 4096 && h <= 4096) || answer.pixels.byteLength !== w * h * 4) throw new Error('Python aracı geçersiz bir resim döndürdü.');
	const out = document.createElement('canvas');
	out.width = w;
	out.height = h;
	out.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(answer.pixels), w, h), 0, 0);
	return out;
}

/** Which long toolbox groups the user opened (this page only): a re-render keeps them open. */
const openGroups = new Set();

/** A long group (DESIGN.md): its first choices show, the rest behind "Daha fazla (n)", a
 * disclosure button that keeps its place and says whether it is open. */
function foldGroup(list) {
	const items = [...list.children];
	const shown = shownWhenFolded(items.length);
	if (shown === items.length) return;
	const toggle = document.createElement('button');
	toggle.type = 'button';
	toggle.className = 'chip-btn more-btn';
	const set = (open) => {
		items.slice(shown).forEach((item) => { item.hidden = !open; });
		toggle.textContent = foldLabel(items.length - shown, open);
		toggle.setAttribute('aria-expanded', String(open));
		if (open) openGroups.add(list.id); else openGroups.delete(list.id);
	};
	toggle.addEventListener('click', () => {
		const open = toggle.getAttribute('aria-expanded') !== 'true';
		set(open);
		// Opened: the first new choice takes the focus; closed: the button keeps it.
		if (open) /** @type {HTMLElement} */ (items[shown].querySelector('button') || items[shown]).focus();
	});
	list.appendChild(toggle);
	set(openGroups.has(list.id));
}

function renderEffects() {
	const list = $('effect-list');
	list.textContent = '';
	const chips = EFFECTS.map(([key, name]) => [name[0].toLocaleUpperCase('tr') + name.slice(1), { tool: 'effect', look: key }])
		.concat([['Çerçeve', { tool: 'border', size: '4', colour: 'white' }], ['Kare', { tool: 'ratio', ratio: '1:1' }],
			['Gönderi 4:5', { tool: 'ratio', ratio: '4:5' }], ['Hikâye 9:16', { tool: 'ratio', ratio: '9:16' }]]);
	for (const [name, step] of chips) {
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'chip-btn';
		b.textContent = name;
		b.addEventListener('click', () => {
			const tool = fromBrain(step);
			if (tool) submit(null, { ...tool, text: name + ' → ' + tool.label });
		});
		list.appendChild(b);
	}
	foldGroup(list);
}

/** The brain's answer: what it says, the steps it planned, its question with choices. */
function showPlan(el, answer, steps, asked = '') {
	el.className = 'msg bot';
	el.removeAttribute('aria-label');
	el.textContent = '';
	const question = answer.question;
	if (answer.reply && !(question && answer.reply.trim() === question.text.trim())) {
		const p = document.createElement('p');
		p.textContent = answer.reply;
		el.appendChild(p);
	}
	if (steps.length) {
		const list = document.createElement('ol');
		list.className = 'plan';
		for (const { tool } of steps) {
			const li = document.createElement('li');
			li.textContent = tool ? tool.label : 'Bu adımı yapamıyorum (uygulamada yok)';
			list.appendChild(li);
		}
		el.appendChild(list);
	}
	if (question) {
		const p = document.createElement('p');
		p.textContent = question.text;
		el.appendChild(p);
		const actions = document.createElement('div');
		actions.className = 'actions';
		for (const option of question.options || []) {
			const b = document.createElement('button');
			b.type = 'button';
			b.textContent = option;
			b.addEventListener('click', () => {
				if (busy) return;
				prompt.value = option;
				submit();
			});
			actions.appendChild(b);
		}
		el.appendChild(actions);
		if (actions.firstChild) setTimeout(() => actions.firstChild.focus(), 0);
	}
	for (const found of answer.searches || []) {
		const p = document.createElement('p');
		p.className = 'note searched';
		p.textContent = 'Web\'de arandı: “' + found.query + '”' + ((found.sources || []).length
			? ' · Kaynaklar (Google\'da indekslenmiş herkese açık bağlantılar): ' : '');
		(found.sources || []).forEach((source, i) => {
			const a = document.createElement('a');
			a.href = source.uri;
			a.target = '_blank';
			a.rel = 'noopener noreferrer';
			a.textContent = source.title;
			if (i) p.append(', ');
			p.appendChild(a);
			const pick = document.createElement('button');
			pick.type = 'button';
			pick.className = 'ref-pick';
			pick.textContent = 'Referans al';
			pick.setAttribute('aria-label', 'Referans al: ' + source.title);
			pick.addEventListener('click', () => pickReference(source, found));
			p.append(' ', pick);
		});
		el.appendChild(p);
	}
	for (const t of answer.made || []) {
		const p = document.createElement('p');
		p.className = 'note';
		p.textContent = 'Kendine yeni bir ' + (t.kind === 'python' ? 'Python aracı yazdı (kafeste çalışır)' : 'araç yaptı') + ': “' + t.name + '”. Kaydedilmedi; yalnızca bu oturumda kullanılır.';
		el.appendChild(p);
		offerTool(el, t);
	}
	if (answer.request) showRequest(el, answer.request, asked);
	if (!el.childNodes.length) el.textContent = 'Bunu anlayamadım; başka türlü yazar mısın?';
	const note = document.createElement('p');
	note.className = 'note';
	note.textContent = 'Beyin (Gemini) planladı; fotoğraf gönderilmedi.';
	el.appendChild(note);
	scrollDown();
}

/** The reference recipe (referenceRecipe) above "Uygula": where it comes from, what the plan
 * takes from it and what of the user stays. */
function recipeCard(el, recipe) {
	const card = document.createElement('div');
	card.className = 'ref-recipe';
	card.setAttribute('role', 'group');
	card.setAttribute('aria-label', 'Referans tarifi');
	const h = document.createElement('p');
	h.className = 'ref-recipe-title';
	h.textContent = 'Referans tarifi';
	const list = document.createElement('ul');
	for (const line of recipeLines(recipe)) {
		const li = document.createElement('li');
		li.textContent = line;
		list.appendChild(li);
	}
	card.append(h, list);
	el.appendChild(card);
}

/** "Uygula" / "Vazgeç" under a plan of several steps: true when the user runs it. */
function approved(el) {
	return new Promise((resolve) => {
		const actions = document.createElement('div');
		actions.className = 'actions';
		actions.setAttribute('role', 'group');
		actions.setAttribute('aria-label', 'Planı uygula ya da vazgeç');
		const go = document.createElement('button');
		go.type = 'button';
		go.textContent = 'Uygula';
		const no = document.createElement('button');
		no.type = 'button';
		no.textContent = 'Vazgeç';
		const done = (ok) => {
			if (ok && busy) { say('Şu an başka bir iş sürüyor; bitince “Uygula”ya yeniden bas.'); return; }
			go.disabled = true;
			no.disabled = true;
			const p = document.createElement('p');
			p.className = 'note';
			p.setAttribute('role', 'status');
			p.textContent = ok ? 'Plan uygulanıyor.' : 'Plan uygulanmadı, fotoğraf değişmedi.';
			el.appendChild(p);
			prompt.focus();
			resolve(ok);
		};
		go.addEventListener('click', () => done(true));
		no.addEventListener('click', () => done(false));
		actions.append(go, no);
		el.appendChild(actions);
		scrollDown();
		setTimeout(() => go.focus(), 0);
	});
}

/** The photo a plan started from (combine "start"). */
let planStart = null;

/** The steps one after another, each on the last result; stops at the first that fails. A
 * recipe step is replaced by the recipe's own steps. */
async function runPlan(planned) {
	if (planRunning) { say('Önceki isteğin adımları sürüyor; bitince yeniden dene.'); return false; }
	planRunning = true;
	try {
		return await runSteps(planned);
	} finally {
		planRunning = false;
		planStep = false;
	}
}

async function runSteps(planned) {
	const steps = [];
	for (const s of planned) {
		const recipe = s.tool && s.tool.tool === 'recipe' ? recipeList.find((r) => r.name.toLocaleLowerCase('tr') === s.tool.name.toLocaleLowerCase('tr')) : null;
		if (s.tool && s.tool.tool === 'recipe' && !recipe) { say('“' + s.tool.name + '” adında bir tarif yok.'); return false; }
		if (recipe) steps.push(...recipe.steps.map((step) => ({ step, tool: fromBrain(step) })));
		else steps.push(s);
	}
	planStart = current;
	const n = steps.length;
	for (let i = 0; i < n; i++) {
		const { tool } = steps[i];
		if (!tool) continue;
		const text = (n > 1 ? 'Adım ' + (i + 1) + '/' + n + ': ' : '') + tool.label
			+ (tool.tool === 'caption' ? ' “' + tool.caption.replace(/^ \| /, '') + '”' : '');
		if (tool.tool === 'undo') { undo(); continue; }
		if (tool.tool !== 'create' && !current) { say('“' + tool.label + '” için önce + ile bir fotoğraf ekle.'); return false; }
		let ok;
		if (tool.tool === 'swap') {
			const look = LOOKS.find((l) => l.area === 'swap' && l.mode === tool.mode);
			if (tool.both || (tool.from && !facePhoto)) {
				const other = { left: 'right', right: 'left' }[tool.from] || null;
				planStep = true;
				ok = await submit({
					...look, face: null, samePhoto: true, everyone: false, both: tool.both, person: tool.to || other, sourcePerson: tool.from,
					edit_prompt: tool.edit_prompt, unused_prompt: tool.unused_prompt, keep_hair: tool.keep_hair,
				});
			} else if (facePhoto) {
				planStep = true;
				ok = await submit({ ...look, face: facePhoto, everyone: tool.everyone, person: tool.to, edit_prompt: tool.edit_prompt, unused_prompt: tool.unused_prompt, keep_hair: tool.keep_hair });
			} else {
				faceTarget = tool.to;
				faceWords = { edit_prompt: tool.edit_prompt, unused_prompt: tool.unused_prompt, keep_hair: tool.keep_hair };
				askForFace(tool.everyone, tool.mode);
				if (i < n - 1) say('Yüz fotoğrafını seçince yüz değişecek; kalan adımları sonra yeniden iste.');
				return false;
			}
		} else {
			planStep = true;
			ok = await submit(null, { ...tool, text });
		}
		if (!ok) {
			if (i < n - 1) say('Bu adım olmadığı için kalan adımları yapmadım.');
			return false;
		}
	}
	return true;
}

function autoGrow() {
	prompt.style.height = 'auto';
	prompt.style.height = Math.min(prompt.scrollHeight, 160) + 'px';
}

/** The image file f as a canvas, or null (an error shown) when it is not one. */
async function readPhoto(f) {
	if (!f.type.startsWith('image/')) {
		showError(addMessage('bot', () => {}), 'Bu bir görsel dosyası değil.');
		return null;
	}
	const url = URL.createObjectURL(f);
	try {
		const img = await loadImage(url);
		return toCanvas(img, img.naturalWidth, img.naturalHeight);
	} catch (e) {
		showError(addMessage('bot', () => {}), e.message);
		return null;
	} finally {
		URL.revokeObjectURL(url);
	}
}

/** Photos added beside the ones there (chosen together, or pasted one after another): the
 * first one is edited, the next is the face for a face swap, the rest wait in the tray. At
 * most MAX_PHOTOS in all; past that the user is told. */
async function attachAll(files) {
	const list = Array.from(files || []).filter(Boolean);
	if (!list.length) return;
	const room = MAX_PHOTOS - photos.length;
	if (list.length > room) {
		showError(addMessage('bot', () => {}), room > 0
			? 'En fazla ' + MAX_PHOTOS + ' fotoğraf eklenebilir; ilk ' + room + ' tanesi eklendi.'
			: 'En fazla ' + MAX_PHOTOS + ' fotoğraf eklenebilir. Yenisini eklemek için birini × ile kaldır.');
	}
	for (const f of list.slice(0, Math.max(0, room))) {
		const canvas = await readPhoto(f);
		if (!canvas) continue;
		if (!current) setCurrent(canvas, 'Bu fotoğraf düzenlenecek');
		else {
			photos.push(canvas);
			if (!facePhoto) setFacePhoto(canvas);
			else renderTray();
		}
	}
	prompt.focus();
}

async function attach(f) {
	if (f) await attachAll([f]);
}

/** The photos that are neither edited nor the face, each with buttons to make it so. */
function renderTray() {
	const tray = $('photo-tray');
	tray.textContent = '';
	const others = photos.filter((p) => p !== current && p !== facePhoto);
	tray.hidden = !others.length;
	for (const canvas of others) {
		const n = photos.indexOf(canvas) + 1;
		const item = document.createElement('span');
		item.className = 'tray-photo';
		const img = document.createElement('img');
		img.src = canvas.toDataURL('image/png');
		img.alt = n + '. fotoğraf';
		const edit = document.createElement('button');
		edit.type = 'button';
		edit.className = 'chip-btn';
		edit.textContent = 'Düzenle';
		edit.setAttribute('aria-label', 'Düzenle: ' + n + '. fotoğraf');
		edit.addEventListener('click', () => { setCurrent(canvas, 'Bu fotoğraf düzenlenecek'); prompt.focus(); });
		const face = document.createElement('button');
		face.type = 'button';
		face.className = 'chip-btn';
		face.textContent = 'Yüz yap';
		face.setAttribute('aria-label', 'Yüz yap: ' + n + '. fotoğraf');
		face.addEventListener('click', () => { setFacePhoto(canvas); prompt.focus(); });
		const same = document.createElement('button');
		same.type = 'button';
		same.className = 'chip-btn';
		same.textContent = 'Aynı kişi';
		same.title = 'Gelecek yüzdeki kişinin başka bir fotoğrafı: birkaç fotoğraf benzerliği artırır';
		same.setAttribute('aria-label', 'Aynı kişi: ' + n + '. fotoğraf');
		same.setAttribute('aria-pressed', moreFaces.includes(canvas) ? 'true' : 'false');
		same.hidden = !facePhoto;
		same.addEventListener('click', () => {
			const on = !moreFaces.includes(canvas);
			if (on && moreFaces.length >= MORE_FACES) { say('Aynı kişinin en fazla ' + MORE_FACES + ' fotoğrafı daha eklenebilir.'); return; }
			setMoreFaces(on ? [...moreFaces, canvas] : moreFaces.filter((p) => p !== canvas));
			$('face-more').setAttribute('role', 'status');
			prompt.focus();
		});
		const x = document.createElement('button');
		x.type = 'button';
		x.className = 'chip-x';
		x.textContent = '×';
		x.setAttribute('aria-label', 'Kaldır: ' + n + '. fotoğraf');
		x.addEventListener('click', () => { photos = photos.filter((p) => p !== canvas); setMoreFaces(moreFaces); prompt.focus(); });
		item.append(img, edit, face, same, x);
		tray.appendChild(item);
	}
}

/** The edited photo taken away: the next one is edited instead (all gone with the last). */
function removeCurrent() {
	const rest = photos.filter((p) => p !== current);
	if (!rest.length) { setCurrent(null); return; }
	const next = rest.find((p) => p !== facePhoto) || rest[0];
	photos = rest;
	if (next === facePhoto) setFacePhoto(null);
	current = null;
	setCurrent(next, 'Bu fotoğraf düzenlenecek');
}

form.addEventListener('submit', (e) => { e.preventDefault(); submit(); });
prompt.addEventListener('keydown', (e) => {
	if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
		e.preventDefault();
		submit();
	}
});
prompt.addEventListener('input', autoGrow);
/* "+": with no photo it picks one; with a photo it opens the menu of what can be done
 * (looks, effects, recipes, characters) and "+ Fotoğraf ekle". */
const plusMenu = $('plus-menu');
/* On a wide window the same menu stays open as a side panel, so it is moved (with its
 * listeners) into the page's side column; on a narrow one it goes back above the composer. */
const docked = window.matchMedia('(min-width: 1100px)');
const menuHome = plusMenu.nextElementSibling;
function dock() {
	const add = $('add');
	if (docked.matches) {
		$('side').append(plusMenu);
		plusMenu.hidden = false;
		add.removeAttribute('aria-expanded');
		add.removeAttribute('aria-controls');
		add.setAttribute('aria-label', 'Fotoğraf ekle');
	} else {
		menuHome.before(plusMenu);
		plusMenu.hidden = true;
		add.setAttribute('aria-controls', 'plus-menu');
		add.setAttribute('aria-expanded', 'false');
		add.setAttribute('aria-label', 'Fotoğraf ekle ve modlar');
	}
	document.body.classList.toggle('docked', docked.matches);
}
docked.addEventListener('change', dock);
dock();
function openMenu(open) {
	if (docked.matches) return; // the side panel is always open
	plusMenu.hidden = !open;
	$('add').setAttribute('aria-expanded', open ? 'true' : 'false');
}
$('add').addEventListener('click', () => {
	// With no photo the picker opens at once, unless there are saved tests to pick from.
	// With the side panel showing, "+" only picks photos.
	if (docked.matches || captionMode || (!current && !tests.length)) { openMenu(false); file.click(); return; }
	openMenu(plusMenu.hidden);
	if (!plusMenu.hidden) (current ? $('menu-add') : $('test-list').querySelector('button') || $('menu-add')).focus();
});
$('menu-add').addEventListener('click', () => { openMenu(false); file.click(); });
// A choice closes the menu (not deleting one, nor adding a mode: its dialog returns here).
plusMenu.addEventListener('click', (e) => {
	const b = e.target.closest('button');
	if (b && b.classList.contains('chip-btn') && b.id !== 'mode-new' && b.id !== 'menu-add' && !b.classList.contains('more-btn')) { openMenu(false); prompt.focus(); }
});
plusMenu.addEventListener('keydown', (e) => {
	if (e.key === 'Escape') { e.preventDefault(); openMenu(false); $('add').focus(); }
});
plusMenu.addEventListener('focusout', (e) => {
	if (e.relatedTarget && !plusMenu.contains(e.relatedTarget) && e.relatedTarget !== $('add') && !e.relatedTarget.closest('dialog')) openMenu(false);
});
document.addEventListener('pointerdown', (e) => {
	if (!plusMenu.hidden && !plusMenu.contains(e.target) && !$('add').contains(e.target) && !e.target.closest('dialog')) openMenu(false);
});
file.addEventListener('change', async () => {
	const files = Array.from(file.files);
	file.value = '';
	// Several at once: the first is edited, the second is the face for a face swap.
	await attachAll(files);
});
$('attachment-clear').addEventListener('click', () => { removeCurrent(); prompt.focus(); });
$('caption-toggle').addEventListener('click', () => {
	setCaptionMode(!captionMode);
	if (captionMode && !current) file.click();
	prompt.focus();
});
$('mode-clear').addEventListener('click', () => { setCaptionMode(false); prompt.focus(); });
document.addEventListener('paste', (e) => {
	// Pasted one after another, photos are added beside the ones there (see attachAll).
	const items = Array.from(e.clipboardData ? e.clipboardData.items : []).filter((i) => i.type.startsWith('image/'));
	if (items.length) { e.preventDefault(); attachAll(items.map((i) => i.getAsFile())); }
});
/** The first-use guide (guide.js): a step at a time; seen once it is closed in any way. */
let guideStep = 0;
function showGuideStep(step) {
	guideStep = step;
	$('guide-count').textContent = 'Adım ' + (step + 1) + ' / ' + STEPS.length;
	$('guide-title').textContent = STEPS[step].title;
	$('guide-text').textContent = STEPS[step].text;
	$('guide-back').disabled = step === 0;
	$('guide-next').textContent = step === STEPS.length - 1 ? 'Başla' : 'İleri';
}
function openGuide() {
	showGuideStep(0);
	$('guide-dialog').showModal();
	$('guide-next').focus();
}
$('guide-next').addEventListener('click', () => {
	if (guideStep === STEPS.length - 1) { $('guide-dialog').close(); return; }
	showGuideStep(stepAfter(guideStep, 1));
	$('guide-next').focus();
});
$('guide-back').addEventListener('click', () => {
	showGuideStep(stepAfter(guideStep, -1));
	($('guide-back').disabled ? $('guide-next') : $('guide-back')).focus();
});
$('guide-skip').addEventListener('click', () => $('guide-dialog').close());
$('guide-dialog').addEventListener('close', () => {
	try { localStorage.setItem(GUIDE_KEY, '1'); } catch (e) { /* shown again next time */ }
	prompt.focus();
});
$('guide-open').addEventListener('click', openGuide);
try { if (!localStorage.getItem(GUIDE_KEY)) openGuide(); } catch (e) { /* no storage: not shown on its own */ }

for (const b of document.querySelectorAll('.suggestion')) {
	b.addEventListener('click', () => {
		const action = b.dataset.action;
		if (action === 'generate') { setCaptionMode(false); setCurrent(null); }
		if (action === 'photo') { setCaptionMode(false); file.click(); }
		if (action === 'caption') { setCaptionMode(true); if (!current) file.click(); }
		prompt.focus();
	});
}
$('settings').addEventListener('click', () => {
	const url = window.prompt('Yapay zekâ backend adresi:', backendUrl());
	if (url === null) return;
	const v = url.trim();
	if (v !== '' && !/^https?:\/\//.test(v)) { window.alert('Adres http:// veya https:// ile başlamalı.'); return; }
	try {
		if (v === '') localStorage.removeItem(BACKEND_KEY);
		else localStorage.setItem(BACKEND_KEY, v);
	} catch (e) {
		window.alert('Ayar bu tarayıcıda kaydedilemedi.');
	}
});
updatePlaceholder();

/** What each speed does, said when it is chosen. */
const SPEED_NOTES = {
	superfast: 'Hız: Süper hızlı. 384 pikselde, yarı adımla çizer, sonra büyütme modeli eksik pikselleri tamamlar (oyunlardaki çözünürlük büyütme gibi). En hızlısı ve en az bellek isteyeni; yüzün küçük ayrıntıları daha kaba olabilir.',
	fast: 'Hız: Hızlı. Daha az adım (yaklaşık %40 daha kısa), daha küçük çizim; son rötuş ve çizgileri koruma kapalı. Sonuç biraz daha kaba olabilir.',
	balanced: 'Hız: Dengeli. 20 adım, son rötuş ve çizgileri koruma açık (önerilen). Yüz değiştirme bu ayarda Hızlı çizilir: ölçülünce yaklaşık 2,5 kat hızlıydı ve kişiye aynı benziyordu; yüzü de özenli çizdirmek için Kaliteli\'yi seç.',
	quality: 'Hız: Kaliteli. %50 daha fazla adım: daha özenli ama daha yavaş. Çizim boyutu ekran kartının kaldırabildiği kadar kalır (4 GB kartta 640 piksel).',
};

/** The speed setting, shown when the AI runs on this computer. */
async function showSpeed() {
	const select = $('speed');
	try {
		const r = await fetch(backendUrl() + '/api/speed');
		if (!r.ok) return;  // an older backend: no setting
		select.value = (await r.json()).speed;
	} catch (e) {
		return;
	}
	$('speed-box').hidden = false;
}

$('speed').addEventListener('change', async () => {
	const select = $('speed');
	const body = new FormData();
	body.append('speed', select.value);
	try {
		const r = await fetch(backendUrl() + '/api/speed', { method: 'POST', body });
		if (!r.ok) throw new Error('HTTP ' + r.status);
		select.value = (await r.json()).speed;
		say(SPEED_NOTES[select.value]);
	} catch (e) {
		showError(addMessage('bot', () => {}), 'Hız ayarı kaydedilemedi: ' + e.message);
	}
});

/** On start: tell the user if the AI part cannot work yet, instead of failing on the first message. */
const healthChecked = (async () => {
	let j = null;
	try {
		const r = await fetch(backendUrl() + '/api/health');
		j = await r.json();
	} catch (e) {
		j = null;
	}
	localAI = !!(j && j.provider === 'local');
	if (localAI) { showSpeed(); showTuning(); }
	if (localAI && j.page_file_gb !== null && j.page_file_gb !== undefined && j.ram_gb && j.ram_gb < 16 && j.page_file_gb < 16) pageFileNote(j.page_file_gb);
	// Older backends have no "ready"; for them a key means ready.
	if (j && (j.ready === undefined ? j.key_configured : j.ready)) return;
	const el = addMessage('bot', () => {});
	let text;
	if (!j) text = 'Yapay zekâ sunucusuna ulaşılamadı (' + backendUrl() + '). Meme yazısı (Aa) yine çalışır.';
	else if (localAI) text = 'Bilgisayarındaki yapay zekâ henüz kurulu değil. Aşağıdaki düğmeyle kurabilirsin. Meme yazısı (Aa) kurulumsuz da çalışır.';
	else text = 'Yapay zekâ henüz hazır değil. Bilgisayarında çalıştırmak için aşağıdaki düğmeye bas (anahtar ve ücret gerekmez). Meme yazısı (Aa) yine çalışır.';
	// A state, not a failure: a quiet card with the one step to take, not red text.
	el.className = 'msg bot notice';
	el.setAttribute('role', 'status');
	const line = document.createElement('p');
	line.textContent = text;
	el.appendChild(line);
	if (j) setupButton(el);
	empty.hidden = false;
})();

/** A button that installs the AI on this computer (backend /api/local-setup) and reports when it is ready. */
function setupButton(el) {
	const actions = document.createElement('div');
	actions.className = 'actions';
	const button = document.createElement('button');
	button.type = 'button';
	button.textContent = 'Yapay zekâyı bilgisayarıma kur';
	button.className = 'primary';
	const status = document.createElement('p');
	status.className = 'note';
	status.setAttribute('role', 'status');
	button.addEventListener('click', () => startLocalSetup(el, button, status));
	actions.appendChild(button);
	el.appendChild(actions);
	el.appendChild(status);
	scrollDown();
}

async function startLocalSetup(el, button, status) {
	if (!window.confirm('Yapay zekâ bu bilgisayara kurulacak: yaklaşık 15-20 GB indirilir, internet hızına göre uzun sürebilir. Başlatılsın mı?')) return;
	button.disabled = true;
	let r = null;
	try {
		r = await fetch(backendUrl() + '/api/local-setup', { method: 'POST' });
	} catch (e) {
		r = null;
	}
	if (!r || !r.ok) {
		let why = r ? 'HTTP ' + r.status : 'sunucuya ulaşılamadı';
		try { const j = r && await r.json(); if (j && j.detail) why = j.detail; } catch (e) { /* keep the status */ }
		status.textContent = r && r.status === 404
			? 'Bu sürümde kurulum düğmesi çalışmıyor: klasördeki Yerel-Yapay-Zeka-Kur dosyasını çalıştır.'
			: 'Kurulum başlatılamadı (' + why + '). Klasördeki Yerel-Yapay-Zeka-Kur-Windows dosyasına çift tıklayarak kurabilirsin.';
		button.disabled = false;
		return;
	}
	status.textContent = 'Kurulum başladı. Açılan siyah pencerede ilerlemeyi görebilirsin; o pencereyi kapatma. Bitince burada haber vereceğim.';
	scrollDown();
	const tick = async () => {
		let health = null;
		let setup = null;
		try { health = await (await fetch(backendUrl() + '/api/health')).json(); } catch (e) { health = null; }
		if (health && health.provider === 'local' && health.ready) {
			localAI = true;
			el.className = 'msg bot';
			el.textContent = 'Hazır: yapay zekâ artık bilgisayarında çalışıyor. Ne istediğini yaz.';
			prompt.focus();
			scrollDown();
			return;
		}
		try { setup = await (await fetch(backendUrl() + '/api/local-setup')).json(); } catch (e) { setup = null; }
		if (setup && !setup.running && setup.returncode !== null && setup.returncode !== 0) {
			status.textContent = 'Kurulum tamamlanamadı. Siyah penceredeki son satırların fotoğrafını gönder; düğmeyle yeniden de deneyebilirsin.';
			button.disabled = false;
			return;
		}
		setTimeout(tick, 5000);
	};
	setTimeout(tick, 5000);
}

/* Painting the area to change. Only that area is redrawn by the AI (backend: a mask whose
 * transparent pixels mark it), so a face or the room around stays as it was. */
const painter = $('painter');
const paintCanvas = $('painter-canvas');
const PAINT = 'rgba(255, 59, 48, 1)';
/** Strokes being drawn in the open dialog (kept apart until "Tamam"). */
let draft = null;
let erasing = false;
/** Painting what to keep from this photo (the one before a face swap), not what to change. */
let keeping = null;
const PAINTER_TEXT = {
	change: ['Değişecek yeri boya', 'Sadece boyadığın yer değişir; yüz ve arka plan olduğu gibi kalır. Sonra boyadığın yere ne gelmesini istediğini yaz (ör. <q>kaslı kollar</q>).'],
	keep: ['Önündekini koru', 'Yüzün önünde olup kaybolan şeyi (el, bardak, mikrofon) boya; boyadığın yer yüz değişmeden önceki hâline döner.'],
};

function hasPaint(canvas) {
	const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
	for (let i = 3; i < data.length; i += 4) if (data[i] !== 0) return true;
	return false;
}

function setPaintMask(mask) {
	paintMask = mask;
	const open = $('paint-open');
	open.dataset.painted = mask ? 'true' : 'false';
	$('paint-open-label').textContent = mask ? 'Boyanan yeri düzenle' : 'Değişecek yeri boya';
	if (current) $('attachment-label').textContent = mask ? 'Sadece boyanan yer değişecek' : $('attachment-label').textContent.replace('Sadece boyanan yer değişecek', 'Bu fotoğraf düzenlenecek');
	updatePlaceholder();
}

/** `after` with `before` put back where `mask` is painted, its edge softened a little. */
export function keptFrom(before, after, mask) {
	const out = document.createElement('canvas');
	out.width = after.width;
	out.height = after.height;
	const soft = document.createElement('canvas');
	soft.width = after.width;
	soft.height = after.height;
	const s = soft.getContext('2d');
	s.filter = `blur(${Math.max(1, Math.round(Math.min(after.width, after.height) / 400))}px)`;
	s.drawImage(mask, 0, 0);
	s.filter = 'none';
	s.globalCompositeOperation = 'source-in';
	s.drawImage(before, 0, 0, after.width, after.height);
	const ctx = out.getContext('2d');
	ctx.drawImage(after, 0, 0);
	ctx.drawImage(soft, 0, 0);
	return out;
}

/** Opaque everywhere except the painted pixels, which are transparent (= change here). */
export function maskForBackend(mask) {
	const out = document.createElement('canvas');
	out.width = mask.width;
	out.height = mask.height;
	const ctx = out.getContext('2d');
	ctx.fillStyle = '#000';
	ctx.fillRect(0, 0, out.width, out.height);
	ctx.globalCompositeOperation = 'destination-out';
	ctx.drawImage(mask, 0, 0);
	return out;
}

/** The photo with the painted area shown in red, for the chat history. */
function withPaint(photo, mask) {
	const out = document.createElement('canvas');
	out.width = photo.width;
	out.height = photo.height;
	const ctx = out.getContext('2d');
	ctx.drawImage(photo, 0, 0);
	ctx.globalAlpha = 0.5;
	ctx.drawImage(mask, 0, 0);
	return out;
}

function redrawPainter() {
	const ctx = paintCanvas.getContext('2d');
	ctx.globalAlpha = 1;
	ctx.drawImage(current, 0, 0);
	ctx.globalAlpha = 0.5;
	ctx.drawImage(draft, 0, 0);
	ctx.globalAlpha = 1;
}

/** keep: the photo before a face swap; what is painted comes back from it. */
function openPainter(keep = null) {
	if (!current) return;
	keeping = keep instanceof HTMLCanvasElement ? keep : null;
	const [title, help] = PAINTER_TEXT[keeping ? 'keep' : 'change'];
	$('painter-title').textContent = title;
	$('painter-help').innerHTML = help;
	paintCanvas.width = current.width;
	paintCanvas.height = current.height;
	draft = document.createElement('canvas');
	draft.width = current.width;
	draft.height = current.height;
	if (paintMask && !keeping) draft.getContext('2d').drawImage(paintMask, 0, 0);
	setErasing(false);
	redrawPainter();
	painter.showModal();
	$('painter-size').focus();
}

function setErasing(on) {
	erasing = on;
	$('painter-erase').setAttribute('aria-pressed', on ? 'true' : 'false');
	$('painter-status').textContent = on ? 'Silgi açık' : 'Fırça açık';
}

function closePainter(keep) {
	if (keep && keeping) {
		const out = hasPaint(draft) ? keptFrom(keeping, current, draft) : null;
		draft = null;
		keeping = null;
		painter.close();
		prompt.focus();
		if (out) addMessage('bot', (el) => showResult(el, out, 'Yüzün önündeki korundu'));
		return;
	}
	if (keep) {
		const painted = hasPaint(draft);
		setPaintMask(painted ? draft : null);
		$('painter-status').textContent = '';
	}
	keeping = null;
	draft = null;
	painter.close();
	prompt.focus();
}

let last = null;
function pointAt(e) {
	const r = paintCanvas.getBoundingClientRect();
	return { x: (e.clientX - r.left) * (paintCanvas.width / r.width), y: (e.clientY - r.top) * (paintCanvas.height / r.height), scale: paintCanvas.width / r.width };
}
function stroke(from, to) {
	const ctx = draft.getContext('2d');
	ctx.globalCompositeOperation = erasing ? 'destination-out' : 'source-over';
	ctx.strokeStyle = PAINT;
	ctx.fillStyle = PAINT;
	ctx.lineCap = 'round';
	ctx.lineJoin = 'round';
	ctx.lineWidth = Number($('painter-size').value) * to.scale;
	ctx.beginPath();
	ctx.moveTo(from.x, from.y);
	ctx.lineTo(to.x + 0.01, to.y);
	ctx.stroke();
	ctx.globalCompositeOperation = 'source-over';
	redrawPainter();
}
paintCanvas.addEventListener('pointerdown', (e) => {
	if (!draft) return;
	paintCanvas.setPointerCapture(e.pointerId);
	last = pointAt(e);
	stroke(last, last);
});
paintCanvas.addEventListener('pointermove', (e) => {
	if (!last || !draft) return;
	const p = pointAt(e);
	stroke(last, p);
	last = p;
});
for (const ev of ['pointerup', 'pointercancel']) paintCanvas.addEventListener(ev, () => { last = null; });

$('paint-open').addEventListener('click', () => openPainter());
$('painter-erase').addEventListener('click', () => setErasing(!erasing));
$('painter-clear').addEventListener('click', () => {
	draft.getContext('2d').clearRect(0, 0, draft.width, draft.height);
	redrawPainter();
	$('painter-status').textContent = 'Boya silindi';
});
$('painter-cancel').addEventListener('click', () => closePainter(false));
$('painter-done').addEventListener('click', () => closePainter(true));
painter.addEventListener('cancel', (e) => { e.preventDefault(); closePainter(false); });

/* Character modes: the person in the photo becomes a wizard, a superhero, ... while their
 * face is kept exactly (the backend finds it; everything else is repainted). A mode the
 * app lacks can be added by the user and is kept in this browser. */
const MODES_KEY = 'meme_modes';
const CHARACTER_STRENGTH = 0.92;
const BUILTIN_MODES = [
	{ name: 'Büyücü', prompt: 'a person dressed as a powerful wizard, long dark blue robe with silver stars, pointed wizard hat, holding a glowing magic staff, magical sparks in the air, ancient castle library background, epic fantasy lighting, highly detailed' },
	{ name: 'Süper kahraman', prompt: 'a person as a superhero, sleek armored suit with a glowing emblem on the chest, flowing red cape, heroic pose, city skyline at sunset behind, cinematic lighting, highly detailed' },
	{ name: 'Mogger King', prompt: 'a person as the mogger king, extremely muscular and broad shouldered, golden crown, red royal cape with white fur, sitting on a golden throne, confident dominant stare, dramatic dark lighting, epic, highly detailed' },
	{ name: 'Şövalye', prompt: 'a person as a medieval knight in shining silver plate armor, holding a sword, castle courtyard background, dramatic lighting, highly detailed' },
	{ name: 'Viking', prompt: 'a person as a viking warrior, fur cloak, leather armor, holding an axe, snowy fjord and longship behind, dramatic lighting, highly detailed' },
	{ name: 'Astronot', prompt: 'a person as an astronaut in a white space suit without helmet, standing on the moon, the earth in the black sky, highly detailed' },
];

function lower(text) {
	try { return text.toLocaleLowerCase('tr'); } catch (e) { return text.toLowerCase(); }
}

function ownModes() {
	try {
		const list = JSON.parse(localStorage.getItem(MODES_KEY) || '[]');
		return Array.isArray(list) ? list.filter((m) => m && typeof m.name === 'string' && typeof m.prompt === 'string') : [];
	} catch (e) {
		return [];
	}
}

function saveOwnModes(list) {
	try {
		localStorage.setItem(MODES_KEY, JSON.stringify(list));
		return true;
	} catch (e) {
		return false;
	}
}

function allModes() {
	const own = ownModes();
	const names = new Set(own.map((m) => lower(m.name)));
	return own.map((m) => ({ ...m, own: true })).concat(BUILTIN_MODES.filter((m) => !names.has(lower(m.name))));
}

/* Looks: change the body or the face and keep the rest (strength below 1 keeps the colours
 * and roughly the pose). 'muscles' repaints the bare skin and the outline only, so the
 * t-shirt keeps its print and nothing is invented on it. */
const LOOKS = [
	{ name: 'Kaslı yap', area: 'muscles', strength: 0.8, chest: 0.55, prompt: 'photo of a very muscular person, big muscular arms, huge biceps, broad shoulders, smooth clean skin, same t-shirt, photorealistic, natural lighting, sharp focus' },
	{ name: 'Hafif fit', area: 'muscles', strength: 0.6, chest: 0.4, prompt: 'photo of a fit athletic toned body, defined arms, photorealistic, natural lighting, sharp focus' },
	{ name: 'Doğal yap', area: 'muscles', strength: 0.35, prompt: 'high quality photo, natural skin texture, correct anatomy, natural proportions, photorealistic, natural lighting, sharp focus' },
	{ name: 'Netleştir', area: 'sharpen', prompt: '' },
	{ name: 'Yüzü uyarla', area: 'swap', mode: 'swap', prompt: '' },
	// The photo's own hair stays, only the face is the person's ("saçım kalsın").
	{ name: 'Yüzü uyarla, saç kalsın', area: 'swap', mode: 'swap', keep_hair: true, prompt: '' },
	{ name: 'Yüzü olduğu gibi koy', area: 'swap', mode: 'paste', prompt: '' },
	{ name: 'Kafayı değiştir', area: 'swap', mode: 'head', prompt: '' },
	{ name: 'Yakışıklı', area: 'face', strength: 0.3, prompt: 'handsome face, sharp jawline, clear skin, photorealistic, natural lighting' },
	// A new expression, the person kept (backend /api/expression; more by typing: "korkmuş yap").
	{ name: 'Uykulu', area: 'expression', expression: 'sleepy', prompt: '' },
	{ name: 'Şaşkın', area: 'expression', expression: 'surprised', prompt: '' },
	{ name: 'Sinirli', area: 'expression', expression: 'angry', prompt: '' },
	{ name: 'Gülen', area: 'expression', expression: 'happy', prompt: '' },
];

/** The body: the person (from the backend's mask) below the chin, never the face. */
export function bodyArea(person, face) {
	const m = document.createElement('canvas');
	m.width = person.width;
	m.height = person.height;
	const ctx = m.getContext('2d');
	ctx.drawImage(person, 0, 0);
	ctx.clearRect(0, 0, m.width, Math.max(0, face.y + face.h * 0.9));
	ctx.globalCompositeOperation = 'destination-out';
	ctx.beginPath();
	ctx.ellipse(face.x + face.w / 2, face.y + face.h / 2, face.w * 0.58, face.h * 0.56, 0, 0, Math.PI * 2);
	ctx.fill();
	ctx.globalCompositeOperation = 'source-over';
	return m;
}

/** grow: room left around the person, as a share of the face's width (more for bigger arms).
 * area: true or 'muscles' (skin and outline, the clothes keep their print), 'chest' (the
 * clothes over the chest), else the whole person. */
async function findPerson(canvas, grow = null, area = false) {
	const body = new FormData();
	body.append('image', await new Promise((res) => canvas.toBlob(res, 'image/png')), 'image.png');
	if (grow !== null) body.append('grow', String(grow));
	if (area === true || area === 'muscles') body.append('muscles', 'true');
	if (area === 'chest') body.append('area', 'chest');
	let r;
	try {
		r = await fetch(backendUrl() + '/api/person', { method: 'POST', body });
	} catch (e) {
		throw new Error('Yapay zekâ sunucusuna ulaşılamadı. Uygulama kapalı olabilir: masaüstündeki simgeden yeniden aç.');
	}
	let j = null;
	try { j = await r.json(); } catch (e) { j = null; }
	if (r.status === 404) throw new Error('Bu sürümde kişi bulma yok: uygulamayı kapatıp yeni sürümü kur.');
	if (!r.ok) throw new Error('Kişi bulunamadı: ' + (j && j.detail ? j.detail : 'HTTP ' + r.status));
	return { faces: j.faces || [], person: await loadImage('data:image/png;base64,' + j.person), sleeves: !!j.sleeves };
}

/** The hair: the person above the middle of the face, but not the face. */
export function hairArea(person, face) {
	const m = document.createElement('canvas');
	m.width = person.width;
	m.height = person.height;
	const ctx = m.getContext('2d');
	ctx.drawImage(person, 0, 0);
	ctx.clearRect(0, face.y + face.h * 0.45, m.width, m.height);
	ctx.globalCompositeOperation = 'destination-out';
	ctx.beginPath();
	ctx.ellipse(face.x + face.w / 2, face.y + face.h / 2, face.w * 0.5, face.h * 0.5, 0, 0, Math.PI * 2);
	ctx.fill();
	ctx.globalCompositeOperation = 'source-over';
	return m;
}

/** Everything but the person. */
const PERSON_MARGIN = 0.15; // of the face's width

export function backgroundArea(person) {
	const m = document.createElement('canvas');
	m.width = person.width;
	m.height = person.height;
	const ctx = m.getContext('2d');
	ctx.fillStyle = PAINT;
	ctx.fillRect(0, 0, m.width, m.height);
	ctx.globalCompositeOperation = 'destination-out';
	ctx.drawImage(person, 0, 0);
	ctx.globalCompositeOperation = 'source-over';
	return m;
}

/** A request the router chose a tool for: the area comes from the face and person finders. */
/** A fixed look, a frame, a shape, or this photo put together with an earlier one (backend
 * /api/effect, no AI): tool from route() or fromBrain(). */
async function effectRequest(tool) {
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	const body = new FormData();
	body.append('image', await new Promise((res) => current.toBlob(res, 'image/png')), 'image.png');
	if (tool.tool === 'effect') {
		body.append('effect', tool.effect);
		body.append('strength', String(tool.strength || 6));
	} else if (tool.tool === 'combine') {
		// "start": the photo before the plan's first step; "previous": the one before the last change.
		const other = tool.with === 'start' && planStart && planStart !== current ? planStart : history[history.length - 1];
		if (!other) throw new Error('Yanına konacak önceki bir hâli yok: önce bir değişiklik yap.');
		body.append('effect', tool.kind);
		body.append('other', await new Promise((res) => other.toBlob(res, 'image/png')), 'other.png');
		body.append('other_first', tool.first === 'with' ? 'true' : 'false');
		body.append('labels', JSON.stringify(tool.labels || []));
	} else if (tool.tool === 'border') {
		body.append('effect', 'border');
		body.append('strength', String(tool.size || 5));
		body.append('colour', tool.colour || 'white');
	} else {
		body.append('effect', 'ratio');
		body.append('ratio', tool.ratio);
	}
	return callBackend('/api/effect', { method: 'POST', body });
}

async function toolRequest(tool) {
	if (['effect', 'combine', 'border', 'ratio'].includes(tool.tool)) return effectRequest(tool);
	const noFace = 'Fotoğrafta yüz bulamadım. “Değişecek yeri boya” ile değişecek yeri boyayıp aynı isteği yeniden yaz.';
	if (tool.tool === 'use_tool') return useToolRequest(tool);
	if (tool.tool === 'sharpen') return sharpenRequest();
	if (tool.tool === 'hairfix') return hairFixRequest();
	if (tool.tool === 'erase') return eraseRequest(tool);
	if (tool.tool === 'expression') return expressionRequest(tool);
	let area;
	let found = null;
	if (tool.area === 'background') {
		// The person with a margin around them: the person finder's outline is rough, and a
		// background change must not take a hand, the phone or hair with it.
		const found = await findPerson(current, PERSON_MARGIN);
		area = backgroundArea(found.person);
	} else if (tool.area === 'face') {
		const faces = await findFaces(current);
		if (!faces.length) throw new Error(noFace);
		area = lookArea(current.width, current.height, placed(faces, tool.who), 'face');
	} else {
		found = await findPerson(current, null, tool.area === 'muscles');
		if (!found.faces.length) throw new Error(noFace);
		const face = placed(found.faces, tool.who);
		area = tool.area === 'hair' ? hairArea(found.person, face) : bodyArea(found.person, face);
		if (tool.who) area = onlyNear(area, found.faces, face);
	}
	if (!hasPaint(area)) throw new Error('Değişecek yeri bulamadım. “Değişecek yeri boya” ile o yeri boyayıp aynı isteği yeniden yaz.');
	const asked = found && found.sleeves ? sleevedPrompt(tool.prompt) : tool.prompt;
	const result = await aiRequest(asked, area, tool.strength, tool.area === 'body' || tool.area === 'muscles' ? 'photo' : false);
	return tool.chest ? chestRequest(result, CHEST_PROMPT, tool.chest, tool.who) : result;
}

/** The face at `who` ('left', 'middle', 'right', '1'..'10', counted from the left) among
 * faces (biggest first); the biggest without it. Fails plainly when there is none there. */
export function placed(faces, who) {
	if (!who || faces.length < 2) {
		if (who && who !== 'left' && who !== 'right' && who !== '1' && faces.length < 2) {
			throw new Error('Fotoğrafta tek yüz buldum; “' + who + '” diye bir kişi yok. Kişiyi belirtmeden yaz ya da “Değişecek yeri boya” ile boya.');
		}
		return faces[0];
	}
	const row = [...faces].sort((a, b) => (a.x + a.w / 2) - (b.x + b.w / 2));
	if (who === 'left') return row[0];
	if (who === 'right') return row[row.length - 1];
	if (who === 'middle') {
		if (row.length < 3) throw new Error('Fotoğrafta ' + row.length + ' yüz var, ortada biri yok; soldaki ya da sağdaki diye yaz.');
		return row[row.length >> 1];
	}
	const n = Number(who);
	if (n > row.length) throw new Error('Fotoğrafta ' + row.length + ' yüz var, ' + n + '. kişi yok.');
	return row[n - 1];
}

/** mask kept only where it is nearer (side to side) to `face` than to the other faces: one
 * person's body when several stand side by side. */
export function onlyNear(mask, faces, face) {
	const out = document.createElement('canvas');
	out.width = mask.width;
	out.height = mask.height;
	const ctx = out.getContext('2d');
	ctx.drawImage(mask, 0, 0);
	const mid = (f) => f.x + f.w / 2;
	const centres = faces.map(mid).sort((a, b) => a - b);
	const at = centres.indexOf(mid(face));
	const left = at > 0 ? (centres[at - 1] + centres[at]) / 2 : 0;
	const right = at < centres.length - 1 ? (centres[at] + centres[at + 1]) / 2 : out.width;
	ctx.clearRect(0, 0, left, out.height);
	ctx.clearRect(right, 0, out.width - right, out.height);
	return out;
}

/** The photo whose face a face swap puts on, picked from a file. */
const faceFile = document.createElement('input');
faceFile.type = 'file';
faceFile.accept = 'image/*';
faceFile.multiple = true;  // more photos of the same person: their identities are averaged
faceFile.hidden = true;
document.body.appendChild(faceFile);
let faceForEveryone = false;
let faceMode = 'swap';
/** The person in the photo the face asked for goes on ("ortadakine"), null for the biggest. */
let faceTarget = null;
/** What the face swap asked for should look like ({ edit_prompt, unused_prompt }, router.js),
 * kept while the face's photo is chosen. */
let faceWords = {};
/** The face for a face swap, added beside the photo ("+ Yüz fotoğrafı"); null without one. */
let facePhoto = null;
/** More photos of the same person as facePhoto (at most MORE_FACES): the swap averages them. */
const MORE_FACES = 4;
let moreFaces = [];

function setMoreFaces(list) {
	moreFaces = list.filter((p) => p !== facePhoto && photos.includes(p)).slice(0, MORE_FACES);
	const more = $('face-more');
	more.hidden = !moreFaces.length;
	more.textContent = moreFaces.length ? '+ aynı kişinin ' + moreFaces.length + ' fotoğrafı' : '';
	renderTray();
}

/** The person's hair as the user chose it (kept in this browser): "style:colour" or "". */
const HAIR_KEY = 'meme-hair';
function hairChoice() {
	const style = $('hair-style').value, colour = $('hair-colour').value;
	return style || colour ? style + ':' + colour : '';
}
{
	const [style, colour] = (localStorage.getItem(HAIR_KEY) || '').split(':');
	if (style) $('hair-style').value = style;
	if (colour) $('hair-colour').value = colour;
	for (const id of ['hair-style', 'hair-colour']) {
		$(id).addEventListener('change', () => localStorage.setItem(HAIR_KEY, hairChoice()));
	}
}
/** The picker was opened to store the face only (from "+ Yüz fotoğrafı"), not to swap. */
let faceOnly = false;

function setFacePhoto(canvas) {
	if (canvas && !photos.includes(canvas)) photos.push(canvas);
	if (canvas !== facePhoto) moreFaces = canvas ? moreFaces.filter((p) => p !== canvas) : [];
	facePhoto = canvas;
	$('face-more').hidden = !moreFaces.length;
	renderTray();
	$('face-chip').hidden = !canvas;
	$('face-add').hidden = !!canvas;
	if (canvas) $('face-img').src = canvas.toDataURL('image/png');
}

/** The face photo's problems (faceTips) with "Yine de dene" / "Başka fotoğraf seç": true to go on. */
function goOnWithFace(lines) {
	return new Promise((resolve) => {
		addMessage('bot', (el) => {
			for (const line of lines) {
				const p = document.createElement('p');
				p.textContent = line;
				el.appendChild(p);
			}
			const actions = document.createElement('div');
			actions.className = 'actions';
			actions.setAttribute('role', 'group');
			actions.setAttribute('aria-label', 'Bu yüz fotoğrafıyla devam edilsin mi');
			const pick = (label, ok) => {
				const b = document.createElement('button');
				b.type = 'button';
				b.textContent = label;
				b.addEventListener('click', () => { actions.remove(); resolve(ok); });
				return b;
			};
			const other = pick('Başka fotoğraf seç', false);
			actions.append(other, pick('Yine de dene', true));
			el.appendChild(actions);
			setTimeout(() => other.focus(), 0);
		});
		scrollDown();
	});
}

/** The file f as the face for a face swap; true when it could be read. */
async function attachFace(f) {
	if (!f.type.startsWith('image/')) {
		showError(addMessage('bot', () => {}), 'Bu bir görsel dosyası değil.');
		return false;
	}
	const canvas = await readPhoto(f);
	if (!canvas) return false;
	if (facePhoto) photos = photos.filter((p) => p !== facePhoto);  // the new face takes its place
	if (photos.length >= MAX_PHOTOS) photos.splice(photos.findIndex((p) => p !== current), 1);
	setFacePhoto(canvas);
	return true;
}

$('face-add').addEventListener('click', () => { faceOnly = true; faceFile.click(); });
$('face-clear').addEventListener('click', () => {
	photos = photos.filter((p) => p !== facePhoto);
	setFacePhoto(null);
	$('face-add').focus();
});

/** mode: 'swap' (their identity drawn into this face: pose, expression, light stay) or 'paste'
 * (their face itself put on this head). */
function pickFace(everyone, mode = 'swap', keepHair = false) {
	if (busy) return;
	faceOnly = false;
	faceForEveryone = everyone;
	faceMode = mode;
	faceWords = keepHair ? { ...faceWords, keep_hair: true } : faceWords;
	faceFile.click();
}

faceFile.addEventListener('change', async () => {
	const [f, ...rest] = faceFile.files;
	faceFile.value = '';
	if (!f || !(await attachFace(f))) return;
	// More files chosen at once: more photos of the same person.
	const more = [];
	for (const other of rest.slice(0, MORE_FACES)) {
		if (photos.length >= MAX_PHOTOS || !other.type.startsWith('image/')) break;
		const canvas = await readPhoto(other);
		if (canvas) { photos.push(canvas); more.push(canvas); }
	}
	setMoreFaces(more);
	// Measured here first (/api/look): a face too small or none found is said before the swap
	// takes its minutes, and the user picks another photo or goes on.
	const faceLook = await lookAt(facePhoto);
	const tips = faceTips(faceLook);
	if (tips && tips.lines.length && faceOnly) { for (const line of tips.lines) say(line); return; }
	if (faceOnly) return;
	// The pose too (both photos' face points, no model): a face looking the other way is said
	// before the swap, with which way a better photo would look.
	const pose = current && !(tips && tips.none)
		? poseTips(faceLook, await lookAt(current), { mode: faceMode, person: faceTarget, everyone: faceForEveryone }) || [] : [];
	const warn = [...(tips ? tips.lines : []), ...pose];
	if (warn.length && !(await goOnWithFace(warn))) { faceFile.click(); return; }
	const look = LOOKS.find((l) => l.area === 'swap' && l.mode === faceMode);
	submit({ ...look, face: facePhoto, everyone: faceForEveryone, person: faceTarget, ...faceWords });
	faceTarget = null;
	faceWords = {};
});

/** The bot asks for the face's photo, with a button that opens the file picker. */
function askForFace(everyone, mode = 'swap') {
	addMessage('bot', (el) => {
		const p = document.createElement('p');
		p.textContent = 'Kimin yüzü gelsin? Fotoğrafını seç; '
			+ (everyone ? 'bu fotoğraftaki bütün yüzlere' : 'bu fotoğraftaki en büyük yüzün yerine') + ' konacak. '
			+ (mode === 'paste'
				? 'Yüz olduğu gibi taşınır (ifadesi, teni), bu kafanın duruşuna ve ışığına oturtulur.'
				: mode === 'head'
					? 'Kafa saçıyla birlikte taşınır; eski kafadan kalan saç ve sakal yeniden çizilir.'
					: 'Kişi değişir: yüzü ve saçı onun fotoğrafına benzer şekilde yeniden çizilir; gövde, duruş ve arka plan kalır.');
		const actions = document.createElement('div');
		actions.className = 'actions';
		const b = document.createElement('button');
		b.type = 'button';
		b.textContent = 'Yüz fotoğrafı seç';
		b.addEventListener('click', () => pickFace(everyone, mode));
		actions.appendChild(b);
		el.append(p, actions);
		setTimeout(() => b.focus(), 0);
	});
}

/** current with the face of the person in `face` on it (on every face with `everyone`). */
/** places: { person, sourcePerson, both, samePhoto } (see /api/swap); with samePhoto the
 * face is taken from this photo. */
async function swapRequest(face, everyone = false, mode = 'swap', places = {}, image = current, adjust = null, preview = false) {
	if (!face && !places.samePhoto) throw new Error('Önce yüzü gelecek fotoğrafı seç: “+ Yüz fotoğrafı” ile ekle.');
	const body = new FormData();
	body.append('image', await new Promise((res) => image.toBlob(res, 'image/png')), 'image.png');
	if (adjust) {
		body.append('adjust_x', String(adjust.x));
		body.append('adjust_y', String(adjust.y));
		body.append('adjust_scale', String(adjust.scale));
		body.append('adjust_angle', String(adjust.angle));
	}
	if (preview) body.append('preview', 'true');
	if (mode === 'swap' && !preview) resultBefore = image;
	if (mode === 'head' && !preview) {
		resultFit = { face, everyone, places: { person: places.person, sourcePerson: places.sourcePerson, both: places.both, samePhoto: places.samePhoto, edit_prompt: places.edit_prompt }, image, adjust: adjust || { ...NO_FIT } };
	}
	if (face && !places.samePhoto) body.append('face', await new Promise((res) => face.toBlob(res, 'image/png')), 'face.png');
	if (everyone) body.append('everyone', 'true');
	body.append('mode', mode);
	if (places.person) body.append('person', places.person);
	if (places.sourcePerson) body.append('source_person', places.sourcePerson);
	if (places.both) body.append('both', 'true');
	if (mode === 'swap' && face && face === facePhoto && !places.samePhoto) {
		for (const [i, more] of moreFaces.entries()) {
			body.append('more_faces', await new Promise((res) => more.toBlob(res, 'image/png')), 'more' + i + '.png');
		}
	}
	if (mode === 'swap' && !preview && hairChoice()) body.append('hair', hairChoice());
	// What the result should look like (router.js visualIn), for the model that draws the head;
	// paste, two faces trading places and the fit preview draw nothing with it.
	const words = mode !== 'paste' && !places.both && !preview && typeof places.edit_prompt === 'string' ? places.edit_prompt.trim() : '';
	if (words) body.append('edit_prompt', words);
	// The photo's own hair kept, only the face changed (a face swap only: the head mode brings
	// the person's hair, paste and trading places draw nothing).
	if (mode === 'swap' && places.keep_hair && !places.both && !preview) body.append('keep_hair', 'true');
	const out = await callBackend('/api/swap', { method: 'POST', body });
	if (!preview) {
		const notes = [...lastAdvice];
		const unused = places.unused_prompt || (!words && places.edit_prompt) || '';
		if (unused) notes.push('“' + unused + '” kullanılmadı: ' + (mode === 'paste' ? 'yüz olduğu gibi taşınırken' : 'yüzler yer değiştirirken') + ' model bir şey çizmiyor.');
		if (notes.length) resultNote = notes.join(' ');
	}
	return out;
}

/** Said under the next result (a step that could not be done); set while it is made. */
let resultNote = null;
/** The next result is a new head: what made it, so the user can fit it (openFit). */
let resultFit = null;
/** The next result is a face swap: the photo before it, for "Önündekini koru". */
let resultBefore = null;

// The user's own fit of a new head: each button press moves it this much (see faceswap.ADJUST).
const NO_FIT = { x: 0, y: 0, scale: 1, angle: 0 };
const FIT_STEP = { x: 0.04, y: 0.04, scale: 0.05, angle: 3 };
const FIT_LIMITS = { x: [-1, 1], y: [-1, 1], scale: [0.6, 1.6], angle: [-45, 45] };
let fitting = null;
let fitAsked = 0;

/** The fit dialog for a head swap's result: `fit` is what made it (image before, face, ...). */
function openFit(fit) {
	if (busy) return;
	fitting = { ...fit, adjust: { ...fit.adjust } };
	$('fit-img').src = current ? current.toDataURL('image/png') : '';
	fitText();
	$('fit-dialog').showModal();
	previewFit();
}

function fitText() {
	const a = fitting.adjust;
	const parts = [];
	if (a.x) parts.push((a.x > 0 ? 'sağa ' : 'sola ') + Math.round(Math.abs(a.x) / FIT_STEP.x));
	if (a.y) parts.push((a.y > 0 ? 'aşağı ' : 'yukarı ') + Math.round(Math.abs(a.y) / FIT_STEP.y));
	if (a.scale !== 1) parts.push('boy %' + Math.round(a.scale * 100));
	if (a.angle) parts.push((a.angle > 0 ? 'sağa ' : 'sola ') + Math.abs(a.angle) + '°');
	$('fit-state').textContent = parts.length ? parts.join(', ') : 'İlk yerinde';
}

async function previewFit() {
	const asked = ++fitAsked;
	$('fit-status').textContent = 'Önizleme hazırlanıyor…';
	try {
		const f = fitting;
		const canvas = await swapRequest(f.face, f.everyone, 'head', f.places, f.image, f.adjust, true);
		if (asked !== fitAsked || fitting !== f) return;  // a newer press is on its way
		$('fit-img').src = canvas.toDataURL('image/png');
		$('fit-status').textContent = 'Önizleme güncellendi: ' + $('fit-state').textContent;
	} catch (e) {
		if (asked === fitAsked) $('fit-status').textContent = e.message;
		$('fit-state').textContent = e.message;
	}
}

let fitTimer = null;
for (const b of document.querySelectorAll('[data-fit]')) {
	b.addEventListener('click', () => {
		const [key, dir] = b.dataset.fit.split(':');
		const a = fitting.adjust;
		const [low, high] = FIT_LIMITS[key];
		a[key] = Math.round(Math.min(high, Math.max(low, a[key] + Number(dir) * FIT_STEP[key])) * 1000) / 1000;
		fitText();
		clearTimeout(fitTimer);
		fitTimer = setTimeout(previewFit, 350);  // several presses, one preview
	});
}
$('fit-reset').addEventListener('click', () => { fitting.adjust = { ...NO_FIT }; fitText(); previewFit(); });
$('fit-cancel').addEventListener('click', () => { fitting = null; $('fit-dialog').close(); });
$('fit-dialog').addEventListener('close', () => { fitting = null; });
$('fit-done').addEventListener('click', async () => {
	const f = fitting;
	$('fit-dialog').close();
	if (!f || busy) return;
	busy = true;
	send.disabled = true;
	const before = { ...f.adjust };
	userMessage('Kafayı ayarla → ' + ($('fit-state').textContent || 'ilk yerinde'), f.image, f.face);
	const el = workingMessage(localAI ? 'Bilgisayarında hazırlanıyor…' : null);
	const stopProgress = localAI ? watchProgress(el) : () => {};
	try {
		resultNote = null;
		const canvas = await swapRequest(f.face, f.everyone, 'head', f.places, f.image, before, false);
		showResult(el, canvas, 'Yapay zekâ sonucu: kafa ayarlandı');
		showNote(el);
	} catch (e) {
		showFailure(el, e);
	} finally {
		stopProgress();
		busy = false;
		send.disabled = false;
		prompt.focus();
	}
});

const CHEST_PROMPT = 'big defined pectoral muscles, muscular chest under a tight t-shirt, same t-shirt, photorealistic, sharp focus';

/** A muscles prompt for arms in sleeves (a jacket, long sleeves): the muscles under the cloth,
 * the same clothes, instead of bare arms and a t-shirt the person is not wearing. */
export function sleevedPrompt(prompt) {
	return prompt.replace(/, smooth clean skin/, '').replace(/same t-shirt/, 'muscular arms filling the same long sleeves, same jacket, same clothes, fully clothed');
}

/** The second step of a muscles change: the chest, drawn on the first step's result with the
 * lines kept, the print on the shirt put back after. Without a face or a chest found, the first
 * step's result is kept and the user is told. */
async function chestRequest(picture, prompt, strength, who = null) {
	const found = await findPerson(picture, null, 'chest');
	let area = null;
	if (found.faces.length) {
		const face = placed(found.faces, who);
		area = bodyArea(found.person, face);
		if (who) area = onlyNear(area, found.faces, face);
	}
	if (!area || !hasPaint(area)) {
		resultNote = 'Göğsü bulamadım; sadece kollar ve omuzlar değişti.';
		return picture;
	}
	return aiRequest(prompt, area, strength, 'photo', picture, true);
}

/** Paint below the chin, as wide as arms reach (the body), or just the face. */
export function lookArea(width, height, face, area) {
	const m = document.createElement('canvas');
	m.width = width;
	m.height = height;
	const ctx = m.getContext('2d');
	ctx.fillStyle = PAINT;
	const cx = face.x + face.w / 2;
	const cy = face.y + face.h / 2;
	if (area === 'face') {
		ctx.beginPath();
		ctx.ellipse(cx, cy, face.w * 0.55, face.h * 0.55, 0, 0, Math.PI * 2);
		ctx.fill();
		return m;
	}
	const top = face.y + face.h * 0.9;
	ctx.fillRect(Math.max(0, cx - face.w * 3.2), top, face.w * 6.4, height - top);
	// Never into the face itself.
	ctx.globalCompositeOperation = 'destination-out';
	ctx.beginPath();
	ctx.ellipse(cx, cy, face.w * 0.58, face.h * 0.56, 0, 0, Math.PI * 2);
	ctx.fill();
	ctx.globalCompositeOperation = 'source-over';
	return m;
}

async function lookRequest(look, text) {
	const more = extra(text, look);
	const described = more ? look.prompt + ', ' + more : look.prompt;
	if (!current) throw new Error('Önce + ile bir fotoğraf ekle.');
	if (look.area === 'sharpen') return sharpenRequest();
	if (look.area === 'expression') return expressionRequest({ expression: look.expression, who: null, level: look.level || '' });
	if (look.area === 'swap') return swapRequest(look.face, look.everyone, look.mode, look);
	if (paintMask) return aiRequest(described, paintMask, look.strength);
	if (look.area === 'body' || look.area === 'muscles') {
		const found = await findPerson(current, null, look.area === 'muscles');
		if (!found.faces.length) {
			throw new Error('Fotoğrafta yüz bulamadım. “Değişecek yeri boya” ile değişecek yeri boyayıp yeniden “' + look.name + '” yaz.');
		}
		const area = bodyArea(found.person, found.faces[0]);
		if (!hasPaint(area)) throw new Error('Fotoğrafta vücut bulamadım. “Değişecek yeri boya” ile kolları ve gövdeyi boyayıp yeniden “' + look.name + '” yaz.');
		const result = await aiRequest(found.sleeves ? sleevedPrompt(described) : described, area, look.strength, 'photo');
		return look.chest ? chestRequest(result, more ? CHEST_PROMPT + ', ' + more : CHEST_PROMPT, look.chest) : result;
	}
	const faces = await findFaces(current);
	if (!faces.length) {
		throw new Error('Fotoğrafta yüz bulamadım. “Değişecek yeri boya” ile değişecek yeri boyayıp yeniden “' + look.name + '” yaz.');
	}
	return aiRequest(described, lookArea(current.width, current.height, faces[0], look.area), look.strength);
}

/** The mode a typed message names ("mogger king yap"), longest name first, or null. */
export function modeIn(text) {
	const t = lower(text);
	return LOOKS.concat(allModes()).sort((a, b) => b.name.length - a.name.length).find((m) => t.includes(lower(m.name))) || null;
}

/** The words of the message beyond the mode's name ("mogger king, gözlüklü" -> "gözlüklü"). */
function extra(text, mode) {
	const i = lower(text).indexOf(lower(mode.name));
	if (i < 0) return '';
	return (text.slice(0, i) + ' ' + text.slice(i + mode.name.length)).replace(/\b(yap|olsun|modu|mod)\b/gi, ' ').replace(/[\s,]+/g, ' ').trim();
}

async function findFaces(canvas) {
	const body = new FormData();
	body.append('image', await new Promise((res) => canvas.toBlob(res, 'image/png')), 'image.png');
	let r;
	try {
		r = await fetch(backendUrl() + '/api/faces', { method: 'POST', body });
	} catch (e) {
		throw new Error('Yapay zekâ sunucusuna ulaşılamadı. Uygulama kapalı olabilir: masaüstündeki simgeden yeniden aç.');
	}
	let j = null;
	try { j = await r.json(); } catch (e) { j = null; }
	if (r.status === 404) throw new Error('Bu sürümde yüz bulma yok: uygulamayı kapatıp yeni sürümü kur.');
	if (!r.ok) throw new Error('Yüz bulunamadı: ' + (j && j.detail ? j.detail : 'HTTP ' + r.status));
	return (j && j.faces) || [];
}

/** Paint everywhere except an oval around each face: the area the model repaints. */
export function everythingButFaces(width, height, faces) {
	const m = document.createElement('canvas');
	m.width = width;
	m.height = height;
	const ctx = m.getContext('2d');
	ctx.fillStyle = PAINT;
	ctx.fillRect(0, 0, width, height);
	ctx.globalCompositeOperation = 'destination-out';
	for (const f of faces) {
		ctx.beginPath();
		ctx.ellipse(f.x + f.w / 2, f.y + f.h / 2, f.w * 0.58, f.h * 0.56, 0, 0, Math.PI * 2);
		ctx.fill();
	}
	ctx.globalCompositeOperation = 'source-over';
	return m;
}

async function modeRequest(mode, text) {
	if (mode.area) return lookRequest(mode, text);
	const more = extra(text, mode);
	const described = more ? mode.prompt + ', ' + more : mode.prompt;
	if (!current) return aiRequest(described);
	// Painted by hand: that area only.
	if (paintMask) return aiRequest(described, paintMask);
	const faces = await findFaces(current);
	if (!faces.length) {
		throw new Error('Fotoğrafta yüz bulamadım. “Değişecek yeri boya” ile yüz dışındaki yerleri boyayıp yeniden “' + mode.name + '” yaz.');
	}
	return aiRequest(described, everythingButFaces(current.width, current.height, faces), CHARACTER_STRENGTH, 'figure');
}

function updateModes() {
	if (captionMode || (!current && !tests.length)) openMenu(false);
	$('tests').hidden = captionMode || (!current && !tests.length);
	$('test-new').hidden = !current;
	$('modes').hidden = !current || captionMode;
	$('looks').hidden = !current || captionMode;
	$('effects').hidden = !current || captionMode;
	$('recipes').hidden = !current || captionMode || !recipeList.length;
	$('tools').hidden = !current || captionMode || !toolList.length;
}

function renderLooks() {
	const list = $('look-list');
	list.textContent = '';
	for (const look of LOOKS) {
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'chip-btn';
		b.textContent = look.name;
		b.addEventListener('click', () => (look.area === 'swap' ? (facePhoto ? submit({ ...look, face: facePhoto }) : pickFace(false, look.mode, !!look.keep_hair)) : submit(look)));
		list.appendChild(b);
		// Right after the face and head swaps: the rough edge their hair can leave, cleaned.
		if (look.area === 'swap' && !LOOKS.slice(LOOKS.indexOf(look) + 1).some((l) => l.area === 'swap')) {
			const fix = document.createElement('button');
			fix.type = 'button';
			fix.className = 'chip-btn';
			fix.textContent = 'Saçı düzelt';
			fix.title = 'Saçın kenarındaki açık çizgiyi ve kopuk parçaları siler; yeni bir şey çizmez';
			fix.addEventListener('click', () => {
				const tool = fromBrain({ tool: 'hair_fix' });
				if (tool) submit(null, { ...tool, text: 'Saçı düzelt → ' + tool.label });
			});
			list.appendChild(fix);
		}
	}
	foldGroup(list);
}

let pageFileShown = false;
function pageFileNote(gb) {
	if (pageFileShown) return;
	pageFileShown = true;
	try { if (localStorage.getItem('page_file_note') === 'hidden') return; } catch (e) { /* show it */ }
	const el = addMessage('bot', (m) => {
		m.innerHTML = '<p>Bilgisayarının <b>sanal belleği</b> (diske yazılan ek bellek) ' + Math.round(gb) + ' GB. 8 GB RAM ile model yüklenirken çökme ya da donma olabilir; 16-24 GB yapman önerilir:</p>'
			+ '<ol><li>Başlat\'a <i>Gelişmiş sistem ayarlarını görüntüle</i> yaz ve aç.</li>'
			+ '<li>Performans bölümünde <b>Ayarlar</b> → <b>Gelişmiş</b> → Sanal bellek: <b>Değiştir</b>.</li>'
			+ '<li><i>Otomatik yönet</i> işaretini kaldır, C: sürücüsünü seç.</li>'
			+ '<li><b>Özel boyut</b>: Başlangıç boyutu 16384, En büyük boyut 24576 (MB). <b>Ayarla</b>, <b>Tamam</b>.</li>'
			+ '<li>Bilgisayarı yeniden başlat.</li></ol>';
	});
	const actions = document.createElement('div');
	actions.className = 'actions';
	const hide = document.createElement('button');
	hide.type = 'button';
	hide.textContent = 'Yaptım, bir daha gösterme';
	hide.addEventListener('click', () => {
		try { localStorage.setItem('page_file_note', 'hidden'); } catch (e) { /* only this time */ }
		el.remove();
		if (!chat.querySelector('.msg')) empty.hidden = false;
		prompt.focus();
	});
	actions.appendChild(hide);
	el.appendChild(actions);
	empty.hidden = false;
}

function renderModes() {
	const list = $('mode-list');
	list.textContent = '';
	for (const mode of allModes()) {
		const wrap = document.createElement('span');
		wrap.className = 'mode-chip';
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'chip-btn';
		b.textContent = mode.name;
		b.addEventListener('click', () => submit(mode));
		wrap.appendChild(b);
		if (mode.own) {
			const del = document.createElement('button');
			del.type = 'button';
			del.className = 'mode-del';
			del.textContent = '×';
			del.setAttribute('aria-label', mode.name + ' modunu sil');
			del.addEventListener('click', () => {
				if (!window.confirm('“' + mode.name + '” modu silinsin mi?')) return;
				saveOwnModes(ownModes().filter((m) => lower(m.name) !== lower(mode.name)));
				renderModes();
				$('mode-new').focus();
			});
			wrap.appendChild(del);
		}
		list.appendChild(wrap);
	}	foldGroup(list);
}

const modeDialog = $('mode-dialog');
$('mode-new').addEventListener('click', () => {
	$('mode-name').value = '';
	$('mode-prompt').value = '';
	modeDialog.showModal();
	$('mode-name').focus();
});
$('mode-cancel').addEventListener('click', () => { modeDialog.close(); $('mode-new').focus(); });
$('mode-form').addEventListener('submit', (e) => {
	e.preventDefault();
	const name = $('mode-name').value.trim();
	const description = $('mode-prompt').value.trim();
	if (!name || !description) return;
	const list = ownModes().filter((m) => lower(m.name) !== lower(name));
	list.push({ name, prompt: description });
	if (!saveOwnModes(list)) window.alert('Mod bu tarayıcıda kaydedilemedi.');
	modeDialog.close();
	renderModes();
	prompt.focus();
});
/* Saved tests: the photos (the one edited, the face, the same person's others, the rest, in
 * that order) and the message, kept in this browser (IndexedDB) so a test the user runs again
 * and again comes back with one click. Nothing is sent anywhere. */
const TEST_DB = 'meme-tests';
const MAX_TESTS = 12;

function testStore(write, work) {
	return new Promise((resolve, reject) => {
		if (!window.indexedDB) { reject(new Error('Bu tarayıcı test kaydetmiyor.')); return; }
		const open = indexedDB.open(TEST_DB, 1);
		open.onupgradeneeded = () => open.result.createObjectStore('tests', { keyPath: 'id', autoIncrement: true });
		open.onerror = () => reject(open.error || new Error('Testler açılamadı.'));
		open.onsuccess = () => {
			const db = open.result;
			const tx = db.transaction('tests', write ? 'readwrite' : 'readonly');
			const request = work(tx.objectStore('tests'));
			tx.oncomplete = () => { db.close(); resolve(request && request.result); };
			tx.onerror = tx.onabort = () => { db.close(); reject(tx.error || new Error('Test kaydedilemedi.')); };
		};
	});
}

async function loadTests() {
	try { tests = (await testStore(false, (store) => store.getAll())) || []; } catch (e) { tests = []; }
	renderTests();
}

function canvasBlob(canvas) {
	return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Fotoğraf kaydedilemedi.'))), 'image/png'));
}

async function blobCanvas(blob) {
	const url = URL.createObjectURL(blob);
	try {
		const img = await loadImage(url);
		return toCanvas(img, img.naturalWidth, img.naturalHeight);
	} finally {
		URL.revokeObjectURL(url);
	}
}

function renderTests() {
	const list = $('test-list');
	list.textContent = '';
	for (const test of tests) {
		const wrap = document.createElement('span');
		wrap.className = 'mode-chip';
		const b = document.createElement('button');
		b.type = 'button';
		b.className = 'chip-btn';
		b.textContent = test.name;
		b.title = test.photos.length + ' fotoğraf' + (test.text ? ' · “' + test.text + '”' : '');
		b.addEventListener('click', () => { openMenu(false); useTest(test); });
		const del = document.createElement('button');
		del.type = 'button';
		del.className = 'mode-del';
		del.textContent = '×';
		del.setAttribute('aria-label', test.name + ' testini sil');
		del.addEventListener('click', async () => {
			if (!window.confirm('“' + test.name + '” testi silinsin mi?')) return;
			try { await testStore(true, (store) => store.delete(test.id)); } catch (e) { say(e.message); }
			await loadTests();
			$('menu-add').focus();
		});
		wrap.append(b, del);
		list.appendChild(wrap);
	}
	updateModes();
}

/** The test's photos in place of the ones there, each in its part again, and its message in
 * the box (not sent: the user may change it first). */
async function useTest(test) {
	let canvases;
	try { canvases = await Promise.all(test.photos.map(blobCanvas)); } catch (e) { say('“' + test.name + '” testinin fotoğrafları okunamadı.'); return; }
	setCaptionMode(false);
	setCurrent(null);
	setCurrent(canvases[0], 'Test: ' + test.name + ' · bu fotoğraf düzenlenecek');
	for (const c of canvases.slice(1)) photos.push(c);
	if (test.face) setFacePhoto(canvases[1]);
	setMoreFaces(test.face ? canvases.slice(2, 2 + (test.more || 0)) : []);
	renderTray();
	prompt.value = test.text || '';
	autoGrow();
	prompt.focus();
}

const testDialog = $('test-dialog');
$('test-new').addEventListener('click', () => {
	if (!current) return;
	$('test-name').value = 'Test ' + (tests.length + 1);
	$('test-text').value = prompt.value.trim();
	testDialog.showModal();
	$('test-name').select();
});
$('test-cancel').addEventListener('click', () => { testDialog.close(); prompt.focus(); });
$('test-form').addEventListener('submit', async (e) => {
	e.preventDefault();
	const name = $('test-name').value.trim();
	if (!name || !current) return;
	const same = tests.find((t) => lower(t.name) === lower(name));
	if (!same && tests.length >= MAX_TESTS) { window.alert('En fazla ' + MAX_TESTS + ' test kaydedilebilir; önce birini × ile sil.'); return; }
	const order = [current, ...(facePhoto ? [facePhoto, ...moreFaces] : []),
		...photos.filter((p) => p !== current && p !== facePhoto && !moreFaces.includes(p))];
	try {
		const blobs = await Promise.all(order.map(canvasBlob));
		const test = { name, text: $('test-text').value.trim(), photos: blobs, face: !!facePhoto, more: facePhoto ? moreFaces.length : 0 };
		if (same) test.id = same.id;  // the same name: that test is replaced
		await testStore(true, (store) => store.put(test));
	} catch (err) {
		window.alert('Test kaydedilemedi: ' + err.message);
		return;
	}
	testDialog.close();
	await loadTests();
	say('“' + name + '” testi kaydedildi: + menüsünden tek tıkla geri gelir.');
	prompt.focus();
});
loadTests();
renderLooks();
renderEffects();
renderModes();
updateModes();
loadRecipes();
loadTools();

{
	const select = $('caption-font');
	try { const saved = localStorage.getItem(FONT_KEY); if (saved && CAPTION_FONTS[saved]) select.value = saved; } catch (e) { /* default */ }
	select.addEventListener('change', () => {
		try { localStorage.setItem(FONT_KEY, select.value); } catch (e) { /* this time only */ }
		prompt.focus();
	});
}

/* Disk: what the AI downloads take on the computer (backend /api/disk), and cleaning what can
 * be had again or is never read. Models the app uses have no delete button. */
{
	const button = $('disk');
	const dialog = $('disk-dialog');
	const text = $('disk-text');
	const items = $('disk-items');
	const models = $('disk-models');
	const clean = $('disk-clean');
	const gb = (n) => (n / 1024 ** 3).toLocaleString('tr-TR', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + ' GB';
	const mb = (n) => n >= 1024 ** 3 ? gb(n) : Math.round(n / 1024 ** 2).toLocaleString('tr-TR') + ' MB';

	function row(list, label, size, extra) {
		const li = document.createElement('li');
		const name = document.createElement('span');
		name.textContent = label;
		const value = document.createElement('span');
		value.className = 'disk-size';
		value.textContent = mb(size);
		li.append(name, value);
		if (extra) li.append(extra);
		list.append(li);
	}

	function render(r, freed) {
		items.replaceChildren();
		models.replaceChildren();
		if (!r) { text.textContent = 'Bilgi alınamadı: uygulama kapalı olabilir.'; clean.hidden = true; return; }
		const total = r.items.reduce((s, i) => s + i.bytes, 0);
		for (const i of r.items) row(items, i.label, i.bytes);
		$('disk-models-title').hidden = !r.models.length;
		for (const m of r.models) {
			let extra = null;
			if (m.used) {
				extra = document.createElement('span');
				extra.className = 'disk-tag';
				extra.textContent = 'kullanılıyor';
			} else {
				extra = document.createElement('button');
				extra.type = 'button';
				extra.className = 'chip-btn';
				extra.textContent = 'Sil';
				extra.setAttribute('aria-label', m.id + ' modelini sil');
				extra.addEventListener('click', () => remove(m.id, extra));
			}
			row(models, m.id, m.bytes, extra);
		}
		clean.hidden = false;
		clean.disabled = total === 0;
		const where = r.hf_home ? ' Modellerin yeri: ' + r.hf_home + '.' : '';
		const done = freed != null ? mb(freed) + ' boşaltıldı. ' : '';
		text.textContent = done + (total ? 'Temizlenebilir: ' + mb(total) + '.' : 'Temizlenecek bir şey yok.') + ' Diskte boş: ' + gb(r.free) + '.' + where;
	}

	async function call(path, options) {
		try {
			const r = await fetch(backendUrl() + path, options);
			const j = await r.json().catch(() => null);
			if (!r.ok) { text.textContent = 'Olmadı: ' + (j && j.detail ? j.detail : 'HTTP ' + r.status); return null; }
			return j;
		} catch (e) {
			text.textContent = 'Uygulamaya ulaşılamadı.';
			return null;
		}
	}

	/** Which models are here (backend /api/models/status): ready, missing, half downloaded. */
	function renderStatus(st) {
		const list = $('model-status');
		list.replaceChildren();
		$('model-status-title').hidden = !st;
		if (!st) return;
		const tag = (words) => {
			const t = document.createElement('span');
			t.className = 'disk-tag';
			t.textContent = words;
			return t;
		};
		for (const f of st.files || []) {
			const words = f.state === 'ready' ? 'hazır'
				: f.state === 'partial' ? 'yarım kaldı' + (f.percent != null ? ' (%' + f.percent + ')' : '') + ', kaldığı yerden iner'
				: f.state === 'wrong_size' ? 'boyutu tutmuyor, kullanınca yeniden iner'
				: f.bundled ? 'eksik: uygulamayla gelir, Güncelle ile düzelir' : 'ilk kullanımda iner';
			const li = document.createElement('li');
			const name = document.createElement('span');
			name.textContent = f.label;
			const size = document.createElement('span');
			size.className = 'disk-size';
			// A small file is not "0 MB"; one not here yet shows what it will take.
			size.textContent = f.bytes != null ? (f.bytes < 1024 ** 2 ? '1 MB altı' : mb(f.bytes)) : f.expected ? '≈ ' + mb(f.expected) : '';
			li.append(name, tag(words), size);
			list.append(li);
		}
		for (const m of st.hf || []) {
			const li = document.createElement('li');
			const name = document.createElement('span');
			name.textContent = m.label + ' · ' + m.id;
			const size = document.createElement('span');
			size.className = 'disk-size';
			size.textContent = m.bytes != null ? mb(m.bytes) : '';
			li.append(name, tag(m.present ? 'hazır' : 'indirilmemiş'), size);
			list.append(li);
		}
	}

	async function remove(id, b) {
		if (!confirm(id + ' silinsin mi? Uygulama bu modeli kullanmıyor; gerekirse yeniden indirilebilir.')) return;
		b.disabled = true;
		text.textContent = id + ' siliniyor…';
		const j = await call('/api/disk/delete-model', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }) });
		if (j) { render(j, j.freed); clean.focus(); } else b.disabled = false;
	}

	(async () => {
		try { if ((await fetch(backendUrl() + '/api/disk', { method: 'HEAD' })).status === 404) return; } catch (e) { return; }
		button.hidden = false;
	})();

	button.addEventListener('click', async () => {
		text.textContent = 'Bakılıyor… (büyük klasörlerde biraz sürebilir)';
		items.replaceChildren();
		models.replaceChildren();
		renderStatus(null);
		clean.hidden = true;
		dialog.showModal();
		render(await call('/api/disk'));
		// An older backend has no status: the list stays hidden, the cleaning still works.
		let st = null;
		try { const r = await fetch(backendUrl() + '/api/models/status'); st = r.ok ? await r.json() : null; } catch (e) { st = null; }
		renderStatus(st);
	});
	$('disk-cancel').addEventListener('click', () => { dialog.close(); button.focus(); });
	$('disk-form').addEventListener('submit', (e) => e.preventDefault());
	clean.addEventListener('click', async () => {
		clean.disabled = true;
		text.textContent = 'Temizleniyor…';
		const j = await call('/api/disk/clean', { method: 'POST' });
		if (j) render(j, j.freed);
		else clean.disabled = false;
	});
}

/* Güncelle: downloads the newest version of the app from GitHub and restarts it (backend
 * /api/update). The GitHub token is typed in here once and kept by the backend only. */
{
	const button = $('update');
	const dialog = $('update-dialog');
	const text = $('update-text');
	const tokenBox = $('update-token-box');
	const tokenInput = $('update-token');
	const save = $('update-save');
	const go = $('update-go');
	const retry = $('update-retry');
	let state = null;

	const when = (iso) => { try { return new Date(iso).toLocaleString('tr-TR'); } catch (e) { return iso; } };

	function render(s) {
		state = s;
		$('update-dot').hidden = !(s && s.available && !s.error);
		const fixThere = !!(s && s.fix_on_github);
		const askToken = !!(s && s.error && !fixThere && (s.needs_token || /anahtar/.test(s.error)));
		tokenBox.hidden = !askToken;
		save.hidden = !askToken;
		retry.hidden = !(s && s.error && s.has_token);
		go.hidden = !(s && s.available && !s.error);
		if (!s) text.textContent = 'Güncelleme bilgisi alınamadı: uygulama kapalı olabilir.';
		else if (fixThere) text.textContent = 'Anahtar kayıtlı. GitHub cevabı: ' + s.error + '.';
		else if (askToken) text.textContent = s.has_token ? 'GitHub anahtarı çalışmadı: ' + s.error + '.' : 'Güncellemeleri indirebilmem için bir GitHub anahtarı gerekiyor.';
		else if (s.error) text.textContent = 'Güncelleme bilgisi alınamadı: ' + s.error;
		else if (s.available) text.textContent = 'Yeni sürüm var: “' + s.latest.message + '” (' + when(s.latest.date) + '). İndirilip kurulur ve uygulama kendiliğinden yeniden açılır; ayarların ve modelin silinmez.';
		else text.textContent = 'En yeni sürüm kurulu.';
	}

	async function check(fresh) {
		try {
			const r = await fetch(backendUrl() + '/api/update' + (fresh ? '?fresh=true' : ''));
			if (!r.ok) return null;
			return await r.json();
		} catch (e) {
			return null;
		}
	}

	(async () => {
		const s = await check(false);
		if (!s) return; // an older backend, or none: no button
		button.hidden = false;
		render(s);
	})();

	button.addEventListener('click', async () => {
		text.textContent = 'Bakılıyor…';
		tokenBox.hidden = save.hidden = go.hidden = true;
		dialog.showModal();
		render(await check(true));
	});
	$('update-cancel').addEventListener('click', () => { dialog.close(); button.focus(); });
	// Enter in the key box would close the dialog (a form in a dialog) without saving: save instead.
	$('update-form').addEventListener('submit', (e) => {
		e.preventDefault();
		if (!save.hidden) save.click();
		else if (!go.hidden) go.click();
	});
	retry.addEventListener('click', async () => {
		text.textContent = 'Bakılıyor…';
		render(await check(true));
	});

	save.addEventListener('click', async () => {
		const body = new FormData();
		body.append('token', tokenInput.value.trim());
		if (!tokenInput.value.trim()) { text.textContent = 'Önce anahtarı kutuya yapıştır.'; tokenInput.focus(); return; }
		save.disabled = true;
		text.textContent = 'Kaydediliyor ve GitHub ile deneniyor…';
		try {
			const r = await fetch(backendUrl() + '/api/update/token', { method: 'POST', body });
			const j = await r.json().catch(() => null);
			if (!r.ok) text.textContent = 'Kaydedilemedi: ' + (j && j.detail ? j.detail : 'HTTP ' + r.status);
			else {
				tokenInput.value = '';
				render(j);
				if (!/^Anahtar kayıtlı/.test(text.textContent)) text.textContent = 'Anahtar kaydedildi. ' + text.textContent;
			}
		} catch (e) {
			text.textContent = 'Kaydedilemedi: uygulamaya ulaşılamadı.';
		}
		save.disabled = false;
	});

	go.addEventListener('click', async () => {
		go.disabled = true;
		text.textContent = 'İndiriliyor ve kuruluyor…';
		let j = null;
		try {
			const r = await fetch(backendUrl() + '/api/update', { method: 'POST' });
			j = await r.json().catch(() => null);
			if (!r.ok) throw new Error(j && j.detail ? j.detail : 'HTTP ' + r.status);
		} catch (e) {
			text.textContent = 'Güncellenemedi: ' + e.message;
			go.disabled = false;
			return;
		}
		go.hidden = true;
		if (!j.restarting) {
			text.textContent = 'Kuruldu (' + j.installed + ' dosya). Uygulamayı kapatıp masaüstündeki simgeden yeniden aç.';
			return;
		}
		text.textContent = 'Kuruldu (' + j.installed + ' dosya). Uygulama yeniden açılıyor…';
		// The app opens a new window; if this one is still here, it reloads once the new code answers.
		for (let i = 0; i < 90; i++) {
			await new Promise((res) => setTimeout(res, 1000));
			try {
				const h = await (await fetch(backendUrl() + '/api/health')).json();
				if (h && h.version === j.sha) { location.reload(); return; }
			} catch (e) { /* still restarting */ }
		}
		text.textContent = 'Kuruldu ama uygulama yeniden açılmadı. Masaüstündeki simgeden aç.';
	});
}

/* Beyin: turns the brain on or off and keeps its Gemini key (backend /api/brain/settings);
 * the key is typed in here once and kept by the backend only. */
{
	const button = $('brain');
	const dialog = $('brain-dialog');
	const text = $('brain-text');
	const keyInput = $('brain-key');
	const modelInput = $('brain-model');
	const onBox = $('brain-on');
	const save = $('brain-save');

	function render(s) {
		brainOn = !!(s && s.enabled);
		$('brain-state').textContent = brainOn ? 'açık' : 'kapalı';
		brainPausedUntil = s && s.paused && s.paused.seconds > 0 ? Date.now() + s.paused.seconds * 1000 : 0;
		if (!s) { text.textContent = 'Beyin ayarları alınamadı: uygulama kapalı olabilir.'; return; }
		modelInput.value = s.model || '';
		onBox.checked = s.enabled || !s.configured;
		keyInput.placeholder = s.configured ? 'Kayıtlı (değiştirmek için yenisini yapıştır)' : 'AIza…';
		text.textContent = !s.configured ? 'Beyni açmak için bir Gemini anahtarı gerekiyor (ücretsiz).'
			: (s.enabled ? 'Beyin açık.' : 'Beyin kapalı.') + ' Bugün ' + s.today + ' istek gitti (ücretsiz katmanda günde birkaç yüz istek hakkı var).'
				+ (s.paused ? (s.paused.scope === 'day' ? ' Bugünkü kota doldu; Google\'ın günü bitince yeniden açılır.'
					: ' Dakikalık sınır doldu; ' + s.paused.seconds + ' saniye sonra yeniden açılır.') : '');
	}

	async function load() {
		try {
			const r = await fetch(backendUrl() + '/api/brain');
			return r.ok ? await r.json() : null;
		} catch (e) {
			return null;
		}
	}

	(async () => {
		const s = await load();
		if (!s) return;  // an older backend: no brain
		button.hidden = false;
		render(s);
	})();

	function renderRequests() {
		const n = savedRequests().length;
		$('requests-box').hidden = !n;
		$('requests-text').textContent = 'Bekleyen talepler (' + n + '): beynin yapamadığı, uygulamaya eklenmesini istediğin şeyler. Kopyalayıp Claude\'a gönder; eklendikten sonra temizle.';
		$('requests-copy').textContent = 'Hepsini kopyala';
	}
	$('requests-copy').addEventListener('click', (e) => copyText(savedRequests().join('\n\n---\n\n'), e.currentTarget));
	$('requests-clear').addEventListener('click', () => {
		if (!window.confirm('Bekleyen talepler silinsin mi?')) return;
		try { localStorage.removeItem(REQUESTS_KEY); } catch (e) { /* nothing kept */ }
		renderRequests();
		$('brain-cancel').focus();
	});

	button.addEventListener('click', async () => {
		text.textContent = 'Bakılıyor…';
		renderRequests();
		dialog.showModal();
		const s = await load();
		render(s);
		refreshExam(s);
	});

	/* Beyni sına (backend /api/exam, exam.py): the fixed requests planned and graded; the
	 * report is text to copy and send to Claude. */
	let examPoll = null;
	async function refreshExam(settings) {
		let s = null;
		try {
			const r = await fetch(backendUrl() + '/api/exam');
			s = r.ok ? await r.json() : null;
		} catch (e) { s = null; }
		$('exam-box').hidden = !s;  // an older backend: no exam
		if (!s) return;
		const t = $('exam-text');
		$('exam-start').disabled = $('exam-ab').disabled = s.running || (settings && !settings.enabled);
		if (s.running) t.textContent = 'Sınav sürüyor: ' + s.done + '/' + s.of + ' soru…';
		else if (s.error) t.textContent = s.error;
		else if (settings && !settings.enabled) t.textContent = 'Sınav için önce beyni aç.';
		else if (s.report && (s.report.samplings || []).length > 1) {
			t.textContent = 'Son A/B: ' + s.report.samplings.map((k) => k + ' %' + s.report.by[k].score + ' (' + s.report.by[k].passed + '/' + s.report.by[k].total + ')').join(' · ');
		} else t.textContent = s.report ? 'Son sınav: %' + s.report.score + ' (' + s.report.passed + '/' + s.report.total + ')' : 'Henüz sınav yapılmadı.';
		$('exam-report').hidden = !s.text;
		$('exam-report').textContent = s.text || '';
		$('exam-copy').hidden = !s.text;
		clearTimeout(examPoll);
		if (s.running && dialog.open) examPoll = setTimeout(() => refreshExam(settings), 3000);
	}
	$('exam-copy').addEventListener('click', (e) => copyText($('exam-report').textContent, e.currentTarget));
	async function startExam(ab) {
		const t = $('exam-text');
		if (ab && !window.confirm('A/B: her istek iki ayarla sorulur. Yaklaşık 20-25 dakika sürer ve günlük ücretsiz haktan 200-300 istek harcar. Başlasın mı?')) return;
		t.textContent = 'Başlatılıyor…';
		try {
			const r = await fetch(backendUrl() + '/api/exam' + (ab ? '?ab=true' : ''), { method: 'POST' });
			const j = await r.json().catch(() => null);
			if (!r.ok) throw new Error(j && j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : 'HTTP ' + r.status);
			if (j && j.of) $('exam-count').textContent = j.of;
		} catch (e) {
			t.textContent = 'Sınav başlamadı: ' + e.message;
			return;
		}
		refreshExam(await load());
	}
	$('exam-start').addEventListener('click', () => startExam(false));
	$('exam-ab').addEventListener('click', () => startExam(true));
	$('brain-cancel').addEventListener('click', () => { dialog.close(); button.focus(); });
	// Enter in a box would close the dialog (a form in a dialog) without saving: save instead.
	$('brain-form').addEventListener('submit', (e) => { e.preventDefault(); save.click(); });

	save.addEventListener('click', async () => {
		const body = new FormData();
		if (keyInput.value.trim()) body.append('key', keyInput.value.trim());
		body.append('model', modelInput.value.trim());
		body.append('enabled', onBox.checked ? 'true' : 'false');
		save.disabled = true;
		text.textContent = 'Kaydediliyor…';
		try {
			const r = await fetch(backendUrl() + '/api/brain/settings', { method: 'POST', body });
			const raw = await r.text().catch(() => '');
			let j = null;
			try { j = JSON.parse(raw); } catch (e) { j = null; }
			// The words of the failure, whatever came back (an older backend answers in plain text).
			if (!r.ok) text.textContent = 'Kaydedilemedi: ' + (j && j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : 'HTTP ' + r.status + (raw ? ' (' + raw.slice(0, 200) + ')' : ''));
			else {
				keyInput.value = '';
				render(j);
				// A new key is tried at once (backend): whether it works is said here.
				if (j.test && !j.test.ok) text.textContent = 'Anahtar kaydedildi ama çalışmadı: ' + j.test.message;
				else text.textContent = 'Kaydedildi. ' + (j.test ? j.test.message + ' ' : '') + text.textContent;
			}
		} catch (e) {
			text.textContent = 'Kaydedilemedi: uygulamaya ulaşılamadı.';
		}
		save.disabled = false;
	});
}

/* Eğitim modu (backend /api/tune, tuning.py): a feature's settings tried on the user's
 * examples, the best three shown, the chosen one kept as that feature's defaults. */
const TUNE_PARTS = { identity: 'benzerlik ArcFace', judge: 'benzerlik SFace (bağımsız)', scene: 'ortam hedefe', face: 'yüz hedefe' };
// Both judges are on one scale (0 as alike as strangers, 100 as two photos of one person);
// apart by more than this, the likeness is in doubt (faceswap.DOUBT). A face with less
// detail than TUNE_LOW_DETAIL is too blurry for any judge to be sure (faceswap.LOW_DETAIL).
const TUNE_DOUBT = 0.25;
const TUNE_LOW_DETAIL = 1.75;
let tunePoll = null;

function showTuning() {
	$('tune').hidden = false;
	refreshTuning();
}

async function tuneStatus() {
	try {
		const r = await fetch(backendUrl() + '/api/tune');
		return r.ok ? await r.json() : null;
	} catch (e) {
		return null;
	}
}

/** The header's state and, while training runs, a look every few seconds. */
async function refreshTuning() {
	const s = await tuneStatus();
	if (!s) return;
	$('tune-state').textContent = s.running ? (s.trial || 0) + '/' + (s.of || '…') : s.results && s.results.length ? 'hazır' : '';
	if ($('tune-dialog').open) renderTuning(s);
	clearTimeout(tunePoll);
	if (s.running) tunePoll = setTimeout(refreshTuning, 4000);
}

function renderTuning(s) {
	const mode = $('tune-mode').value;
	const text = $('tune-text');
	const saved = s.saved && s.saved[mode] && Object.keys(s.saved[mode]).length;
	$('tune-start').disabled = s.running;
	$('tune-stop').hidden = !s.running;
	$('tune-stop').disabled = false;
	if (s.running) {
		text.textContent = 'Eğitim sürüyor: deneme ' + (s.trial || 0) + '/' + (s.of || '…')
			+ (s.trial ? ' · şimdiye kadarki en iyi puan ' + Math.round(s.best * 100) : '') + '. Pencereyi kapatabilirsin, arkada devam eder.';
	} else if (s.error) {
		text.textContent = s.error;
	} else if (s.results && s.results.length && s.mode === mode) {
		text.textContent = 'Eğitim bitti. Şu anki ayarların puanı: ' + Math.round((s.baseline || 0) * 100) + '. En iyi 3 aday aşağıda (denemeler hızlı ayarda yapıldı); beğendiğini seç.';
	} else {
		text.textContent = saved ? 'Bu özellik için kayıtlı bir eğitim ayarı var.' : 'Bu özellik kendi varsayılan ayarlarıyla çalışıyor.';
	}
	$('tune-reset').disabled = !saved;
	const box = $('tune-results');
	box.textContent = '';
	if (s.running || s.mode !== mode) return;
	(s.results || []).forEach((r, i) => {
		const card = document.createElement('div');
		card.className = 'tune-card';
		const title = document.createElement('p');
		title.textContent = (i + 1) + '. aday · puan ' + Math.round(r.score * 100) + (r.baseline ? ' (şu anki ayarlar)' : '') + ' · '
			+ Object.entries(r.parts || {}).filter(([k]) => TUNE_PARTS[k]).map(([k, v]) => TUNE_PARTS[k] + ' ' + Math.round(v * 100)).join(', ')
			+ (r.parts && r.parts.judge !== undefined && Math.abs(r.parts.identity - r.parts.judge) > TUNE_DOUBT
				? ' · Şüpheli: iki ölçü anlaşmıyor' : '')
			+ (r.parts && r.parts.detail !== undefined && r.parts.detail < TUNE_LOW_DETAIL
				? ' · Güven düşük: yüz çok bulanık, benzerlik kesin ölçülemiyor' : '');
		card.appendChild(title);
		const row = document.createElement('div');
		row.className = 'tune-images';
		(r.images || []).forEach((b64, n) => {
			const img = document.createElement('img');
			img.src = 'data:image/png;base64,' + b64;
			img.alt = (i + 1) + '. aday, ' + (n + 1) + '. örnek';
			row.appendChild(img);
		});
		card.appendChild(row);
		const pick = document.createElement('button');
		pick.type = 'button';
		pick.textContent = 'Bunu seç';
		pick.setAttribute('aria-label', (i + 1) + '. adayı seç');
		pick.addEventListener('click', () => chooseTuning(mode, i));
		card.appendChild(pick);
		box.appendChild(card);
	});
}

async function chooseTuning(mode, index) {
	const r = await fetch(backendUrl() + '/api/tune/choose', {
		method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(index === null ? { mode } : { mode, index }),
	}).catch(() => null);
	const name = $('tune-mode').selectedOptions[0].textContent;
	$('tune-text').textContent = !r || !r.ok ? 'Kaydedilemedi.'
		: index === null ? name + ' varsayılan ayarlarına döndü.' : (index + 1) + '. adayın ayarları kaydedildi: ' + name + ' artık bu ayarlarla çalışır.';
	if (r && r.ok) $('tune-reset').disabled = index === null;
}

const PACK_TYPES = { png: 'image/png', webp: 'image/webp', bmp: 'image/bmp', gif: 'image/gif', avif: 'image/avif' };

/** Fills the training boxes from a test pack (.zip with ornekler/, hedefler/, yuz/). */
async function loadPack(file) {
	const text = $('tune-pack-text');
	try {
		text.textContent = 'Paket açılıyor…';
		const pack = sortPack(await readZip(await file.arrayBuffer()));
		if (!pack.images.length && !pack.faces.length) throw new Error('Pakette "ornekler" ya da "yuz" klasörü yok ya da içlerinde fotoğraf yok.');
		const fill = (id, list) => {
			if (!list.length) return; // an empty folder keeps what the box already has
			const box = new DataTransfer();
			for (const f of list.slice(0, 5)) {
				const ext = f.name.split('.').pop().toLowerCase();
				box.items.add(new File([f.bytes], f.name, { type: PACK_TYPES[ext] || 'image/jpeg' }));
			}
			$(id).files = box.files;
		};
		const s = pack.settings;
		if (s.mode === 'swap' || s.mode === 'expression') $('tune-mode').value = s.mode;
		if (s.expression && [...$('tune-expression').options].some((o) => o.value === s.expression)) $('tune-expression').value = s.expression;
		if (typeof s.hair === 'string') { // "style:colour", the same profile the face chip keeps
			const [style, colour] = s.hair.split(':');
			for (const [id, v] of [['hair-style', style], ['hair-colour', colour]]) {
				if (v && [...$(id).options].some((o) => o.value === v)) { $(id).value = v; $(id).dispatchEvent(new Event('change')); }
			}
		}
		if (Number.isFinite(s.trials)) $('tune-trials').value = String(Math.max(1, Math.min(40, Math.round(s.trials))));
		$('tune-mode').dispatchEvent(new Event('change'));
		fill('tune-images', pack.images);
		fill('tune-targets', pack.targets);
		fill('tune-face', pack.faces);
		showPairs();
		const over = ['images', 'targets', 'faces'].filter((k) => pack[k].length > 5);
		text.textContent = 'Paket yüklendi: ' + Math.min(5, pack.images.length) + ' örnek, ' + Math.min(5, pack.targets.length) + ' hedef, '
			+ Math.min(5, pack.faces.length) + ' yüz fotoğrafı.'
			+ (over.length ? ' Her kutuya en çok 5 dosya alındı, fazlası atlandı.' : '')
			+ (pack.skipped.length ? ' Atlanan dosyalar (klasörü ya da biçimi tanınmadı; HEIC okunamaz, JPG kullan): ' + pack.skipped.slice(0, 5).join(', ') + (pack.skipped.length > 5 ? '…' : '') : '')
			+ ($('tune-mode').value === 'swap' ? ' Saç profili: ' + (hairChoice() ? $('hair-style').selectedOptions[0].textContent + ', ' + $('hair-colour').selectedOptions[0].textContent : 'kendiliğinden (saçın tahmin edilir; paket.json "hair" ile ya da yüz fotoğrafının yanındaki "Saçın" seçimiyle belirleyebilirsin)') + '.' : '')
			+ (!pack.images.length ? ' Pakette örnek yok: değişecek fotoğrafları "Örnek fotoğraflar" kutusundan seç.' : '')
			+ ($('tune-mode').value === 'swap' && !pack.faces.length ? ' Uyarı: yüz değiştirme için "yuz" klasöründe selfie yok.' : '');
	} catch (e) {
		text.textContent = 'Paket yüklenemedi: ' + e.message;
	}
}

/** The chosen files, by name (so examples and targets pair up), as PNG blobs. */
async function pngFiles(input, most) {
	const files = [...input.files].sort((a, b) => a.name.localeCompare(b.name, 'tr', { numeric: true })).slice(0, most);
	const out = [];
	for (const f of files) {
		const canvas = await readPhoto(f);
		if (!canvas) throw new Error(f.name + ' okunamadı.');
		out.push([f.name, await new Promise((res) => canvas.toBlob(res, 'image/png'))]);
	}
	return out;
}

function showPairs() {
	const names = (input) => [...input.files].map((f) => f.name).sort((a, b) => a.localeCompare(b, 'tr', { numeric: true }));
	const images = names($('tune-images'));
	const targets = names($('tune-targets'));
	const n = Math.max(1, Math.min(40, parseInt($('tune-trials').value, 10) || 20));
	$('tune-pairs').textContent = !images.length ? ''
		: images.slice(0, 5).map((name, i) => (i + 1) + '. ' + name + (targets[i] ? ' → ' + targets[i] : '')).join(' · ')
			+ (targets.length && targets.length !== images.length ? ' · Uyarı: hedef sayısı örnek sayısıyla aynı değil.' : '')
			+ ' · Tahmini süre: ' + Math.round((n * 0.6 + 4 * 1.5) * Math.min(5, images.length)) + '-' + Math.round((n + 4 * 3) * Math.min(5, images.length)) + ' dakika (denemeler küçük boyutta; en iyi 3 ve şu anki ayar sonunda senin hızında bir kez daha yapılır).';
}

{
	const dialog = $('tune-dialog');
	const select = $('tune-expression');
	for (const [key, name] of EXPRESSIONS) {
		const o = document.createElement('option');
		o.value = key;
		o.textContent = name[0].toLocaleUpperCase('tr') + name.slice(1);
		select.appendChild(o);
	}
	const modeChanged = () => {
		const swap = $('tune-mode').value === 'swap';
		$('tune-face-box').hidden = !swap;
		$('tune-expression-box').hidden = swap;
	};
	$('tune-mode').addEventListener('change', async () => { modeChanged(); const s = await tuneStatus(); if (s) renderTuning(s); });
	for (const id of ['tune-images', 'tune-targets', 'tune-trials']) $(id).addEventListener('change', showPairs);
	$('tune-pack').addEventListener('change', () => { const f = $('tune-pack').files[0]; if (f) loadPack(f); });
	$('tune').addEventListener('click', async () => {
		modeChanged();
		dialog.showModal();
		const s = await tuneStatus();
		if (s) {
			if (s.running && s.mode) { $('tune-mode').value = s.mode; modeChanged(); }
			renderTuning(s);
		}
	});
	$('tune-close').addEventListener('click', () => dialog.close());
	$('tune-stop').addEventListener('click', async () => {
		$('tune-stop').disabled = true;
		$('tune-text').textContent = 'Eğitim durduruluyor…';
		await cancelLocal();
		refreshTuning();
	});
	$('tune-reset').addEventListener('click', () => chooseTuning($('tune-mode').value, null));
	$('tune-start').addEventListener('click', async () => {
		const text = $('tune-text');
		const mode = $('tune-mode').value;
		try {
			const images = await pngFiles($('tune-images'), 5);
			const targets = await pngFiles($('tune-targets'), 5);
			const faces = mode === 'swap' ? await pngFiles($('tune-face'), 5) : [];
			if (!images.length) throw new Error('En az bir örnek fotoğraf seç.');
			if (targets.length && targets.length !== images.length) throw new Error('Hedef sonuçlar örneklerle aynı sayıda olmalı (ya da hiç olmamalı).');
			if (mode === 'swap' && !faces.length) throw new Error('Yüz değiştirme eğitimi için yüz fotoğrafını seç.');
			const body = new FormData();
			body.append('mode', mode);
			body.append('trials', String(Math.max(1, Math.min(40, parseInt($('tune-trials').value, 10) || 20))));
			for (const [name, blob] of images) body.append('images', blob, name + '.png');
			for (const [name, blob] of targets) body.append('targets', blob, name + '.png');
			if (faces.length) body.append('face', faces[0][1], 'face.png');
			// the same hair profile a real swap sends: without it the redraw guesses the hair
			if (mode === 'swap' && hairChoice()) body.append('hair', hairChoice());
			for (const [name, blob] of faces.slice(1)) body.append('more', blob, name + '.png');
			if (mode === 'expression') body.append('expression', $('tune-expression').value);
			text.textContent = 'Başlatılıyor…';
			const r = await fetch(backendUrl() + '/api/tune', { method: 'POST', body });
			const j = await r.json().catch(() => null);
			if (!r.ok) throw new Error(j && j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : 'HTTP ' + r.status);
			refreshTuning();
		} catch (e) {
			text.textContent = 'Eğitim başlamadı: ' + e.message;
		}
	});
}

/* Araçlar: the upkeep buttons in one menu under the header. Each button keeps its own code (and
 * shows itself when its backend answers); this only opens and closes the menu and repeats the
 * update dot on the menu's button, in words for a screen reader too. */
{
	const toggle = $('tools-toggle');
	const menu = $('tools-menu');
	const open = (yes, focusBack = false) => {
		menu.hidden = !yes;
		toggle.setAttribute('aria-expanded', String(yes));
		if (yes) /** @type {HTMLElement | null} */ (menu.querySelector(':scope > :not([hidden])'))?.focus();
		else if (focusBack) toggle.focus();
	};
	toggle.addEventListener('click', () => open(menu.hidden));
	// Escape closes it (not while one of its windows is open: Escape closes that window first).
	document.addEventListener('keydown', (e) => {
		if (e.key === 'Escape' && !menu.hidden && !document.querySelector('dialog[open]')) open(false, true);
	});
	// A click elsewhere closes it; its windows sit over it, so their clicks do not.
	document.addEventListener('pointerdown', (e) => {
		const t = /** @type {Node} */ (e.target);
		if (!menu.hidden && !toggle.contains(t) && !menu.contains(t) && !document.querySelector('dialog[open]')) open(false);
	});
	const sync = () => {
		const fresh = !$('update-dot').hidden && !$('update').hidden;
		$('tools-dot').hidden = !fresh;
		toggle.setAttribute('aria-label', fresh ? 'Araçlar, yeni sürüm var' : 'Araçlar');
	};
	new MutationObserver(sync).observe(menu, { attributes: true, subtree: true, attributeFilter: ['hidden'] });
	sync();
}

/* Tema: Sistem follows the computer's light or dark setting; Koyu and Açık stay. Saved in this
 * browser; theme.js (in the head) sets the colours. */
{
	const KEY = 'meme_theme';
	const buttons = /** @type {HTMLButtonElement[]} */ ([...document.querySelectorAll('.theme-btn')]);
	const show = () => {
		let saved = null;
		try { saved = localStorage.getItem(KEY); } catch (e) { /* not saved: the system's */ }
		const choice = saved === 'light' || saved === 'dark' ? saved : 'system';
		for (const b of buttons) b.setAttribute('aria-pressed', String(b.dataset.themeChoice === choice));
	};
	for (const b of buttons) {
		b.addEventListener('click', () => {
			try {
				if (b.dataset.themeChoice === 'system') localStorage.removeItem(KEY);
				else localStorage.setItem(KEY, b.dataset.themeChoice || '');
			} catch (e) {
				say('Tema bu tarayıcıda kaydedilemedi.');
				return;
			}
			document.dispatchEvent(new Event('themechange'));
			show();
		});
	}
	show();
}
