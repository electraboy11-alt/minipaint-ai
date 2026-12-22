/* Eğitim modu (backend /api/tune, tuning.py): a feature's settings tried on the user's
 * examples, the best three shown, the chosen one kept as that feature's defaults. */
import { readZip, sortPack } from './pack.js';
import { EXPRESSIONS } from './router.js';

const $ = (id) => document.getElementById(id);

/** Sets the window up; returns showTuning (shown once the local AI answers). */
export function setupTuning({ backendUrl, cancelLocal, hairChoice, readPhoto }) {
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

	return showTuning;
}
