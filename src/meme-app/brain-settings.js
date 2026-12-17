/* Beyin: turns the brain on or off and keeps its Gemini key (backend /api/brain/settings);
 * the key is typed in here once and kept by the backend only. */
const $ = (id) => document.getElementById(id);

/** setBrain(on, pausedUntil) keeps the brain's state in meme.js, which asks it. */
export function setupBrainSettings({ backendUrl, copyText, savedRequests, REQUESTS_KEY, setBrain }) {
	const button = $('brain');
	const dialog = $('brain-dialog');
	const text = $('brain-text');
	const keyInput = $('brain-key');
	const modelInput = $('brain-model');
	const onBox = $('brain-on');
	const save = $('brain-save');

	function render(s) {
		const on = !!(s && s.enabled);
		setBrain(on, s && s.paused && s.paused.seconds > 0 ? Date.now() + s.paused.seconds * 1000 : 0);
		$('brain-state').textContent = on ? 'açık' : 'kapalı';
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
