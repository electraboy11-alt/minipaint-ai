/* Güncelle: downloads the newest version of the app from GitHub and restarts it (backend
 * /api/update). The GitHub token is typed in here once and kept by the backend only. */
const $ = (id) => document.getElementById(id);

export function setupUpdate(backendUrl) {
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
