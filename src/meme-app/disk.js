/* Disk: what the AI downloads take on the computer (backend /api/disk), and cleaning what can
 * be had again or is never read. Models the app uses have no delete button. */
const $ = (id) => document.getElementById(id);

export function setupDisk(backendUrl) {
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
