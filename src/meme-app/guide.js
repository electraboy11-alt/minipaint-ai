// The first-use guide: three steps, shown once on the first start (and again from "Nasıl
// kullanılır?" on the first screen). What each step says must match what the app does.

export const GUIDE_KEY = 'guide_seen';

export const STEPS = [
	{
		title: 'Fotoğraf ekle',
		text: 'Alttaki + düğmesiyle ya da kopyaladığın fotoğrafı Ctrl+V ile yapıştırarak bir meme veya fotoğraf ekle. '
			+ 'Yüz değiştireceksen “+ Yüz fotoğrafı” ile yüzü gelecek kişinin fotoğrafını da ekle: '
			+ 'önden çekilmiş, aydınlık bir fotoğraf en iyi sonucu verir.',
	},
	{
		title: 'Ne istediğini yaz',
		text: 'Kutuya düz Türkçe yaz: “yüzümü koy”, “kafamı koy”, “üstteki yazıyı sil”, “kaslı yap”. '
			+ 'Meme yazısı için Aa düğmesine bas ve “Üst yazı | Alt yazı” yaz. '
			+ 'Beğenmezsen “bir daha”, “daha hafif” ya da “geri al” de.',
	},
	{
		title: 'Sonucu kaydet',
		text: 'Sonucun altındaki İndir ile kaydet; “Bununla devam et” ile sonucun üstünde çalışmaya devam et. '
			+ 'Fotoğrafların bu bilgisayarda işlenir, hiçbir yere yüklenmez.',
	},
];

/**
 * The step shown after `step` when moving by `by` (+1 next, -1 back), held to the steps.
 * @param {number} step
 * @param {number} by
 * @returns {number}
 */
export function stepAfter(step, by) {
	return Math.min(STEPS.length - 1, Math.max(0, step + by));
}
