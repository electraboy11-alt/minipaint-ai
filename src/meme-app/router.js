/*
 * Picks the tool for a message about a photo, so each kind of request gets the treatment that
 * suits it instead of one model doing everything:
 *
 *   caption     'üstüne "GÜÇ BENDE" yaz'   text drawn with a real font (no AI)
 *   background  'arka planı uzay yap'      everything but the person is repainted
 *   clothes     'takım elbise giydir'      the body below the face is repainted, strongly
 *   hair        'sarı saç yap'             the hair above the face
 *   face        'güneş gözlüğü tak'        the face, a little (identity kept)
 *   body        'kaslı yap'                bare skin and outline below the face; clothes keep their print
 *   swap        'yüzümü koy', 'face swap'  another photo's face put on the person (asks for that photo)
 *   sharpen     'netleştir', 'hd yap'      the whole photo redrawn sharper by a super-resolution network
 *   fix         'düzelt', 'rötuş yap'      the body, lightly: crooked or melted parts straightened
 *   edit        'kış yap', anything else   the whole picture, by the instruction editor
 *
 * The rules are word lists, Turkish (with or without Turkish letters) and English; the order
 * matters ("arka planı uzay yap" is about the background, not a character). Character modes
 * (Büyücü, Mogger King, ...) are matched by name before this.
 */

/** Lower case by Turkish rules, Turkish letters folded to plain ones: "Kaslı" -> "kasli". */
export function fold(text) {
	let t;
	try { t = text.toLocaleLowerCase('tr'); } catch (e) { t = text.toLowerCase(); }
	return t.replace(/[çğıöşü]/g, (c) => ({ ç: 'c', ğ: 'g', ı: 'i', ö: 'o', ş: 's', ü: 'u' })[c]).replace(/i̇/g, 'i');
}

const has = (words) => new RegExp('(^|[^a-z])(' + words.join('|') + ')', 'i');

const BACKGROUND = has(['arka ?plan', 'arkada', 'arkasi', 'arkasina', 'arkaya', 'background', 'backdrop', 'mekan', 'ortam']);
const CLOTHES = has(['tisort', 't-shirt', 'tshirt', 'gomlek', 'ceket', 'kazak', 'elbise', 'takim', 'kiyafet', 'giydir', 'giysi', 'hoodie', 'forma', 'mont', 'palto', 'kostum', 'shirt', 'suit', 'jacket', 'dress', 'outfit', 'wearing']);
const HAIR = has(['sac', 'kel\\b', 'percem', 'hair', 'bald', 'kafasina sapka', 'sapka']);
const FACE_THING = has(['gozlu', 'sakal', 'biyi', 'makyaj', 'kupe', 'glasses', 'sunglasses', 'beard', 'mustache', 'makeup']);
const FACE_LOOK = has(['yakisikli', 'guzel', 'cekici', 'genc', 'yasli', 'gulumse', 'gulen', 'handsome', 'beautiful', 'younger', 'older', 'smile', 'jawline', 'cene']);
const BODY = has(['gogus', 'chest', 'kasl', 'kas\\b', 'fit\\b', 'zayif', 'sisman', 'gobek', 'karin', 'omuz', 'pazu', 'dovme', 'muscular', 'muscle', 'abs\\b', 'biceps', 'shoulder', 'tattoo', 'slim', 'fat\\b']);
// A muscles change: the chest gets its own step after the arms (see meme.js chestRequest).
const MUSCLES = has(['gogus', 'chest', 'pec', 'kasl', 'kas\\b', 'fit\\b', 'pazu', 'muscular', 'muscle', 'abs\\b', 'biceps']);
const SWAP = has(['surat ?degis', 'suratini', 'suratimi', 'suratlari', 'yuz ?degis', 'yuzleri ?degis', 'yuzunu ?degis', 'yuzumu', 'yuzunu koy', 'yuzunu yapistir', 'yuzu uyarla', 'yuzu oldugu gibi', 'kafasini koy', 'kafami koy', 'yuz ?takas', 'kafa ?degis', 'kafami', 'kafasini', 'sacimla birlikte', 'head ?swap', 'face ?swap', 'swap (the )?face']);
// "X'in yüzünü/suratını ... koy/yapıştır/yerleştir": a face put somewhere.
const PUT_FACE = /(yuzunu|yuzumu|yuzu|suratini|suratimi|surati|kafasini|kafami|kafayi)[^.!?]*(koy|yapistir|yerlestir|gecir|tak|degistir|aktar)|\bput (the |his |her |my )?\S* ?(face|head)/;
// Which of the two photos the face comes from: the first (shown on the left) or the second.
const FIRST = '(soldaki|sol taraf|soldan|ilk|birinci|1\\.|left|first)';
const SECOND = '(sagdaki|sag taraf|sagdan|ikinci|sonraki|2\\.|right|second)';
const SOURCE = /(yuzu|suratini|suratimi|surati|kafasini|kafami|kafayi|face|head)/;

/** 'first' or 'second': the photo whose face is wanted, by "soldaki ... suratını ..."; null when
 * the text does not say (the second photo is the face then). */
export function faceFrom(text) {
	const t = fold(text);
	const at = t.search(SOURCE);
	if (at < 0) return null;
	// The side named last before the face word ("soldaki adamın suratını").
	const before = t.slice(0, at);
	const near = (side) => { const m = [...before.matchAll(new RegExp('(^|[^a-z])' + side, 'g'))]; return m.length ? m[m.length - 1].index : -1; };
	const first = near(FIRST);
	const second = near(SECOND);
	if (first < 0 && second < 0) {
		// "sağdakine soldakinin yüzünü koy": only the target named before -> the other one.
		return null;
	}
	return first > second ? 'first' : 'second';
}

// "herkesin" / "tüm yüzler": every face in the photo, not only the biggest.
// "olduğu gibi koy": the other face itself, not its identity drawn into this one.
const PASTE = has(['oldugu gibi', 'komple', 'aynen', 'yapistir', 'as it is', 'paste']);
// "kafamı koy", "saçımla birlikte": the whole head, hair and face.
const HEAD = has(['kafa', 'sacimla', 'sac dahil', 'saciyla', 'head ?swap', 'with (my )?hair']);
const EVERYONE = has(['herkes', 'hepsi', 'tum yuz', 'butun yuz', 'every', 'all faces']);
const SHARPEN = has(['netlestir', 'keskinlestir', 'net yap', 'daha net', 'netlik', 'hd yap', 'hd\\b', 'kaliteli yap', 'kaliteyi artir', 'cozunurluk', 'upscale', 'sharpen', 'sharper', 'enhance']);
const FIX = has(['duzelt', 'rotus', 'gercekci', 'dogal yap', 'fix', 'retouch']);
const QUOTED = /["“”«»]([^"“”«»]+)["“”«»]/;
const WRITE = has(['yaz', 'ekle', 'write', 'caption']);
const BOTTOM = has(['alt', 'alta', 'altina', 'asagi', 'bottom']);

const PHOTO = ', photorealistic, natural lighting, sharp focus';

/**
 * The tool for `text` about a photo: { tool, area, strength, label, prompt } or, for a caption,
 * { tool: 'caption', caption: 'top | bottom', label }. `edit` means the whole picture.
 */
export function route(text) {
	const t = fold(text);
	const quoted = text.match(QUOTED);
	if (quoted && WRITE.test(t)) {
		const words = quoted[1].trim();
		return { tool: 'caption', caption: BOTTOM.test(t) ? ' | ' + words : words, label: 'Yazı ekleniyor' };
	}
	if (SWAP.test(t) || PUT_FACE.test(t)) {
		return { tool: 'swap', everyone: EVERYONE.test(t), mode: HEAD.test(t) ? 'head' : PASTE.test(t) ? 'paste' : 'swap', label: 'Yüz değiştiriliyor' };
	}
	if (SHARPEN.test(t)) {
		return { tool: 'sharpen', label: 'Netleştiriliyor: yapay zekâ eksik pikselleri çiziyor' };
	}
	if (BACKGROUND.test(t)) {
		return { tool: 'background', area: 'background', strength: 1.0, prompt: text + ', background scenery' + PHOTO, label: 'Arka plan değişiyor, kişi aynı kalır' };
	}
	if (CLOTHES.test(t)) {
		return { tool: 'clothes', area: 'body', strength: 0.95, prompt: text + PHOTO, label: 'Kıyafet değişiyor, yüz ve arka plan aynı kalır' };
	}
	if (HAIR.test(t)) {
		return { tool: 'hair', area: 'hair', strength: 0.85, prompt: text + PHOTO, label: 'Saç değişiyor, yüz aynı kalır' };
	}
	if (FACE_THING.test(t)) {
		return { tool: 'face', area: 'face', strength: 0.75, prompt: text + PHOTO, label: 'Yüze ekleniyor' };
	}
	if (FACE_LOOK.test(t)) {
		return { tool: 'face', area: 'face', strength: 0.4, prompt: text + PHOTO, label: 'Yüz biraz değişiyor, kişi tanınır kalır' };
	}
	if (BODY.test(t)) {
		return { tool: 'body', area: 'muscles', strength: 0.8, chest: MUSCLES.test(t) ? 0.55 : 0, prompt: text + ', smooth clean skin, same clothes' + PHOTO, label: 'Vücut değişiyor, yüz ve arka plan aynı kalır' };
	}
	if (FIX.test(t)) {
		return { tool: 'fix', area: 'muscles', strength: 0.35, prompt: 'high quality photo, natural skin texture, correct anatomy, natural proportions' + PHOTO, label: 'Rötuş: vücuttaki eğrilikler düzeltiliyor, yüz ve arka plan aynı kalır' };
	}
	return { tool: 'edit', label: '' };
}
