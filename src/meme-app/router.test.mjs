// The request router's examples (npm test): each Turkish sentence is taken for
// the change it asks for, not for a whole-picture edit.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { route, faceFrom, swapSays, heard, wantsBrain, wantsErase, fromBrain, mergeCaption, recipeIn, capitals, localPlan, adjusted, keepsIn, visualIn } from './router.js';

test('a face is put on another person in the same photo, by where they stand', () => {
	assert.deepEqual(pick(route('soldaki adamın yüzünü sağdakine koy')), { tool: 'swap', from: 'left', to: 'right', both: false });
	assert.deepEqual(pick(route('sağdakinin suratını soldakine yapıştır')), { tool: 'swap', from: 'right', to: 'left', both: false });
	assert.deepEqual(pick(route('benim yüzümü ortadakine koy')), { tool: 'swap', from: null, to: 'middle', both: false });
	assert.equal(route('yüzlerini değiştir').both, true);
});

test('with several photos, places name the photos', () => {
	assert.deepEqual(faceFrom('soldaki adamın suratını sağdaki adamın suratına koy', 2), { from: 1, to: 2 });
	assert.deepEqual(faceFrom('üçüncü fotoğraftaki yüzü ilk fotoğrafa koy', 5), { from: 3, to: 1 });
	assert.deepEqual(faceFrom('sonuncudaki suratı ikinciye yapıştır', 4), { from: 4, to: 2 });
	// The dative names where the face goes, whatever comes first.
	assert.deepEqual(faceFrom('soldaki adamı sağdaki adamın suratına koyar mısın', 2), { from: 1, to: 2 });
	assert.deepEqual(faceFrom('sağdakini soldakinin yüzüne koy', 2), { from: 2, to: 1 });
	assert.deepEqual(faceFrom('ilk eklediğim fotoğraftaki yüzü ikinci eklediğim fotoğraftaki yüze ekle', 2), { from: 1, to: 2 });
	assert.deepEqual(faceFrom('ikinci fotoğraftaki adamın yüzünü birinci fotoğraftakine koy', 2), { from: 2, to: 1 });
	assert.deepEqual(pick(route('sağdakini soldakinin yüzüne koy')), { tool: 'swap', from: 'right', to: 'left', both: false });
});

test('a body change for the person named, stronger or lighter as asked', () => {
	const strong = route('sağdakini aşırı kaslı yap');
	const plain = route('kaslı yap');
	const light = route('biraz fit yap');
	assert.equal(strong.tool, 'body');
	assert.equal(strong.who, 'right');
	assert.equal(plain.who, null);
	assert.ok(strong.strength > plain.strength && light.strength < plain.strength);
	assert.ok(strong.strength <= 0.95);
	assert.match(plain.prompt, /^muscular/);  // the model is told in English what to draw
});

test('take back and try again are understood on their own', () => {
	assert.equal(route('geri al').tool, 'undo');
	assert.equal(route('bir daha').tool, 'repeat');
	assert.equal(route('tekrar dene').tool, 'repeat');
	assert.notEqual(route('arka planı tekrar mavi yap').tool, 'repeat');
});

test('other requests keep their tools', () => {
	assert.equal(route('arka planı uzay yap').tool, 'background');
	assert.equal(route('sağdakine güneş gözlüğü tak').tool, 'face');
	assert.equal(route('kış yap').tool, 'edit');
});

function pick(r) {
	return { tool: r.tool, from: r.from, to: r.to, both: r.both };
}

test('a feeling asked for changes the expression of the face named, more or less as asked', () => {
	const sleepy = route('sağdakini biraz uykulu yap');
	assert.deepEqual([sleepy.tool, sleepy.expression, sleepy.who, sleepy.level], ['expression', 'sleepy', 'right', 'less']);
	assert.equal(route('şaşkın yap').expression, 'surprised');
	assert.equal(route('kahkaha atsın').expression, 'laughing');  // not just a smile
	assert.equal(route('ağlayan yap').expression, 'crying');  // not just sad
	assert.equal(route('çok sinirli olsun').level, 'more');
	assert.equal(route('sadece arka planı mavi yap').tool, 'background');  // "sad" inside a word
	assert.equal(route('yakışıklı yap').tool, 'face');
});

test('only what the word rules cannot do goes to the brain', () => {
	const asks = (text, photo = true) => wantsBrain(text, photo ? route(text) : null);
	// Plain requests stay here, without the internet.
	for (const text of ['kaslı yap', 'yüzümü koy', 'geri al', 'bir daha', 'üstüne "GÜÇ BENDE" yaz', 'sağdakini uykulu yap']) {
		assert.equal(asks(text), false, text);
	}
	assert.equal(asks('bir kedi çiz', false), false);  // a picture made from words, as before
	// Several steps, ideas, questions, and what the rules did not understand go to the brain.
	for (const text of ['beni kaslı yap sonra üstüne yazı ekle', 'bu fotoğrafa komik bir yazı bul', 'şu an trend olan meme ne?', 'bunu düşünürken yap']) {
		assert.equal(asks(text), true, text);
	}
	assert.equal(asks('komik bir meme fikri ver', false), true);
});

test('a planned step runs like the same request typed', () => {
	assert.deepEqual(fromBrain({ tool: 'caption', top: 'ÜST', bottom: 'ALT' }).caption, 'ÜST | ALT');
	assert.equal(fromBrain({ tool: 'caption', bottom: 'ALT' }).caption, ' | ALT');  // the bottom only
	const typed = route('sağdakini uykulu yap');
	const planned = fromBrain({ tool: 'expression', expression: 'sleepy', who: 'right' });
	assert.deepEqual([planned.tool, planned.expression, planned.who], [typed.tool, typed.expression, typed.who]);
	// "Çok" makes it stronger, as typed.
	assert.ok(fromBrain({ tool: 'body', style: 'muscular', level: 'more' }).strength > fromBrain({ tool: 'body', style: 'muscular' }).strength);
	assert.equal(fromBrain({ tool: 'swap', both: true }).both, true);
	// Something it doesn't know, or a step missing what it needs, is not run.
	assert.equal(fromBrain({ tool: 'thought_bubble' }), null);
	assert.equal(fromBrain({ tool: 'hair' }), null);
	assert.equal(fromBrain({ tool: 'expression', expression: 'evil' }), null);
});

test('a caption after a caption replaces its line and keeps the other', () => {
	assert.equal(mergeCaption('ÜST', ' | ALT'), 'ÜST | ALT');
	assert.equal(mergeCaption('ESKİ | ALT', 'YENİ'), 'YENİ | ALT');
	assert.equal(mergeCaption('ÜST | ESKİ', ' | YENİ'), 'ÜST | YENİ');
	assert.equal(mergeCaption(null, 'İLK'), 'İLK');
});

test('a fixed look, a frame, a shape and two photos together are asked for in words', () => {
	assert.deepEqual([route('vhs yap').tool, route('vhs yap').effect], ['effect', 'vhs']);
	assert.equal(route('eski gazete gibi yap').effect, 'newspaper');
	assert.equal(route('siyah beyaz yap').effect, 'noir');
	assert.ok(route('çok kızart').strength > route('biraz kızart').strength);
	assert.equal(route('siyah çerçeve ekle').colour, 'black');
	assert.equal(route('instagram hikaye boyutu yap').ratio, '9:16');
	assert.equal(route('kare yap').ratio, '1:1');
	assert.deepEqual([route('önceki haliyle yan yana koy').tool, route('önceki haliyle yan yana koy').with], ['combine', 'previous']);
	assert.equal(route('eski haliyle alt alta koy').kind, 'stack');
	// Not taken for a look: a change of one part keeps its own tool.
	assert.equal(route('siyah beyaz takım elbise giydir').tool, 'clothes');
	assert.equal(route('aynadaki adamı kaslı yap').tool, 'body');
	assert.equal(wantsBrain('vhs yap', route('vhs yap')), false);
});

test('a planned before/after puts the first photo with the changed one, labelled', () => {
	const both = fromBrain({ tool: 'combine', kind: 'side_by_side', with: 'start', first: 'with', labels: ['ÖNCE', 'SONRA'] });
	assert.deepEqual([both.with, both.first, both.labels], ['start', 'with', ['ÖNCE', 'SONRA']]);
	assert.equal(fromBrain({ tool: 'effect', look: 'rainbow' }), null);
	assert.equal(fromBrain({ tool: 'ratio', ratio: '3:7' }), null);
});

test('a recipe is run by its name or another name for it', () => {
	const recipes = [{ name: 'Önce / Sonra', aliases: ['önce sonra'] }, { name: 'Pazartesi modu', aliases: ['pazartesi modu', 'pazartesi'] }];
	assert.equal(recipeIn('beni önce sonra yap', recipes).name, 'Önce / Sonra');
	assert.equal(recipeIn('PAZARTESİ MODU', recipes).name, 'Pazartesi modu');
	assert.equal(recipeIn('önce kaslı yap sonra yaz', recipes), null);
});

test('captions take Turkish capitals whatever the browser language, English ones stay English', () => {
	assert.equal(capitals('iyi akşamlar, bugün de mi pazartesi'), 'İYİ AKŞAMLAR, BUGÜN DE Mİ PAZARTESİ');
	assert.equal(capitals('izmir ılık'), 'İZMİR ILIK');
	assert.equal(capitals('bilgisayar mühendisi'), 'BİLGİSAYAR MÜHENDİSİ');
	assert.equal(capitals('this is fine'), 'THIS IS FINE');
	assert.equal(capitals('when the exam is tomorrow'), 'WHEN THE EXAM IS TOMORROW');
	assert.equal(capitals('expectation vs reality'), 'EXPECTATION VS REALITY');
	assert.equal(capitals('monster şart'), 'MONSTER ŞART');
	assert.equal(capitals('bir dakika'), 'BİR DAKİKA');
});

test('the key words are understood with a letter missing, extra or wrong, other words are left', () => {
	assert.deepEqual(faceFrom('soldakinin yüznü sağdakne koy'), { from: 1, to: 2 });
	assert.deepEqual(pick(route('soldakinin yüznü sağdakne koy')), { tool: 'swap', from: 'left', to: 'right', both: false });
	assert.equal(heard('sağdakini soldakine koy'), 'sagdakini soldakine koy');  // an ending, not a typo
	assert.equal(heard('bu yüzünden yüzde 50 kafesine'), 'bu yuzunden yuzde 50 kafesine');
});

test('a face swap says whose face goes where before it runs', () => {
	assert.equal(swapSays({ mode: 'swap' }, 1, 2, 2), '1. fotoğraftaki (soldaki) kişinin yüzü 2. fotoğraftaki (sağdaki) kişiye konuyor');
	assert.match(swapSays({ mode: 'head', person: 'middle' }, 3, 1, 3), /^3\. fotoğraftaki kişinin kafası 1\. fotoğrafta ortadakine/);
	assert.equal(swapSays({ mode: 'swap', samePhoto: true, sourcePerson: 'right', person: 'left' }), 'bu fotoğrafta sağdakinin yüzü soldakine konuyor');
});

test('the caption is erased where it is asked for; other things are erased only where painted', () => {
	assert.deepEqual([route('üstteki yazıyı sil').tool, route('üstteki yazıyı sil').where], ['erase', 'top']);
	assert.equal(route('alttaki yazıyı kaldır').where, 'bottom');
	assert.equal(route('yazıları temizle').where, 'all');
	assert.notEqual(route("yazıyı sil yerine 'tatil' yaz").tool, 'erase');  // both: the brain plans it
	assert.notEqual(route('kolunu kaldır').tool, 'erase');
	assert.equal(fromBrain({ tool: 'erase', where: 'bottom' }).where, 'bottom');
	assert.ok(wantsErase('bunu sil') && wantsErase('şunu silsene'));
	assert.ok(!wantsErase('kolunu kaldır') && !wantsErase('silah ekle'));
});

test('the words each meaning group adds take a request the rules missed to that group\'s tool', () => {
	const routes = JSON.parse(fs.readFileSync(new URL('../../backend/meaning.json', import.meta.url))).routes;
	const missed = 'bunu spor salonundan çıkmış gibi yap';
	assert.equal(route(missed).tool, 'edit');
	for (const [name, group] of Object.entries(routes)) {
		if (group.say) assert.notEqual(route(missed + ' ' + group.say).tool, 'edit', name);
	}
});

test('negative Turkish commands never become positive actions', () => {
	for (const text of ['kaslı yapma', 'yazıyı silme', 'gözlük ekleme', 'bunu değiştirme', 'bunu yapmak istemiyorum']) {
		assert.equal(route(text).tool, 'noop', text);
		assert.equal(wantsBrain(text, route(text)), false, text);
	}
	assert.equal(route('kaslı yapma, zayıf yap').tool, 'body');
	assert.match(route('kaslı yapma, zayıf yap').prompt, /^slim/);
	assert.equal(route('yazıyı silme, üstüne tatil yaz').tool, 'caption');
	assert.equal(wantsErase('bunu silme'), false);
	for (const text of ['geri alma', 'sakın kaslı yap', 'Sakın kaslı yapma', 'kaslı yapmaktan vazgeç', 'ne kaslı yap ne de yazı ekle',
		'ne kaslı ne zayıf yap', 'ne kaslı yap, ne yazı ekle', 'vazgeç', 'boş ver', 'vazgeçtim reis']) {
		assert.equal(route(text).tool, 'noop', text);
		assert.equal(wantsBrain(text, route(text)), false, text);
	}
	// What only looks like a refusal is done.
	assert.notEqual(route('sakin bir arka plan yap').tool, 'noop');  // calm, not "don't"
	assert.notEqual(route('kaslı yapmaktan vazgeçme').tool, 'noop');
	assert.equal(route('sakın yüzü bozma, kaslı yap').tool, 'body');
	assert.equal(route('kaslı yap sakın yüzü değiştirme').tool, 'body');
	assert.equal(route('ne kaslı ne zayıf yap, saçı sarı yap').tool, 'hair');
});

test('everyday sentences reach the tool they mean', () => {
	const said = {
		noop: ['çok güzel olmuş', 'sağol', 'süper olmuş eline sağlık', 'kalsın böyle', 'beğenmedim', 'kaydet'],
		undo: ['geri alsana', 'olmadı geri al', 'eski haline getir', 'bir önceki haline dön'],
		repeat: ['bir tane daha yap', 'bir kere daha dene'],
		swap: ['bu adamı benim kafam yap', 'benim yüzüm olsun bu adamda', 'yüzümü koy saçına dokunma'],
		body: ['vücut yap bana', 'kilo aldır', 'göbeğimi küçült', 'arka planı bozma kaslı yap'],
		face: ['çenemi keskinleştir', 'güzel yap'],
		sharpen: ['kaliteyi arttır', 'kalitesini yükselt', 'bulanıklığı gider', '4k yap'],
		effect: ['deep fry yap'],
		background: ['arka planı bulanıklaştır', 'çok güzel bir arka plan yap'],
		clothes: ['üstüne ceket ekle', 'harika bir takım elbise giydir'],
		caption: ['üste GÜÇ BENDE ekle', 'üstüne kalsın yaz', 'altına teşekkürler yaz'],
		combine: ['önceki haliyle yan yana koy'],
	};
	for (const [tool, texts] of Object.entries(said)) for (const text of texts) assert.equal(route(text).tool, tool, text);
	for (const [text, way] of [['çok abartmışsın', 'less'], ['fazla olmuş azalt', 'less'], ['güzel ama daha doğal olsun', 'less'],
		['az olmuş', 'more'], ['biraz daha abart', 'more']]) {
		assert.deepEqual([route(text).tool, route(text).way], ['adjust', way], text);
	}
	// Two commands without a comma: both are read. A swap keeps the hair by its own setting.
	assert.deepEqual(keepsIn('yüzü elleme arka planı değiştir'), { keep: ['face'], rest: 'arka planı değiştir' });
	assert.equal(keepsIn('yüzümü koy saçına dokunma').keep.length, 0);
	assert.equal(route('yüzümü koy saçına dokunma').keep_hair, true);
});

test('a caption that says "don\'t" is still a caption', () => {
	assert.equal(route('üstüne sakın yapma yaz').caption, 'sakın yapma');
	assert.equal(route('yaz: yapma').caption, 'yapma');
	assert.equal(route('üstüne "bunu yapma ve ekle" yaz').caption, 'bunu yapma ve ekle');
	assert.equal(route('kaslı yapma, üstüne "dur, yapma" yaz').caption, 'dur, yapma');
});

test('what is unclear is asked, with the request ready to be completed', () => {
	for (const [text, chosen] of [['diğerini kaslı yap', 'diğerini'], ['öbürünü zayıf yap', 'öbürünü'], ['onu da', 'onu da'],
		['sağdan ikinci kişiyi kaslı yap', 'sağdan ikinci'], ['yüzümü sağdan 2. kişiye koy', 'sağdan 2.']]) {
		const asked = route(text);
		assert.equal(asked.tool, 'clarify', text);
		assert.equal(asked.draft.slice(...asked.select), chosen, text);
		assert.equal(wantsBrain(text, asked), false, text);
	}
	for (const text of ['üstüne yaz', 'alta yazı ekle', 'kaslı yap ve üstüne yaz']) {
		const asked = route(text);
		assert.equal(asked.tool, 'clarify', text);
		assert.equal(localPlan(text), null, text);
		assert.equal(wantsBrain(text, asked), text.includes(' ve '), text);  // the brain may find a step's words
		// The words typed where the cursor waits make it a caption.
		const full = asked.draft.slice(0, asked.select[0]) + 'Merhaba' + asked.draft.slice(asked.select[1]);
		assert.match(full, /"Merhaba" yaz$/, text);
	}
	assert.equal(route('alta "Merhaba" yaz').caption, ' | Merhaba');
	assert.equal(route('soldan ikinci kişiyi kaslı yap').tool, 'body');
	assert.equal(route('üstüne diğeri yaz').tool, 'caption');
	assert.equal(route('diğer fotoğraftaki yüzü koy').tool, 'swap');
});

test('captions do not need quotes and keep the users exact words', () => {
	assert.deepEqual([route('üstüne Merhaba yaz').tool, route('üstüne Merhaba yaz').caption], ['caption', 'Merhaba']);
	assert.equal(route('alta GÜÇ BENDE yazsana').caption, ' | GÜÇ BENDE');
	assert.equal(route('üstüne yaz: İşte böyle').caption, 'İşte böyle');
	assert.equal(route('yaz: Küçük harfleri koru').caption, 'Küçük harfleri koru');
	assert.equal(route('üstüne yaz').tool, 'clarify');  // missing words: asked, not an empty caption
});

test('known multi-step Turkish commands become a local plan in the right order', () => {
	const plan = localPlan('kaslı yap ve üstüne GÜÇ BENDE yaz');
	assert.equal(plan.length, 2);
	assert.deepEqual([plan[0].tool, plan[1].tool, plan[1].caption], ['body', 'caption', 'GÜÇ BENDE']);
	assert.equal(wantsBrain('kaslı yap ve üstüne GÜÇ BENDE yaz', route('kaslı yap ve üstüne GÜÇ BENDE yaz')), false);
	const both = localPlan('hem kaslı hem yakışıklı yap');
	assert.deepEqual(both.map((step) => step.tool), ['body', 'face']);
	assert.equal(localPlan('siyah ve beyaz takım elbise giydir'), null);  // one look, not two commands
});

test('ordinals, follow-ups and intensity words are read as Turkish speakers say them', () => {
	assert.equal(route('soldan 2. kişiyi kaslı yap').who, '2');
	assert.equal(route('bunu geri al').tool, 'undo');
	assert.equal(route('önceki haline getir').tool, 'undo');
	assert.equal(route('farklı yap').tool, 'repeat');
	assert.equal(route('çok az sinirli yap').level, 'less');
	assert.equal(route('birazcık uykulu yap').level, 'less');
	assert.ok(route('çok fazla kızart').strength > route('kızart').strength);
});

test('an unquoted caption needs its place; a request for an idea is not written as it is', () => {
	assert.equal(route('üstüne Merhaba yaz').caption, 'Merhaba');
	assert.notEqual(route('komik bir şey yaz').tool, 'caption');
	assert.notEqual(route('bir şeyler yaz').tool, 'caption');
	assert.equal(route('üstüne "bunu yapma" yaz').caption, 'bunu yapma'); // the quote is not a "don't"
});

test('"daha hafif" and "daha güçlü" on their own redo the last change lighter or stronger', () => {
	for (const text of ['daha hafif', 'Bunu bir daha, ama daha hafif yap.', 'biraz daha yumuşak olsun']) {
		assert.deepEqual([route(text).tool, route(text).way], ['adjust', 'less'], text);
	}
	assert.deepEqual([route('daha güçlü olsun').tool, route('daha güçlü olsun').way], ['adjust', 'more']);
	assert.deepEqual([route('biraz daha').tool, route('biraz daha').same], ['adjust', true]);
	assert.equal(route('biraz daha kaslı yap').tool, 'body');
	assert.equal(route('aynısını yap').tool, 'repeat');
	assert.notEqual(route('aynısını sağdakine de yap').tool, 'repeat');  // someone else
	assert.equal(route('daha az kaslı yap').tool, 'body');  // names its own change
	assert.equal(route('bir daha').tool, 'repeat');
	assert.equal(localPlan('kaslı yap sonra daha hafif'), null);  // not a step of its own

	const body = route('kaslı yap');
	const lighter = adjusted(body, 'less');
	const stronger = adjusted(body, 'more');
	assert.ok(lighter.strength < body.strength && lighter.chest < body.chest);
	assert.ok(stronger.strength > body.strength && stronger.strength <= 0.95);
	let s = body;
	for (let i = 0; i < 20 && adjusted(s, 'less'); i++) s = adjusted(s, 'less');
	assert.ok(s.strength > 0 && adjusted(s, 'less') === null);  // never down to nothing, and says so
	const sad = route('üzgün yap');
	assert.equal(adjusted(sad, 'less').level, 'less');
	assert.equal(adjusted(adjusted(sad, 'more'), 'more'), null);  // already as strong as it goes
	assert.equal(adjusted(route('yüzümü koy'), 'less'), null);  // no knob: said plainly, not faked
});

test('what is to stay is split from what is to change, and the rest is routed as before', () => {
	assert.deepEqual(keepsIn('Bu fotoğraftaki adamı biraz daha kaslı yap ama yüzü aynen kalsın.'),
		{ keep: ['face'], rest: 'Bu fotoğraftaki adamı biraz daha kaslı yap' });
	const kept = keepsIn('arka plan aynı kalsın, kıyafeti değiştir');
	assert.deepEqual(kept.keep, ['background']);
	assert.equal(route(kept.rest).tool, 'clothes');  // was taken for a background change
	assert.deepEqual(keepsIn('kaslı yap ama yüzü değiştirme').keep, ['face']);
	assert.deepEqual(keepsIn('saçımı koru').keep, ['hair']);
	assert.equal(keepsIn('yüzü aynen kalsın').rest, '');
	for (const text of ['yüzümü koy', 'korkmuş yap', 'saçı kıvırcık yap', 'arka planı uzay yap']) {
		assert.deepEqual(keepsIn(text).keep, [], text);
	}
	assert.equal(route('korumayı bırak').tool, 'unkeep');
});

test('a face swap carries how the result should look, without the command words', () => {
	const said = route('yüzümü koy, doğal cilt dokusu olsun');
	assert.equal(said.tool, 'swap');
	assert.equal(said.mode, 'swap');
	assert.equal(said.edit_prompt, 'doğal cilt dokusu');
	assert.equal(route('kafamı koy yumuşak ışıklı olsun').edit_prompt, 'yumuşak ışıklı');
	// The command alone, with whose face and where: nothing for the model.
	for (const text of ['yüzümü koy', 'benim yüzümü ortadakine koy lütfen', 'soldaki adamın yüzünü sağdakine koy',
		'yüzümü saçımla birlikte koy', 'face swap', 'herkesin yüzüne benim yüzümü koy']) {
		assert.equal(visualIn(text), '', text);
		assert.equal(route(text).edit_prompt, undefined, text);
	}
	const placed = route('benim yüzümü ortadakine koy, sinematik ışık olsun');
	assert.deepEqual([placed.to, placed.mode, placed.edit_prompt], ['middle', 'swap', 'sinematik ışık']);
	// Paste and two faces trading places draw nothing: the words are kept to be said back.
	const pasted = route('yüzümü olduğu gibi koy, doğal ışık olsun');
	assert.deepEqual([pasted.mode, pasted.edit_prompt, pasted.unused_prompt], ['paste', undefined, 'doğal ışık']);
	assert.equal(route('yüzlerini değiştir, sinematik olsun').unused_prompt, 'sinematik');
	assert.equal(route('yüzümü koyma').tool, 'noop');
	assert.equal(route('yüzümü koyma, doğal ışık olsun').edit_prompt, undefined);
});

test('an expression or a look said after a face swap is its own step, with or without a comma', () => {
	for (const text of ['yüzümü koy hafif gülümsesin', 'Yüzümü saçımla birlikte koy, hafif gülümsesin.', 'yüzümü koy ve gülümsesin']) {
		const steps = localPlan(text);
		assert.deepEqual(steps.map((s) => s.tool), ['swap', 'expression'], text);
		assert.equal(steps[0].edit_prompt, undefined, text);  // never "gülümsesin" for the head model
		assert.equal(steps[1].expression, 'happy', text);
	}
	assert.equal(localPlan('yüzümü saçımla birlikte koy, hafif gülümsesin')[0].mode, 'head');
	assert.deepEqual(localPlan('yüzümü koy vhs yap').map((s) => s.tool), ['swap', 'effect']);
	assert.equal(localPlan('yüzümü koy'), null);
	assert.equal(localPlan('yüzümü koy, doğal cilt dokusu olsun'), null);  // one step, the look in it
	assert.equal(wantsBrain('yüzümü koy, doğal cilt dokusu olsun', route('yüzümü koy, doğal cilt dokusu olsun')), false);
});

test("the brain's face swap keeps its look only where a model draws", () => {
	assert.equal(fromBrain({ tool: 'swap', mode: 'head', edit_prompt: ' natural skin texture ' }).edit_prompt, 'natural skin texture');
	assert.equal(fromBrain({ tool: 'swap', mode: 'paste', edit_prompt: 'soft light' }).edit_prompt, undefined);
	assert.equal(fromBrain({ tool: 'swap', both: true, edit_prompt: 'soft light' }).edit_prompt, undefined);
	assert.equal(fromBrain({ tool: 'swap', edit_prompt: 'x'.repeat(500) }).edit_prompt.length, 200);
});

test('a head asked for in any of its words goes to the head swap, and the plan says so; a hat on the head does not', () => {
	for (const text of ['kafamı koy', 'başımı koy', 'başını değiştir', 'kellemi koy', 'kafa takası yap', 'yüzümü saçımla birlikte koy', 'kafamı sağdakine koy']) {
		const r = route(text);
		assert.equal(r.tool, 'swap', text);
		assert.equal(r.mode, 'head', text);
		assert.match(r.label, /^Kafa/, text);
	}
	assert.equal(route('yüzümü koy').mode, 'swap');
	assert.match(route('yüzümü koy').label, /^Yüz/);
	assert.notEqual(route('başına şapka koy').tool, 'swap');
	assert.notEqual(route('kafasına şapka koy').tool, 'swap');
	assert.equal(route('kafalarını değiştir').mode, 'head');
	assert.match(route('kafalarını değiştir').label, /^Kafalar/);
});

test('examples of a meme are looked up by the brain, with or without a photo, not drawn', () => {
	for (const text of ['şu memenin benzerini bul', 'drake memesine benzer örnekler bul', "reddit'te bu meme ile ilgili örnek ara",
		"youtube'da bu meme ile ilgili kaynak bul", 'bu örneklerden üçüncüsünü referans al', 'find similar memes']) {
		assert.equal(wantsBrain(text, null), true, text);
		assert.equal(wantsBrain(text, route(text)), true, text);
	}
	// Not a look-up: "bulanık" is not "bul", "arasına" not "ara", and a plain request stays here.
	assert.equal(wantsBrain('bulanık yap', null), false);
	assert.equal(wantsBrain('aralarına çizgi çek', null), false);
	assert.equal(wantsBrain('başına şapka koy', route('başına şapka koy')), false);
});

test('cleaning the hair\'s edge is its own tool, not a hair change', () => {
	for (const said of ['saçı düzelt', 'saçın kenarını temizle', 'saç pürüzlerini al', 'saçımı toparla']) {
		assert.equal(route(said).tool, 'hairfix', said);
	}
	for (const said of ['sarı saç yap', 'saçını kısa yap', 'saçını düz yap']) {
		assert.notEqual(route(said).tool, 'hairfix', said);
	}
});

test('"saçım kalsın" keeps the photo\'s hair in a face swap, not in a head swap', () => {
	for (const said of ['yüzümü koy saçım kalsın', 'yüzümü koy, saç değişmesin', 'yüzümü koy ama saçı değiştirme', 'yüzümü koy saçına dokunma']) {
		const got = route(said);
		assert.equal(got.tool, 'swap', said);
		assert.equal(got.mode, 'swap', said);
		assert.equal(got.keep_hair, true, said);
	}
	for (const said of ['yüzümü koy', 'kafamı koy saçım kalsın', 'yüzümü koy saçımla birlikte']) {
		assert.notEqual(route(said).keep_hair, true, said);
	}
	assert.equal(fromBrain({ tool: 'swap', keep_hair: true }).keep_hair, true);
	assert.notEqual(fromBrain({ tool: 'swap', mode: 'head', keep_hair: true }).keep_hair, true);
});

test('people named by number: mine goes on the one named, two named together trade faces', () => {
	for (const [said, to] of [['2. yüzü benimkiyle değiştir', '2'], ['2. kişinin yüzünü benim yüzümle değiştir', '2'],
		['soldakinin yüzünü benim yüzüm yap', 'left'], ['2. yüze benimkini koy', '2'], ['2. yüzü değiştir', '2']]) {
		assert.deepEqual(pick(route(said)), { tool: 'swap', from: null, to, both: false }, said);
		assert.equal(route(said).edit_prompt, undefined, said);
	}
	for (const said of ['1,2 yüz değiştir', '1 ve 2 yüz değiştir', '1. ve 2. yüzü değiştir', '1 2 yüz değiştir']) {
		const r = route(said);
		assert.deepEqual(pick(r), { tool: 'swap', from: '1', to: '2', both: true }, said);
		assert.equal(wantsBrain(said, r), false, said);  // "ve" joins the two people, not two requests
	}
	assert.deepEqual(pick(route('soldaki ve sağdaki yüzü değiştir')), { tool: 'swap', from: 'left', to: 'right', both: true });
	assert.equal(route('iki yüzü değiştir').both, true);
	assert.deepEqual(localPlan('1 ve 2 yüz değiştir sonra vhs yap').map((step) => step.tool), ['swap', 'effect']);
	assert.equal(route('1. ve 2. yüzü benimkiyle değiştir').tool, 'clarify');  // one face at a time
	// One person's face on the other, and a caption with the same words, stay as they were.
	assert.deepEqual(pick(route('2. yüzü 1. yüze koy')), { tool: 'swap', from: '2', to: '1', both: false });
	assert.equal(route('üstüne "1,2 yüz değiştir" yaz').caption, '1,2 yüz değiştir');
	// With several photos the numbers are photos; "mine" is the face photo already chosen.
	assert.deepEqual(faceFrom('1,2 yüz değiştir', 2), { from: 2, to: 1 });
	assert.equal(faceFrom('2. yüzü benimkiyle değiştir', 2), null);
});
