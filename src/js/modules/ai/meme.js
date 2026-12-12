/*
 * AI > Meme Caption...: classic meme captions. The top and/or bottom caption becomes a
 * centred text layer across the image, in capitals, white with a black outline, at the largest
 * size that fits (no word broken across lines). Both stay ordinary text layers, so the Text
 * tool can change them afterwards. One Undo removes both.
 */
import app from './../../app.js';
import config from './../../config.js';
import Dialog_class from './../../libs/popup.js';
import alertify from './../../../../node_modules/alertifyjs/build/alertify.min.js';

import { LINE_HEIGHT, MAX_BOX_SHARE, MAX_SIZE_SHARE, fit_caption } from './../../libs/meme-fit.js';

class Ai_meme_class {

	constructor() {
		this.POP = new Dialog_class();
	}

	meme() {
		var _this = this;
		var fonts = Array.from(new Set(['Impact'].concat(config.FONTS)));
		this.POP.show({
			title: 'Meme Caption',
			params: [
				{name: 'top', title: 'Top text:', type: 'textarea', value: ''},
				{name: 'bottom', title: 'Bottom text:', type: 'textarea', value: ''},
				{name: 'font', title: 'Font:', value: 'Impact', values: fonts},
				{name: 'fill', title: 'Text color:', type: 'color', value: '#ffffff'},
				{name: 'outline', title: 'Outline color:', type: 'color', value: '#000000'},
				{name: 'caps', title: 'All capitals:', value: true},
			],
			on_finish: function (params) {
				_this.meme_handler(params);
			},
		});
	}

	meme_handler(params) {
		var caps = params.caps !== false;
		var clean = function (v) {
			var t = String(v || '').trim();
			if (!caps) return t;
			try {
				return t.toLocaleUpperCase(navigator.language || undefined);
			} catch (e) {
				return t.toUpperCase();
			}
		};
		var captions = [['top', clean(params.top)], ['bottom', clean(params.bottom)]].filter(function (c) { return c[1] !== ''; });
		if (captions.length === 0) {
			alertify.error('Type a top or a bottom caption.');
			return;
		}
		var family = String(params.font || 'Impact');
		var fill = params.fill || '#ffffff';
		var outline = params.outline || '#000000';

		var W = config.WIDTH;
		var H = config.HEIGHT;
		var margin = Math.max(2, Math.round(Math.min(W, H) * 0.03));
		var box_w = Math.max(1, W - 2 * margin);
		var box_h = Math.max(1, H * MAX_BOX_SHARE);
		var ctx = document.createElement('canvas').getContext('2d');
		var measure_at = function (size) {
			ctx.font = 'bold ' + size + 'px "' + family + '"';
			return function (s) { return ctx.measureText(s).width; };
		};

		var actions = [];
		for (var i = 0; i < captions.length; i++) {
			var edge = captions[i][0];
			var text = captions[i][1];
			var fit = fit_caption(text, box_w, box_h, Math.round(H * MAX_SIZE_SHARE), measure_at);
			var height = Math.ceil(fit.lines.length * fit.size * LINE_HEIGHT);
			var y = edge === 'top' ? margin : Math.max(0, H - margin - height);
			var meta = {
				family: family,
				size: fit.size,
				bold: true,
				italic: false,
				fill_color: fill,
				stroke_color: outline,
				stroke_size: Math.max(1, Math.round(fit.size / 20)),
				leading: 0,
			};
			actions.push(new app.Actions.Insert_layer_action({
				name: (edge === 'top' ? 'Top: ' : 'Bottom: ') + text.substring(0, 40),
				type: 'text',
				x: margin,
				y: y,
				width: box_w,
				height: height,
				color: fill,
				render_function: ['text', 'render'],
				data: fit.lines.map(function (line) { return [{text: line, meta: Object.assign({}, meta)}]; }),
				params: {
					boundary: 'box',
					kerning: 'metrics',
					halign: 'center',
					valign: 'top',
					text_direction: 'ltr',
					wrap_direction: 'ttb',
					wrap: 'word',
				},
			}, false));
		}
		app.State.do_action(new app.Actions.Bundle_action('meme_caption', 'Meme Caption', actions));
	}
}

export default Ai_meme_class;
