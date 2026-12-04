/*
 * AI menu: image generation and selection edits through the Python backend (backend/).
 *
 * The browser never sees the OpenAI key: it sends the picture, a mask and the prompt to the
 * backend, which calls the Images API.
 *
 * Edit flow: selection -> mask PNG (transparent = area to change) -> backend /api/edit ->
 * result added as a new layer. The model treats the mask only as guidance and may change
 * pixels outside it, so the new layer keeps only the pixels inside the selection; everything
 * outside it stays the original image underneath (client-side compositing).
 */
import app from './../../app.js';
import config from './../../config.js';
import Base_layers_class from './../../core/base-layers.js';
import Base_selection_class from './../../core/base-selection.js';
import Dialog_class from './../../libs/popup.js';
import alertify from './../../../../node_modules/alertifyjs/build/alertify.min.js';

const BACKEND_KEY = 'ai_backend_url';
const DEFAULT_BACKEND = location.protocol.startsWith('http') && location.port !== '8080' ? location.origin : 'http://localhost:8787';

/**
 * The API output size closest to the canvas's shape.
 *
 * @param {int} width
 * @param {int} height
 * @returns {string}
 */
export function choose_api_size(width, height) {
	var ratio = width / height;
	if (ratio > 1.2) return '1536x1024';
	if (ratio < 1 / 1.2) return '1024x1536';
	return '1024x1024';
}

/**
 * The selection clamped to the canvas, in whole pixels, or null when nothing is selected.
 *
 * @param {object} selection {x, y, width, height}, may have negative width/height
 * @param {int} width canvas width
 * @param {int} height canvas height
 * @returns {object|null}
 */
export function clamp_selection(selection, width, height) {
	if (!selection || selection.width === null || selection.height === null) return null;
	var x0 = Math.min(selection.x, selection.x + selection.width);
	var y0 = Math.min(selection.y, selection.y + selection.height);
	var x1 = Math.max(selection.x, selection.x + selection.width);
	var y1 = Math.max(selection.y, selection.y + selection.height);
	x0 = Math.max(0, Math.floor(x0));
	y0 = Math.max(0, Math.floor(y0));
	x1 = Math.min(width, Math.ceil(x1));
	y1 = Math.min(height, Math.ceil(y1));
	if (x1 - x0 < 1 || y1 - y0 < 1) return null;
	return {x: x0, y: y0, width: x1 - x0, height: y1 - y0};
}

class Ai_image_class {

	constructor() {
		this.Base_layers = new Base_layers_class();
		this.Base_selection = new Base_selection_class(this.Base_layers.ctx);
		this.POP = new Dialog_class();
		this.busy = false;
	}

	backend_url() {
		var url = null;
		try {
			url = localStorage.getItem(BACKEND_KEY);
		} catch (e) {
			url = null;
		}
		return (url || DEFAULT_BACKEND).replace(/\/+$/, '');
	}

	settings() {
		var _this = this;
		this.POP.show({
			title: 'AI Settings',
			params: [
				{name: 'url', title: 'Backend URL:', value: this.backend_url()},
			],
			on_finish: function (params) {
				var url = String(params.url || '').trim();
				if (url !== '' && !/^https?:\/\//.test(url)) {
					alertify.error('The backend URL must start with http:// or https://');
					return;
				}
				try {
					if (url === '') localStorage.removeItem(BACKEND_KEY);
					else localStorage.setItem(BACKEND_KEY, url);
				} catch (e) {
					alertify.error('Could not save the setting in this browser.');
					return;
				}
				_this.check_backend();
			},
		});
	}

	/** Tells the user whether the backend answers and has a key. */
	async check_backend() {
		try {
			var r = await fetch(this.backend_url() + '/api/health');
			var j = await r.json();
			var ready = j.ready === undefined ? j.key_configured : j.ready;
			var where = j.provider === 'local' ? ' on this computer, ' + j.device : '';
			if (ready) alertify.success('AI backend ready (' + j.model + where + ').');
			else if (j.provider === 'local') alertify.warning('AI backend answers, but the local AI packages are not installed: run setup_local_ai.py.');
			else alertify.warning('AI backend answers, but OPENAI_API_KEY is not set in backend/.env.');
		} catch (e) {
			alertify.error('AI backend not reachable at ' + this.backend_url());
		}
	}

	generate() {
		var _this = this;
		this.POP.show({
			title: 'Generate Image',
			params: [
				{name: 'prompt', title: 'Describe the image:', type: 'textarea', value: ''},
			],
			on_finish: function (params) {
				_this.generate_handler(params);
			},
		});
	}

	async generate_handler(params) {
		var prompt = String(params.prompt || '').trim();
		if (prompt === '') {
			alertify.error('Type a description first.');
			return;
		}
		var size = choose_api_size(config.WIDTH, config.HEIGHT);
		var b64 = await this.request('/api/generate', {
			method: 'POST',
			headers: {'Content-Type': 'application/json'},
			body: JSON.stringify({prompt: prompt, size: size}),
		});
		if (b64 === null) return;
		var img = await this.load_image('data:image/png;base64,' + b64);
		if (img === null) return;

		// Fit inside the canvas, keeping the generated image's proportions.
		var scale = Math.min(config.WIDTH / img.width, config.HEIGHT / img.height);
		var w = Math.max(1, Math.round(img.width * scale));
		var h = Math.max(1, Math.round(img.height * scale));
		var canvas = document.createElement('canvas');
		canvas.width = w;
		canvas.height = h;
		canvas.getContext('2d').drawImage(img, 0, 0, w, h);
		this.insert_layer('AI: ' + prompt, canvas, Math.round((config.WIDTH - w) / 2), Math.round((config.HEIGHT - h) / 2));
	}

	edit() {
		var _this = this;
		var area = this.edit_area();
		if (area === null) {
			alertify.error('Select an area with the Selection tool first.');
			return;
		}
		this.POP.show({
			title: 'Edit Selection with AI',
			params: [
				{name: 'prompt', title: 'What should change in the selection?', type: 'textarea', value: ''},
			],
			on_finish: function (params) {
				_this.edit_handler(params, area);
			},
		});
	}

	/** The selected rectangle on the canvas, or null without a selection. */
	edit_area() {
		if (config.TOOL.name != 'selection') return null;
		return clamp_selection(this.Base_selection.get_selection(), config.WIDTH, config.HEIGHT);
	}

	async edit_handler(params, area) {
		var prompt = String(params.prompt || '').trim();
		if (prompt === '') {
			alertify.error('Type what should change first.');
			return;
		}
		var W = config.WIDTH;
		var H = config.HEIGHT;

		// The visible picture, all layers merged.
		var source = document.createElement('canvas');
		source.width = W;
		source.height = H;
		this.Base_layers.convert_layers_to_canvas(source.getContext('2d'), null, false);

		// Opaque everywhere except the selection, which is fully transparent (= edit here).
		var mask = document.createElement('canvas');
		mask.width = W;
		mask.height = H;
		var mctx = mask.getContext('2d');
		mctx.fillStyle = '#000';
		mctx.fillRect(0, 0, W, H);
		mctx.clearRect(area.x, area.y, area.width, area.height);

		var form = new FormData();
		form.append('prompt', prompt);
		form.append('size', choose_api_size(W, H));
		form.append('image', await this.to_blob(source), 'image.png');
		form.append('mask', await this.to_blob(mask), 'mask.png');

		var b64 = await this.request('/api/edit', {method: 'POST', body: form});
		if (b64 === null) return;
		var img = await this.load_image('data:image/png;base64,' + b64);
		if (img === null) return;

		// Keep only the selection from the result; outside it the original layers show.
		var result = document.createElement('canvas');
		result.width = W;
		result.height = H;
		var rctx = result.getContext('2d');
		rctx.save();
		rctx.beginPath();
		rctx.rect(area.x, area.y, area.width, area.height);
		rctx.clip();
		rctx.drawImage(img, 0, 0, W, H);
		rctx.restore();
		this.insert_layer('AI edit: ' + prompt, result, 0, 0);
	}

	/**
	 * Calls the backend and returns the base64 PNG, or null after telling the user what failed.
	 */
	async request(path, options) {
		if (this.busy) {
			alertify.warning('An AI request is already running.');
			return null;
		}
		this.busy = true;
		var notice = alertify.message('Working with AI…', 0);
		try {
			var r = await fetch(this.backend_url() + path, options);
			var j = null;
			try {
				j = await r.json();
			} catch (e) {
				j = null;
			}
			if (!r.ok) {
				var detail = j && j.detail ? (typeof j.detail == 'string' ? j.detail : JSON.stringify(j.detail)) : ('HTTP ' + r.status);
				alertify.error('AI request failed: ' + detail);
				return null;
			}
			if (!j || !j.image) {
				alertify.error('AI request failed: no image in the answer.');
				return null;
			}
			return j.image;
		} catch (e) {
			alertify.error('AI backend not reachable at ' + this.backend_url() + '. Is it running?');
			return null;
		} finally {
			notice.dismiss();
			this.busy = false;
		}
	}

	load_image(src) {
		return new Promise(function (resolve) {
			var img = new Image();
			img.onload = function () { resolve(img); };
			img.onerror = function () {
				alertify.error('The AI answer is not a readable image.');
				resolve(null);
			};
			img.src = src;
		});
	}

	to_blob(canvas) {
		return new Promise(function (resolve) {
			canvas.toBlob(resolve, 'image/png');
		});
	}

	insert_layer(name, canvas, x, y) {
		if (name.length > 60) name = name.substring(0, 57) + '...';
		app.State.do_action(
			new app.Actions.Insert_layer_action({
				name: name,
				type: 'image',
				data: canvas.toDataURL('image/png'),
				x: x,
				y: y,
				width: canvas.width,
				height: canvas.height,
				width_original: canvas.width,
				height_original: canvas.height,
			})
		);
		alertify.success('AI result added as a new layer.');
	}
}

export default Ai_image_class;
