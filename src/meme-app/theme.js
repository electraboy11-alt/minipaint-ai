// The colour theme, set on <html data-theme> before the page is drawn (a plain script in the
// head, so a light page never flashes dark). The choice is "light", "dark" or, when nothing is
// saved, the system's; meme.js saves a new choice and sends "themechange".
(() => {
	const KEY = 'meme_theme';
	const light = window.matchMedia('(prefers-color-scheme: light)');
	const apply = () => {
		let choice = null;
		try { choice = localStorage.getItem(KEY); } catch (e) { /* storage off: follow the system */ }
		const theme = choice === 'light' || choice === 'dark' ? choice : (light.matches ? 'light' : 'dark');
		document.documentElement.dataset.theme = theme;
	};
	apply();
	light.addEventListener('change', apply);
	document.addEventListener('themechange', apply);
})();
