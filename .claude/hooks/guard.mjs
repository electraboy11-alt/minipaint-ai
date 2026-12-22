// Before Claude uses a tool: backend/.env (the API keys) is never read or changed, and the jobs that
// load models or run for long (setup, training, the exam, parallel tests) wait for the user's yes.
// The keys file: denied. Heavy jobs: asked (the user can allow one in the prompt).
import { readFileSync } from 'node:fs';

let input = {};
try { input = JSON.parse(readFileSync(0, 'utf8') || '{}'); } catch { process.exit(0); }
const tool = input.tool_name || '';
const args = input.tool_input || {};

// ".env" as a file name (backend/.env, .\backend\.env, "D:\...\.env"), not .env.example, .venv or process.env.
const KEYS = /(^|[\s'"=/\\:<>])\.env(?![\w.-])/;
const HEAVY = [
	[/setup_local_ai\.py|Yerel-Yapay-Zeka-Kur/i, 'yerel yapay zekâ kurulumu (modelleri indirir ve yükler)'],
	[/meaning\.py[^|;&]*--check/, 'anlam modeli denetimi (model yükler)'],
	[/\b(tuning\.run|exam\.run|warm_up)\s*\(/, 'eğitim, beyin sınavı ya da modelleri ısıtma'],
	[/python[^|;&\n]*\s(exam|tuning|setup_local_ai)\.py/, 'eğitim ya da beyin sınavı betiği'],
	[/pytest[^|;&\n]*\s-n\s*(\d|auto)/, 'paralel testler (iki işlem aynı anda model yükleyebilir)'],
];

function decide(decision, reason) {
	process.stdout.write(JSON.stringify({ hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: decision, permissionDecisionReason: reason } }));
	process.exit(0);
}

const paths = [args.file_path, args.path, args.notebook_path, args.pattern && tool === 'Glob' ? args.pattern : null].filter(Boolean);
if (paths.some((p) => KEYS.test(' ' + String(p)))) {
	decide('deny', 'backend/.env API anahtarlarını tutar; Claude onu okumaz ve değiştirmez (CLAUDE.md). Bir ayar gerekiyorsa kullanıcıdan kendisinin yazmasını iste.');
}
if (tool === 'Bash' || tool === 'PowerShell') {
	const cmd = String(args.command || '');
	if (KEYS.test(cmd)) {
		decide('deny', 'Bu komut backend/.env dosyasına dokunuyor; Claude anahtar dosyasını okumaz ve değiştirmez (CLAUDE.md).');
	}
	const heavy = HEAVY.find(([re]) => re.test(cmd));
	if (heavy) {
		decide('ask', `Ağır iş: ${heavy[1]}. 8 GB RAM'li bilgisayarı dondurabilir; yalnızca kullanıcı onaylarsa çalıştır.`);
	}
}
