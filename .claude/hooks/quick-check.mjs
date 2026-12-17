// After Claude edits a file: a quick check that loads no model. JS under src/meme-app: npm test;
// backend/*.py: a syntax check. Failures go back to Claude (exit 2), which then fixes them.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';

const root = process.env.CLAUDE_PROJECT_DIR || process.cwd();
let input = {};
try { input = JSON.parse(readFileSync(0, 'utf8') || '{}'); } catch { process.exit(0); }
const file = input.tool_input && (input.tool_input.file_path || input.tool_input.path);
if (!file) process.exit(0);
const rel = relative(root, file).split(sep).join('/');

function run(cmd, args, cwd) {
	const r = spawnSync(cmd, args, { cwd, encoding: 'utf8', shell: process.platform === 'win32', timeout: 120000 });
	return { ok: r.status === 0, out: ((r.stdout || '') + (r.stderr || '')).trim() };
}

let result = null;
if (/^src\/meme-app\/.+\.(m?js)$/.test(rel)) {
	result = run('npm', ['test', '--silent'], root);
} else if (/^backend\/[^/]+\.py$/.test(rel)) {
	const venv = process.platform === 'win32' ? join(root, 'backend', '.venv', 'Scripts', 'python.exe') : join(root, 'backend', '.venv', 'bin', 'python');
	const python = existsSync(venv) ? venv : (process.platform === 'win32' ? 'python' : 'python3');
	result = run(python, ['-m', 'py_compile', file], root);
}
if (result && !result.ok) {
	process.stderr.write(`quick check failed after editing ${rel}:\n${result.out.split('\n').slice(-30).join('\n')}\n`);
	process.exit(2);
}
