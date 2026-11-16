#!/usr/bin/env node
// Runs the browser tier on the machine's own GPU: the renderer check, the mock
// trace replay and the wasm smoke page, in the installed Chrome or Edge with
// hardware WebGL2. Prints one line per page; exits 0 if all of them pass.
//
//   node tools/gpu/run.js            # CHROME=/path/to/browser overrides the search
//
// Builds nothing. tools/replay/trace.js and bazel-bin/test/wasm/smoke.{js,wasm}
// must be there already: CI builds them on Linux and hands them over, and
// tools/replay/run.sh and tools/wasm/run.sh leave them behind locally.
const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '../..');

function browser() {
    if (process.env.CHROME) return process.env.CHROME;
    const env = process.env;
    const bases = [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.LOCALAPPDATA].filter(Boolean);
    const installed = [];
    for (const base of bases) installed.push(path.join(base, 'Google/Chrome/Application/chrome.exe'));
    for (const base of bases) installed.push(path.join(base, 'Microsoft/Edge/Application/msedge.exe'));
    installed.push('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
    const found = installed.find((file) => fs.existsSync(file));
    if (found) return found;
    const named = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'];
    return named.find((name) => spawnSync(name, ['--version'], { stdio: 'ignore' }).status === 0);
}

const chrome = browser();
if (!chrome) {
    console.error('no Chrome or Edge found; set CHROME=/path/to/browser');
    process.exit(2);
}
console.log('browser: ' + chrome);

const PAGES = [
    { page: 'tools/gpu/renderer.html', needs: [] },
    { page: 'tools/replay/index.html', needs: ['tools/replay/trace.js'] },
    { page: 'test/wasm/smoke.html', needs: ['bazel-bin/test/wasm/smoke.js', 'bazel-bin/test/wasm/smoke.wasm'] },
];
let status = 0;
for (const { page, needs } of PAGES) {
    const missing = needs.filter((file) => !fs.existsSync(path.join(root, file)));
    let title = 'no result: not built: ' + missing.join(', ');
    if (missing.length === 0) {
        const run = spawnSync(process.execPath, [path.join(root, 'tools/wasm/page.js'), chrome, page, '--gpu'], { encoding: 'utf8' });
        title = (run.stdout || '').trim() || 'no result: ' + (run.stderr || '').trim();
    }
    console.log(page + ': ' + title);
    if (!title.startsWith('PASS')) status = 1;
    // Nothing after a failed renderer check would be running on hardware.
    if (status && page === PAGES[0].page) break;
}
process.exit(status);
