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

// Where a Chrome or an Edge may be: the usual install directories, what the
// registry says (Windows), and the names on PATH.
function candidates() {
    const env = process.env;
    const found = [];
    if (process.platform === 'win32') {
        const bases = [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.PROGRAMW6432, env.LOCALAPPDATA].filter(Boolean);
        for (const base of bases) found.push(path.join(base, 'Google', 'Chrome', 'Application', 'chrome.exe'));
        for (const base of bases) found.push(path.join(base, 'Microsoft', 'Edge', 'Application', 'msedge.exe'));
        for (const exe of ['chrome.exe', 'msedge.exe']) {
            for (const hive of ['HKLM', 'HKCU']) {
                const key = hive + '\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\' + exe;
                const query = spawnSync('reg', ['query', key, '/ve'], { encoding: 'utf8' });
                const value = /REG_SZ\s+(.+)/.exec(query.stdout || '');
                if (value) found.push(value[1].trim().replace(/^"|"$/g, ''));
            }
            const where = spawnSync('where', [exe], { encoding: 'utf8' });
            if (where.status === 0) found.push(...where.stdout.split(/\r?\n/).filter(Boolean));
        }
    } else {
        found.push('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
        for (const name of ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']) {
            if (spawnSync(name, ['--version'], { stdio: 'ignore' }).status === 0) found.push(name);
        }
    }
    return found;
}

function browser() {
    if (process.env.CHROME) return process.env.CHROME;
    const tried = candidates();
    const found = tried.find((file) => !path.isAbsolute(file) || fs.existsSync(file));
    if (!found) console.error('looked for a browser at:\n  ' + tried.join('\n  '));
    return found;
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
