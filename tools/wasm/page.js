#!/usr/bin/env node
// Opens a page of this workspace in a headless browser (Chrome, Edge, Brave or
// Firefox, told apart by the executable's name) and waits, on the real clock,
// for what it reports: its title, and whatever lines a page puts under it (the
// benchmark page's table). Prints that; exits 0 if it starts with PASS, 1
// otherwise. The page may carry a query (bench/dispatch_page.html?quick). The browser's start and the page's run each have their own
// limit: a cold start on a CI machine has taken 28 s, and that is not the page's time. WebGL2 is software (SwiftShader) unless --gpu asks for the
// machine's own GPU; Firefox is only run with --gpu.
//
//   node tools/wasm/page.js <browser> test/wasm/smoke.html [--gpu]
//
// Chrome's own --dump-dom cannot do this: it dumps at load, and under
// --virtual-time-budget a GPU fence signals after an arbitrary number of frames.
// The page is served over HTTP from the workspace root and POSTs its title to
// /result once that starts with PASS or FAIL.
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');

const [chrome, page, mode] = process.argv.slice(2);
if (!chrome || !page || (mode && mode !== '--gpu')) {
    console.error('usage: page.js <browser> <page relative to the workspace root> [--gpu]');
    process.exit(2);
}
const firefox = /firefox/i.test(path.basename(chrome));
// The blocklist is ignored so that a driver the browser distrusts is still
// tried: the page says what it drew with (tools/gpu/renderer.html).
const WEBGL = mode === '--gpu' ? ['--ignore-gpu-blocklist'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
// The same for Firefox, which also rounds the renderer's name to a family
// unless told not to, and would open its first-run pages beside ours.
const FIREFOX_PREFS = {
    'webgl.force-enabled': true,
    'webgl.sanitize-unmasked-renderer': false,
    'browser.shell.checkDefaultBrowser': false,
    'browser.aboutwelcome.enabled': false,
    'browser.startup.homepage_override.mstone': 'ignore',
    'datareporting.policy.dataSubmissionEnabled': false,
    'toolkit.telemetry.reportingpolicy.firstRun': false,
    'app.update.auto': false,
};
const root = path.resolve(__dirname, '../..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
// From the browser's start to its request for the page. tools/gpu/run.js gives
// each page 220 s in all, so with --gpu the two limits stay under that.
const START_MS = mode === '--gpu' ? 30000 : 120000;
// From that request to the page's report. A first start on a machine's own
// GPU compiles its shaders with the real driver, and the benchmark page in
// full takes a graphics card about a minute: 58 s on the runner's Radeon.
const TIMEOUT_MS = mode === '--gpu' ? 180000 : 30000;

let browser = null;
let done = false;
let waiting = null;  // the limit that runs now: first the browser's start, then the page's run
const started = Date.now();
let said = '';  // what the browser wrote to stderr: all there is to go by when no page reports
// Chromium starts its lines with [pid:tid:date/time:...]; without that, a line repeated is one line.
function summary(text) {
    const count = new Map();
    for (const line of text.split(/\r?\n/).filter((l) => l.trim())) {
        const key = line.replace(/^\[\d+:\d+:\d+\/\d+\.\d+:/, '[');
        const seen = count.get(key);
        if (seen) seen.times++;
        else count.set(key, { first: line, times: 1 });
    }
    return [...count.values()].map(({ first, times }) => first + (times > 1 ? `  (and ${times - 1} more like it)` : '')).join('\n');
}
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'glcb-page-'));
function finish(title) {
    if (done) return;
    done = true;
    console.log(title);
    if (title.startsWith('no result') && said.trim()) console.error('the browser said:\n' + summary(said));
    const leave = () => {
        // The browser's helpers may still be writing; a leftover profile is not a failure.
        try {
            fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
        } catch (error) { /* left in the temp directory */ }
        process.exit(title.startsWith('PASS') ? 0 : 1);
    };
    if (!browser || browser.exitCode !== null) return leave();
    browser.on('exit', leave);
    // On Windows the process started may be a launcher: take its children too.
    if (process.platform === 'win32') spawnSync('taskkill', ['/pid', String(browser.pid), '/T', '/F'], { stdio: 'ignore', timeout: 10000 });
    else browser.kill();
    // A browser that does not leave when asked is not waited for.
    setTimeout(() => browser.kill('SIGKILL'), 3000);
    setTimeout(leave, 5000);
}

const server = http.createServer((request, response) => {
    if (request.method === 'POST' && request.url === '/result') {
        let title = '';
        request.on('data', (chunk) => { title += chunk; });
        request.on('end', () => { response.end(); finish(title); });
        return;
    }
    const asked = decodeURIComponent(request.url.split('?')[0]);
    if (asked === '/' + page.split('?')[0] && waiting) {
        // The browser is up: from here on the time is the page's.
        clearTimeout(waiting);
        const took = (Date.now() - started) / 1000;
        if (took > 10) console.error(`${page}: the browser took ${took.toFixed(1)} s to ask for the page`);
        waiting = setTimeout(() => finish(`no result: the page did not report within ${TIMEOUT_MS / 1000} s of being asked for`), TIMEOUT_MS);
    }
    const file = path.join(root, path.normalize(asked));
    fs.readFile(file, (error, bytes) => {
        if (error || !file.startsWith(root)) {
            response.writeHead(404);
            response.end();
            return;
        }
        response.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
        response.end(bytes);
    });
});

server.listen(0, '127.0.0.1', () => {
    const url = `http://127.0.0.1:${server.address().port}/${page}`;
    // The keychain flags keep macOS from asking, with nobody there to answer, for the login keychain.
    let args = ['--headless=new', '--no-sandbox', '--disable-gpu-sandbox', ...WEBGL, '--no-first-run', '--no-default-browser-check',
                '--use-mock-keychain', '--password-store=basic', '--enable-logging=stderr', `--user-data-dir=${profile}`, url];
    if (firefox) {
        const prefs = Object.entries(FIREFOX_PREFS).map(([name, value]) => `user_pref(${JSON.stringify(name)}, ${JSON.stringify(value)});\n`);
        fs.writeFileSync(path.join(profile, 'user.js'), prefs.join(''));
        // Without -wait-for-browser the process started on Windows is a launcher that leaves at once.
        args = ['--headless', '--no-remote', ...(process.platform === 'win32' ? ['-wait-for-browser'] : []), '--profile', profile, url];
    }
    browser = spawn(chrome, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    browser.stderr.on('data', (chunk) => { said = (said + chunk).slice(-200000); });
    browser.on('error', () => finish('no result: could not start ' + chrome));
    waiting = setTimeout(() => finish(`no result: the browser did not ask for the page within ${START_MS / 1000} s`), START_MS);
});
