#!/usr/bin/env node
// Opens a page of this workspace in headless Chrome and waits, on the real
// clock, for the title it reports. Prints the title; exits 0 if it starts with
// PASS, 1 otherwise. WebGL2 is software (SwiftShader) unless --gpu asks for
// the machine's own GPU.
//
//   node tools/wasm/page.js <chrome> test/wasm/smoke.html [--gpu]
//
// Chrome's own --dump-dom cannot do this: it dumps at load, and under
// --virtual-time-budget a GPU fence signals after an arbitrary number of frames.
// The page is served over HTTP from the workspace root and POSTs its title to
// /result once that starts with PASS or FAIL.
const { spawn } = require('child_process');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');

const [chrome, page, mode] = process.argv.slice(2);
if (!chrome || !page || (mode && mode !== '--gpu')) {
    console.error('usage: page.js <chrome> <page relative to the workspace root> [--gpu]');
    process.exit(2);
}
// The blocklist is ignored so that a driver Chrome distrusts is still tried:
// the page says what it drew with (tools/gpu/renderer.html).
const WEBGL = mode === '--gpu' ? ['--ignore-gpu-blocklist'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const root = path.resolve(__dirname, '../..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const TIMEOUT_MS = 30000;

let browser = null;
let done = false;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'glcb-page-'));
function finish(title) {
    if (done) return;
    done = true;
    console.log(title);
    const leave = () => {
        // Chrome's helpers may still be writing; a leftover profile is not a failure.
        try {
            fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
        } catch (error) { /* left in the temp directory */ }
        process.exit(title.startsWith('PASS') ? 0 : 1);
    };
    if (!browser || browser.exitCode !== null) return leave();
    browser.on('exit', leave);
    browser.kill();
}

const server = http.createServer((request, response) => {
    if (request.method === 'POST' && request.url === '/result') {
        let title = '';
        request.on('data', (chunk) => { title += chunk; });
        request.on('end', () => { response.end(); finish(title); });
        return;
    }
    const file = path.join(root, path.normalize(decodeURIComponent(request.url.split('?')[0])));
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
    browser = spawn(chrome, [
        '--headless=new', '--no-sandbox', '--disable-gpu-sandbox', ...WEBGL,
        '--no-first-run', `--user-data-dir=${profile}`,
        `http://127.0.0.1:${server.address().port}/${page}`,
    ], { stdio: 'ignore' });
    browser.on('error', () => finish('no result: could not start ' + chrome));
    setTimeout(() => finish(`no result: the page did not report within ${TIMEOUT_MS / 1000} s`), TIMEOUT_MS);
});
