#!/usr/bin/env node
// Runs the browser tier on the machine's own GPU: the renderer check, the mock
// trace replay, the wasm smoke page, the benchmark page (whose table is the
// only place a graphics card's times show) and the race's page, with hardware WebGL2, in every browser
// it finds: Chrome, Edge, Brave (one engine, three validators' worth of driver
// workarounds apart) and Firefox (another engine and another validator).
// Prints one line per browser and page. Exits 0 if no page failed and every
// page passed in at least one browser.
//
//   node tools/gpu/run.js            # CHROME=... and/or FIREFOX=... replace the search
//
// A page may answer SKIP when the browser lacks what it needs: the replay was
// recorded with every extension, and Firefox has no WEBGL_multi_draw.
//
// Builds nothing. tools/replay/trace.js, bazel-bin/test/wasm/smoke.{js,wasm},
// bazel-bin/bench/dispatch_page.{js,wasm} and bazel-bin/demo/race_page.{js,wasm}
// must be there already: CI builds them on Linux and hands them over, and
// tools/replay/run.sh and tools/wasm/run.sh leave them behind locally.
const { spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const root = path.resolve(__dirname, '../..');
// Nothing here waits without a limit: a look for a browser, and a page, which
// tools/wasm/page.js gives the browser 30 s to start, the page 180 s to report, and takes 5 s more to leave.
const PROBE_MS = 10000, PAGE_MS = 220000;

// name, the executable on Windows with its directory under an install root,
// the application on macOS, and the names it goes by on a PATH.
const BROWSERS = [
    { name: 'Chrome', exe: 'chrome.exe', dir: ['Google', 'Chrome', 'Application'],
      app: 'Google Chrome.app/Contents/MacOS/Google Chrome', commands: ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'] },
    { name: 'Edge', exe: 'msedge.exe', dir: ['Microsoft', 'Edge', 'Application'],
      app: 'Microsoft Edge.app/Contents/MacOS/Microsoft Edge', commands: ['microsoft-edge'] },
    { name: 'Brave', exe: 'brave.exe', dir: ['BraveSoftware', 'Brave-Browser', 'Application'],
      app: 'Brave Browser.app/Contents/MacOS/Brave Browser', commands: ['brave-browser', 'brave'] },
    { name: 'Firefox', exe: 'firefox.exe', dir: ['Mozilla Firefox'],
      app: 'Firefox.app/Contents/MacOS/firefox', commands: ['firefox'] },
];

// Where one of them may be: the usual install directories, what the registry
// says (Windows), and the names on PATH.
function candidates(browser) {
    const env = process.env;
    const found = [];
    if (process.platform === 'win32') {
        const bases = [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.PROGRAMW6432, env.LOCALAPPDATA].filter(Boolean);
        for (const base of bases) found.push(path.join(base, ...browser.dir, browser.exe));
        for (const hive of ['HKLM', 'HKCU']) {
            const key = hive + '\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\' + browser.exe;
            const query = spawnSync('reg', ['query', key, '/ve'], { encoding: 'utf8', timeout: PROBE_MS });
            const value = /REG_SZ\s+(.+)/.exec(query.stdout || '');
            if (value) found.push(value[1].trim().replace(/^"|"$/g, ''));
        }
        const where = spawnSync('where', [browser.exe], { encoding: 'utf8', timeout: PROBE_MS });
        if (where.status === 0) found.push(...where.stdout.split(/\r?\n/).filter(Boolean));
    } else {
        if (process.platform === 'darwin') {
            for (const base of ['/Applications', path.join(env.HOME || '', 'Applications')]) found.push(path.join(base, browser.app));
        }
        // Asked of the shell, not of the browser: a browser started to say its version may not come back.
        for (const name of browser.commands) {
            const which = spawnSync('/bin/sh', ['-c', 'command -v "$0"', name], { encoding: 'utf8', timeout: PROBE_MS });
            if (which.status === 0 && which.stdout.trim()) found.push(which.stdout.trim());
        }
    }
    return found;
}

function browsers() {
    const env = process.env;
    if (env.CHROME || env.FIREFOX) {
        return [env.CHROME && { name: 'CHROME', file: env.CHROME }, env.FIREFOX && { name: 'FIREFOX', file: env.FIREFOX }].filter(Boolean);
    }
    const found = [];
    const tried = [];
    for (const browser of BROWSERS) {
        const files = candidates(browser);
        tried.push(...files);
        const file = files.find((at) => !path.isAbsolute(at) || fs.existsSync(at));
        if (file) found.push({ name: browser.name, file });
    }
    if (found.length === 0) console.error('looked for a browser at:\n  ' + tried.join('\n  '));
    return found;
}

const PAGES = [
    { page: 'tools/gpu/renderer.html', needs: [] },
    { page: 'tools/replay/index.html', needs: ['tools/replay/trace.js'] },
    { page: 'test/wasm/smoke.html', needs: ['bazel-bin/test/wasm/smoke.js', 'bazel-bin/test/wasm/smoke.wasm'] },
    { page: 'bench/dispatch_page.html', needs: ['bazel-bin/bench/dispatch_page.js', 'bazel-bin/bench/dispatch_page.wasm'] },
    // The race at the page's own grid, 256 a side, whose sums go in blocks of the texture, across its slab of water.
    { page: 'demo/race.html?report', needs: ['bazel-bin/demo/race_page.js', 'bazel-bin/demo/race_page.wasm'] },
    // And in vacuum, where the two conjugate gradients have to leave the same residual: Jacobi's preconditioner
    // scales by a quarter, which rounds nothing, whether or not the driver fuses a product into its sum.
    { page: 'demo/race.html?medium=vacuum&report', needs: ['bazel-bin/demo/race_page.js', 'bazel-bin/demo/race_page.wasm'] },
];

const found = browsers();
if (found.length === 0) {
    console.error('no Chrome, Edge, Brave or Firefox found; set CHROME=/path/to/browser or FIREFOX=/path/to/firefox');
    process.exit(2);
}

// On macOS, say which session this is: the first thing to know of a run whose
// browsers start and load nothing. That happened on the runner, and it was
// not the session. Brave's updater was asking whether to check for updates in
// a modal window, and the browser waited on it, headless or not; `defaults
// write com.brave.Browser SUEnableAutomaticChecks -bool false` answers it.
// The pages pass from one account's LaunchAgent while another account is
// logged in at the screen. What a session with no window server does (a
// daemon's) is not known.
if (process.platform === 'darwin') {
    const ask = (command, args) => (spawnSync(command, args, { encoding: 'utf8', timeout: PROBE_MS }).stdout || '').trim() || 'unknown';
    const user = os.userInfo().username, session = ask('launchctl', ['managername']), atScreen = ask('stat', ['-f', '%Su', '/dev/console']);
    console.log(`macOS: running as ${user}, launchd session ${session}; ${atScreen} is logged in at the screen`);
}

let status = 0;
const passed = new Set();
for (const { name, file } of found) {
    console.log(name + ': ' + file);  // before the first page, so a log that ends here names the browser
    for (const { page, needs } of PAGES) {
        const missing = needs.filter((need) => !fs.existsSync(path.join(root, need)));
        let title = 'no result: not built: ' + missing.join(', ');
        let run = null;
        if (missing.length === 0) {
            run = spawnSync(process.execPath, [path.join(root, 'tools/wasm/page.js'), file, page, '--gpu'],
                                  { encoding: 'utf8', timeout: PAGE_MS, killSignal: 'SIGKILL' });
            run.stderr = run.stderr || '';
            title = (run.stdout || '').trim() || 'no result: the page runner did not come back';
        }
        console.log('  ' + page + ': ' + title.replace(/\n/g, '\n    '));  // a report may have lines under its title
        if (title.startsWith('no result') && run && run.stderr.trim()) console.log(run.stderr.trim().replace(/^/gm, '    '));
        if (title.startsWith('PASS')) passed.add(page);
        else if (!title.startsWith('SKIP')) status = 1;
        // Nothing after a renderer check that did not pass would be running on hardware.
        if (page === PAGES[0].page && !title.startsWith('PASS')) break;
    }
}
for (const { page } of PAGES) {
    if (passed.has(page)) continue;
    console.log(page + ': passed in no browser');
    status = 1;
}
process.exit(status);
