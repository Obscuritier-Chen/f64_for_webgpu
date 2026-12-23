// Runs the test page in a browser:
//
//   npm test -- [--browser=chrome|edge|firefox] [--gpu=default|low-power|software]
//               [--level=compatibility] [--pages=4] [--rounds=1] [--seed=1]
//               [--op=NAME,NAME] [--timeout=90]
//
// --timeout is the longest that a single test may take, in seconds.
// The tests are spread over several browser instances with temporary profiles.
// Chrome and Edge run headless. Firefox has no WebGPU without a window, so its
// windows show up while testing. Set BROWSER to the executable if it is not found.

import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { serve } from "./server.mjs";

const EXECUTABLES = {
  chrome: [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome", "/usr/bin/chromium",
  ],
  edge: [
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/microsoft-edge",
  ],
  firefox: [
    "C:/Program Files/Mozilla Firefox/firefox.exe",
    "/Applications/Firefox.app/Contents/MacOS/firefox",
    "/usr/bin/firefox",
  ],
};
const CHROMIUM_GPU_FLAGS = {
  "default": [],
  "low-power": ["--force_low_power_gpu"],
  "software": ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"],
};
const FIREFOX_PREFERENCES = {
  "browser.shell.checkDefaultBrowser": false,
  "browser.aboutwelcome.enabled": false,
  "datareporting.policy.dataSubmissionEnabled": false,
  "dom.webgpu.enabled": true,
  // Windows behind others must not be slowed down.
  "dom.min_background_timeout_value": 4,
  "dom.timeout.enable_budget_timer_throttling": false,
  "widget.windows.window_occlusion_tracking.enabled": false,
};

const options = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const kind = options.browser ?? (EXECUTABLES.chrome.some(existsSync) ? "chrome" : "edge");
const gpu = options.gpu ?? "default";
if (!EXECUTABLES[kind]) throw new Error(`Unknown --browser=${kind}`);
if (!CHROMIUM_GPU_FLAGS[gpu]) throw new Error(`Unknown --gpu=${gpu}`);
if (kind === "firefox" && gpu !== "default") throw new Error("--gpu needs Chrome or Edge; Firefox picks the GPU itself");
const executable = process.env.BROWSER ?? EXECUTABLES[kind].find(existsSync);
if (!executable) throw new Error(`${kind} not found; set BROWSER`);
const pages = options.op ? 1 : Number(options.pages ?? 4);
const windows = process.platform === "win32";

/** Starts a browser on one page. Resolves with a function that ends it. */
function launch(url) {
  const profile = mkdtempSync(join(tmpdir(), "f64-test-"));
  let flags;
  if (kind === "firefox") {
    writeFileSync(join(profile, "user.js"), Object.entries(FIREFOX_PREFERENCES)
      .map(([name, value]) => `user_pref("${name}", ${value});\n`).join(""));
    flags = ["--no-remote", ...(windows ? ["--wait-for-browser"] : []), "--profile", profile];
  } else {
    flags = [
      "--headless=new", "--no-first-run", `--user-data-dir=${profile}`,
      "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows", ...CHROMIUM_GPU_FLAGS[gpu],
    ];
  }
  // On Unix the browser leads its own process group, so that all of it can be ended.
  const browser = spawn(executable, [...flags, url], { stdio: "ignore", detached: !windows });
  const exited = new Promise((resolve) => browser.once("exit", resolve));
  const close = async () => {
    if (browser.exitCode === null) {
      if (windows) spawnSync("taskkill", ["/PID", String(browser.pid), "/T", "/F"], { stdio: "ignore" });
      else process.kill(-browser.pid, "SIGKILL");
    }
    await exited;
    // Windows keeps files locked for a moment after the processes are gone.
    await rm(profile, { recursive: true, force: true, maxRetries: 15, retryDelay: 100 });
  };
  return { exited, close };
}

const handlers = new Map(); // page number -> function that takes its messages
const server = await serve(0, (id, message) => handlers.get(id)?.(message));

/** Runs page i, and calls started() when it is up, or has failed. */
async function runPage(i, started) {
  const query = new URLSearchParams({
    rounds: options.rounds ?? 1, seed: options.seed ?? 1, part: `${i}/${pages}`, report: i,
  });
  if (options.op) query.set("op", options.op);
  if (options.level) query.set("level", options.level);
  const browser = launch(`http://localhost:${server.address().port}/test/?${query}`);
  const seconds = Number(options.timeout ?? 90);
  let timer;
  let running = "starting";
  const report = await new Promise((resolve) => {
    const fail = (reason) => resolve({ passed: false, error: `Page ${i}: ${reason} (${running})` });
    const watch = () => {
      clearTimeout(timer);
      timer = setTimeout(() => fail(`no progress for ${seconds} s`), seconds * 1000);
    };
    watch();
    browser.exited.then(() => fail("the browser closed"));
    handlers.set(String(i), (message) => {
      if (message.report) resolve(message.report);
      running = message.running;
      started();
      watch();
    });
  });
  clearTimeout(timer);
  started();
  await browser.close();
  return report;
}

const runs = [];
for (let i = 0; i < pages; i++) {
  const start = new Promise((resolve) => runs.push(runPage(i, resolve)));
  // Some of several Firefox instances that start at the same time never open the page.
  if (kind === "firefox") await start;
}
const reports = await Promise.all(runs);
server.close();

for (const report of reports) {
  for (const message of [report.error, ...(report.uncaptured ?? [])].filter(Boolean)) console.log(message);
}
const operations = reports.flatMap((r) => r.operations ?? []);
for (const { name, count, failures, samples, worst } of operations) {
  const error = worst === undefined ? "" : `  largest error ${worst.toFixed(4)} ulp`;
  console.log(`${failures ? "FAIL" : "ok  "} ${name.padEnd(24)} ${String(count).padStart(9)} checks${error}`);
  if (failures) console.log(`     ${failures} failures\n     ${samples.join("\n     ")}`);
}
const passed = reports.every((r) => r.passed);
console.log(`\n${passed ? "All passed" : "FAILED"}: ${operations.length} tests on ${reports.find((r) => r.adapter)?.adapter}`);
process.exit(passed ? 0 : 1);
