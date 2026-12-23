// Runs the test page in headless Chrome or Edge:
//
//   npm test -- [--gpu=default|low-power|software] [--pages=4] [--rounds=1]
//               [--seed=1] [--op=NAME,NAME]
//
// Set BROWSER to the executable if it is not found. A temporary profile is used.

import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { serve } from "./server.mjs";

const options = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const gpuFlags = {
  "default": [],
  "low-power": ["--force_low_power_gpu"],
  "software": ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"],
}[options.gpu ?? "default"];
if (!gpuFlags) throw new Error(`Unknown --gpu=${options.gpu}`);
const pages = options.op ? 1 : Number(options.pages ?? 4);

const executable = [
  process.env.BROWSER,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome", "/usr/bin/chromium",
].find((path) => path && existsSync(path));
if (!executable) throw new Error("Chrome or Edge not found; set BROWSER");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Minimal DevTools protocol client for one page. */
async function connect(target) {
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  const pending = new Map();
  let id = 0;
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    pending.get(message.id)?.resolve(message.result);
    pending.delete(message.id);
  };
  socket.onclose = () => pending.forEach(({ reject }) => reject(new Error("The browser closed the page")));
  return (method, params = {}) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
}

const server = await serve(0);
const profile = mkdtempSync(join(tmpdir(), "f64-test-"));
const browser = spawn(executable, [
  "--headless=new", "--remote-debugging-port=0", "--no-first-run", `--user-data-dir=${profile}`,
  // Background pages must not be slowed down.
  "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
  "--disable-backgrounding-occluded-windows", ...gpuFlags, "about:blank",
], { stdio: "ignore" });
const exited = new Promise((resolve) => browser.once("exit", resolve));

let failed = false;
let send;
try {
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; !existsSync(portFile); i++) {
    if (i > 150) throw new Error("The browser did not start");
    await sleep(100);
  }
  await sleep(300);
  const devtools = `http://127.0.0.1:${readFileSync(portFile, "utf8").split("\n")[0]}/json`;

  const reports = await Promise.all(Array.from({ length: pages }, async (_, i) => {
    const query = new URLSearchParams({ rounds: options.rounds ?? 1, seed: options.seed ?? 1, part: `${i}/${pages}` });
    if (options.op) query.set("op", options.op);
    const url = `http://localhost:${server.address().port}/test/?${query}`;
    const target = await (await fetch(`${devtools}/new?${encodeURIComponent(url)}`, { method: "PUT" })).json();
    const command = await connect(target);
    send = command;
    for (;;) {
      await sleep(500);
      const { result } = await command("Runtime.evaluate", { expression: "JSON.stringify(window.testReport ?? null)" });
      const report = JSON.parse(result.value ?? "null");
      if (report) return report;
    }
  }));

  for (const report of reports) {
    if (report.passed) continue;
    failed = true;
    for (const message of [report.error, ...(report.uncaptured ?? [])].filter(Boolean)) console.log(message);
  }
  const operations = reports.flatMap((r) => r.operations ?? []);
  for (const { name, count, failures, samples, worst } of operations) {
    const error = worst === undefined ? "" : `  largest error ${worst.toFixed(4)} ulp`;
    console.log(`${failures ? "FAIL" : "ok  "} ${name.padEnd(24)} ${String(count).padStart(9)} checks${error}`);
    if (failures) console.log(`     ${failures} failures\n     ${samples.join("\n     ")}`);
  }
  console.log(`\n${failed ? "FAILED" : "All passed"}: ${operations.length} tests on ${reports.find((r) => r.adapter)?.adapter}`);
} finally {
  await Promise.race([send?.("Browser.close").catch(() => {}), sleep(2000)]);
  if (await Promise.race([exited, sleep(3000).then(() => "running")]) === "running") browser.kill();
  await exited;
  server.close();
  rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
}
process.exit(failed ? 1 : 0);
