// Static server for the test page: node test/server.mjs [port]
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { text } from "node:stream/consumers";
import { extname, join, normalize, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = normalize(fileURLToPath(new URL("..", import.meta.url)));
const types = {
  ".html": "text/html", ".js": "text/javascript", ".wgsl": "text/plain; charset=utf-8",
};

/**
 * Resolves to the listening server; port 0 picks a free one. Test pages opened
 * with ?report=ID send messages, which are passed to onMessage(ID, message).
 */
export function serve(port, onMessage) {
  const server = createServer(async (req, res) => {
    try {
      const { pathname, searchParams } = new URL(req.url, "http://localhost");
      if (req.method === "POST" && pathname === "/report" && onMessage) {
        const message = JSON.parse(await text(req));
        res.writeHead(204).end();
        onMessage(searchParams.get("id"), message);
        return;
      }
      if (pathname === "/") {
        res.writeHead(302, { location: "/test/" }).end();
        return;
      }
      const file = normalize(join(root, decodeURIComponent(pathname), pathname.endsWith("/") ? "index.html" : ""));
      if (!file.startsWith(root.endsWith(sep) ? root : root + sep)) throw new Error("outside root");
      const body = await readFile(file);
      res.writeHead(200, {
        "content-type": types[extname(file)] ?? "application/octet-stream",
        "cache-control": "no-store",
      }).end(body);
    } catch {
      res.writeHead(404).end("Not found");
    }
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () => resolve(server));
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const server = await serve(Number(process.argv[2] ?? 8064));
  console.log(`http://localhost:${server.address().port}/test/`);
}
