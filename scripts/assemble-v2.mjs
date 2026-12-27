// npm postbuild: publish the existing Vite website under v1/ and the new static page at the project root.
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { access, cp, mkdir, open, readFile, readdir, rename, stat } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const web = join(root, "site-v2");
const parts = join(root, "v2-film");
const out = join(root, "dist");
const manifest = JSON.parse(await readFile(join(parts, "manifest.json"), "utf8"));
const film = resolve(out, manifest.path);
if (!/^media\/[a-z\d.-]+\.mp4$/.test(manifest.path)) throw new Error("Invalid film path");
for (const f of ["index.html", "attributions.html", "media/worldclaw-teaser.mp4"]) {
  await access(join(out, f));
}
const page = await readFile(join(web, "index.html"), "utf8");
if (!page.includes('href="./v1/"') || !page.includes('src="' + manifest.path + '"')) {
  throw new Error("Check the legacy link and the demo path");
}
const first = await readdir(out);
if (first.includes("v1")) throw new Error("Run npm run build to refresh the Vite output first");
await mkdir(join(out, "v1"));
for (const name of first) await rename(join(out, name), join(out, "v1", name));
for (const name of await readdir(web)) {
  await cp(join(web, name), join(out, name), { recursive: true, force: false, errorOnExist: true });
}

const hash = createHash("sha256");
const file = await open(film, "wx");
try {
  for (const name of manifest.parts) {
    if (!/^demo-\d{2}\.part$/.test(name)) throw new Error("Invalid file name");
    for await (const chunk of createReadStream(join(parts, name))) {
      hash.update(chunk);
      await file.writeFile(chunk);
    }
  }
} finally {
  await file.close();
}
if ((await stat(film)).size !== manifest.bytes || hash.digest("hex") !== manifest.sha256) {
  throw new Error("Demo verification failed. Check all files in v2-film");
}

async function measure(folder) {
  let size = 0;
  for (const entry of await readdir(folder, { withFileTypes: true })) {
    const path = join(folder, entry.name);
    if (entry.isSymbolicLink()) throw new Error("Unexpected symlink " + path);
    size += entry.isDirectory() ? await measure(path) : (await stat(path)).size;
  }
  return size;
}
const bytes = await measure(out);
if (bytes >= 1_000_000_000) throw new Error("Combined website exceeds the Pages size budget");
console.log("Built WorldClaw 2.0 at ./ and WorldClaw 1.0 at ./v1/ (" + bytes + " bytes). Demo hash verified.");
