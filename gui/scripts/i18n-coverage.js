// i18n coverage check for the GUI frontend.
//
// Verifies, and fails (exit 1) on any gap:
// - key parity across i18n/en.json, ar.json and fr.json, plural
//   aware: a plural base needs one/other in English, all six
//   categories in Arabic and one/many/other in French;
// - placeholder parity per key (Arabic zero/one/two may omit
//   {count}, because the noun form already says the number);
// - the tables embedded in frontend/dist/i18n.js match the JSON;
// - every key referenced from markup or JS exists;
// - no untranslated user-facing literal remains in the markup or
//   in known JS text contexts, outside the justified allowlist
//   at the bottom of this file.
//
// Run: node scripts/i18n-coverage.js
"use strict";
const fs = require("fs");
const path = require("path");

const dist = path.join(__dirname, "..", "frontend", "dist");
const locales = ["en", "ar", "fr"];
const tables = {};
for (const loc of locales) {
  tables[loc] = JSON.parse(
    fs.readFileSync(path.join(dist, "i18n", loc + ".json"), "utf8"),
  );
}
const enKeys = Object.keys(tables.en).sort();
let failed = false;
function fail(label, items) {
  if (!items.length) return;
  console.log("  " + label + ": " + items.join(", "));
  failed = true;
}

// Plural bases are the English keys with .one and .other siblings.
const pluralBases = new Set();
for (const k of enKeys) {
  if (k.endsWith(".one") && tables.en[k.slice(0, -4) + ".other"] !== undefined) {
    pluralBases.add(k.slice(0, -4));
  }
}
const categories = {
  en: ["one", "other"],
  ar: ["zero", "one", "two", "few", "many", "other"],
  fr: ["one", "many", "other"],
};
function requiredKeys(loc) {
  const req = new Set();
  for (const k of enKeys) {
    const base = k.replace(/\.(one|other)$/, "");
    if (!pluralBases.has(base)) req.add(k);
  }
  for (const base of pluralBases) {
    for (const cat of categories[loc]) req.add(base + "." + cat);
  }
  return req;
}

for (const loc of locales) {
  const keys = Object.keys(tables[loc]);
  const req = requiredKeys(loc);
  const missing = [...req].filter((k) => !(k in tables[loc])).sort();
  const extra = keys.filter((k) => !req.has(k)).sort();
  const empty = keys.filter((k) => !String(tables[loc][k]).trim()).sort();
  console.log(
    loc + ": " + keys.length + " keys, " + req.size + " required (" +
      pluralBases.size + " plural bases), missing " + missing.length +
      ", extra " + extra.length + ", empty " + empty.length,
  );
  fail("missing", missing);
  fail("extra", extra);
  fail("empty", empty);
}

// Placeholder parity against the English sibling. Arabic
// zero/one/two forms may drop {count}: the dual and singular
// noun forms already carry the number, so printing it would
// read wrong. Every other placeholder must match exactly.
function placeholders(text) {
  return (String(text).match(/\{\w+\}/g) || []).sort();
}
for (const loc of locales.slice(1)) {
  const bad = [];
  for (const k of Object.keys(tables[loc])) {
    const m = k.match(/^(.*)\.(zero|one|two|few|many|other)$/);
    let enKey = k;
    if (m && pluralBases.has(m[1])) {
      enKey = m[1] + (["zero", "one", "two"].includes(m[2]) ? ".one" : ".other");
    }
    if (!(enKey in tables.en)) continue;
    let want = placeholders(tables.en[enKey]);
    const got = placeholders(tables[loc][k]);
    if (loc === "ar" && m && ["zero", "one", "two"].includes(m[2])) {
      want = want.filter((p) => p !== "{count}");
      if (got.join(" ") === want.join(" ") ||
          got.join(" ") === placeholders(tables.en[enKey]).join(" ")) continue;
    }
    if (want.join(" ") !== got.join(" ")) bad.push(k);
  }
  console.log(loc + " placeholder mismatches: " + bad.length);
  fail("placeholders", bad.sort());
}

// Embedded copy in i18n.js must equal the JSON files, both ways.
const embedded = require(path.join(dist, "i18n.js")).tables;
for (const loc of locales) {
  const all = new Set([...Object.keys(tables[loc]), ...Object.keys(embedded[loc] || {})]);
  const drift = [...all].filter((k) => embedded[loc][k] !== tables[loc][k]).sort();
  console.log(loc + " embedded drift vs JSON: " + drift.length);
  fail("drift", drift);
}

// Referenced keys: explicit markup attributes and tr() calls must
// resolve. Key-shaped string literals anywhere (label maps,
// confirm specs) also count as references for the unused report.
const sourceNames = fs.readdirSync(dist)
  .filter((n) => n.endsWith(".js") || n.endsWith(".html"))
  .sort();
const sources = {};
for (const name of sourceNames) {
  sources[name] = fs.readFileSync(path.join(dist, name), "utf8");
}
const explicit = new Set();
const referenced = new Set();
for (const [name, text] of Object.entries(sources)) {
  if (name === "i18n.js") continue;
  for (const m of text.matchAll(/data-i18n(?:-html)?="([^"]+)"/g)) explicit.add(m[1]);
  for (const m of text.matchAll(/data-label-key="([^"]+)"/g)) explicit.add(m[1]);
  for (const m of text.matchAll(/data-i18n-attr="([^"]+)"/g)) {
    for (const part of m[1].split(";")) {
      const key = part.includes(":") ? part.split(":").slice(1).join(":").trim() : part.trim();
      if (key) explicit.add(key);
    }
  }
  for (const m of text.matchAll(/\b(?:trPlural|tr|plural)\(\s*['"]([a-z][a-zA-Z0-9_.]*)['"]/g)) {
    explicit.add(m[1]);
  }
  for (const m of text.matchAll(/['"]([a-z][a-zA-Z0-9]*(?:\.[a-zA-Z][a-zA-Z0-9]*)+)['"]/g)) {
    if (m[1] in tables.en || pluralBases.has(m[1])) referenced.add(m[1]);
  }
}
for (const k of explicit) referenced.add(k);
// Keys built from a literal prefix ('status.' + raw) reference
// every English key under that prefix.
for (const [name, text] of Object.entries(sources)) {
  if (name === "i18n.js") continue;
  for (const m of text.matchAll(/['"]([a-z][a-zA-Z0-9]*\.)['"]\s*\+/g)) {
    for (const k of enKeys) if (k.startsWith(m[1])) referenced.add(k);
  }
}
const unresolved = [...explicit]
  .filter((k) => !(k in tables.en) && !pluralBases.has(k))
  .sort();
console.log("referenced keys: " + referenced.size +
  ", unresolved in en: " + unresolved.length);
fail("unresolved", unresolved);
const unreferenced = enKeys.filter((k) => {
  if (referenced.has(k)) return false;
  const base = k.replace(/\.(one|other)$/, "");
  return !pluralBases.has(base) || !referenced.has(base);
});
console.log("en keys not referenced: " + unreferenced.length);
if (unreferenced.length) console.log("  " + unreferenced.join(", "));

// ---- untranslated literal scan ----
// Allowlist. Every entry needs a reason: these strings are not
// prose for the user, or a JS renderer owns and repaints them
// through translated keys before the user can read them.
const allowExact = new Map([
  // Brand and product names, identical in every locale.
  ...["FALCON", "Falcon", "© 2026 Falcon Team", "Godot", "Blender",
    "Unity", "Android Studio", "VS Code", "Figma", "Docker", "GitHub",
    "SSE", "UTF-8", "· UTF-8", "F", "CSV", "CSV (plaintext)", "Godot Engine",
    "⌘K", "⌘N"].map((s) => [s, "brand, format or shortcut"]),
  // Code and file examples shown as code, never translated.
  ...["falcon-mcp.config.json", '{ "mcpServers": {} }',
    "EXPORT"].map((s) => [s, "code or file example"]),
  // Initial count labels. The element has no data-i18n on purpose:
  // its JS renderer repaints it through a plural key on load and
  // on every language switch, so the static text is never read.
  ...["0 Archived", "Export (0)", "Delete (0)", "0 sessions",
    "0 conversations selected", "Showing 0 of 0", "0 repos",
    "Total Projects: 0", "0 models", "0 Registered",
    "0 Active Keys", "0 Configured", "0 Missions Mapped",
    "0 Platforms Connected", "0 Running / 0 Configured", "0 Total",
    "Active (0)", "All (0)", "All Engines (0)", "Archived (0)",
    "Running (0)", "Stopped (0)"].map((s) => [s, "JS-owned count label, repainted via plural key"]),
  // JS-owned labels repainted from translated keys on load and on
  // language switch (glass slider, memory preset).
  ...["100% Liquid Glass", "18 GB (Recommended)",
    "Refraction 22.0px · Blur 1.0px · Canvas 100% · Tint 34%"]
    .map((s) => [s, "JS-owned label, repainted via key"]),
]);
const allowPatterns = [
  // Material Symbols ligatures and other snake_case code tokens.
  [/^[a-z][a-z0-9_]*$/, "icon ligature or code token"],
  // Numbers, units, symbols and punctuation only.
  [/^[\d\s.,:%/+\-·Δ×()[\]{}<>|=_*#$@!?'"`~^&;]+$/, "number or symbol"],
  // Version strings.
  [/^v?\d+\.\d+(\.\d+)?$/, "version"],
];
const allowCounts = {};
function allowed(text) {
  if (allowExact.has(text)) {
    const why = allowExact.get(text);
    allowCounts[why] = (allowCounts[why] || 0) + 1;
    return true;
  }
  for (const [re, why] of allowPatterns) {
    if (re.test(text)) {
      allowCounts[why] = (allowCounts[why] || 0) + 1;
      return true;
    }
  }
  return false;
}
function decodeEntities(s) {
  return s.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&nbsp;/g, " ")
    .replace(/&middot;/g, "·")
    .replace(/&#(\d+);/g, (m, n) => String.fromCodePoint(Number(n)));
}
const untranslated = [];

// Markup: text nodes and label attributes outside data-i18n cover.
{
  const html = sources["index.html"]
    .replace(/<!DOCTYPE[^>]*>/i, "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<(script|style)[\s\S]*?<\/\1>/g, "");
  const voidTags = new Set(["area", "base", "br", "col", "embed", "hr",
    "img", "input", "link", "meta", "source", "track", "wbr"]);
  const stack = [];
  const tokenRe = /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)((?:[^>"']|"[^"]*"|'[^']*')*?)(\/?)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[5] !== undefined) {
      const text = decodeEntities(m[5]).replace(/\s+/g, " ").trim();
      if (!text || !/[A-Za-z]/.test(text)) continue;
      if (stack.some((el) => el.covered)) continue;
      if (!allowed(text)) untranslated.push("index.html text: " + JSON.stringify(text));
      continue;
    }
    const closing = m[1] === "/";
    const tag = m[2].toLowerCase();
    const attrs = m[3] || "";
    if (closing) {
      for (let i = stack.length - 1; i >= 0; i--) {
        if (stack[i].tag === tag) { stack.length = i; break; }
      }
      continue;
    }
    const attrCovered = new Set();
    const attrSpec = attrs.match(/data-i18n-attr="([^"]+)"/);
    if (attrSpec) {
      for (const part of attrSpec[1].split(";")) {
        attrCovered.add(part.split(":")[0].trim());
      }
    }
    for (const attr of ["title", "aria-label", "placeholder", "alt"]) {
      if (attrCovered.has(attr)) continue;
      const am = attrs.match(new RegExp("\\b" + attr + '="([^"]*)"'));
      if (!am) continue;
      const text = decodeEntities(am[1]).trim();
      if (!text || !/[A-Za-z]/.test(text)) continue;
      if (!allowed(text)) {
        untranslated.push("index.html " + attr + ": " + JSON.stringify(text));
      }
    }
    const covered = /data-i18n(-html)?=/.test(attrs);
    if (!voidTags.has(tag) && m[4] !== "/") stack.push({ tag, covered });
  }
}

// JS: string literals in user-facing text contexts only, so
// selectors, class names, event names and backend fields stay
// out of the scan by construction.
const jsContexts = [
  // toast(title, body, icon)
  [/\btoast\(\s*(['"])((?:(?!\1).)*)\1\s*(?:,\s*(['"])((?:(?!\3).)*)\3)?/g, [2, 4]],
  // el(tag, cls, text), bdiText(tag, cls, text)
  [/\b(?:el|bdiText)\(\s*['"][^'"]*['"]\s*,\s*(?:['"][^'"]*['"]|null)\s*,\s*(['"])((?:(?!\1).)*)\1/g, [2]],
  // btn(label, icon, cls), panel(title, sub, icon), field(label, ...)
  [/\b(?:btn|panel|field)\(\s*(['"])((?:(?!\1).)*)\1/g, [2]],
  [/\bcheckRow\(\s*['"][^'"]*['"]\s*,\s*(['"])((?:(?!\1).)*)\1/g, [2]],
  // Single-message helpers.
  [/\b(?:announce|errorBox|warnNote|setChip|setErr|showInlineError|createTextNode)\(\s*(?:[A-Za-z_$][\w$]*\s*,\s*)?(['"])((?:(?!\1).)*)\1/g, [2]],
  // Direct text assignments.
  [/\.textContent\s*\+?=\s*(['"])((?:(?!\1).)*)\1/g, [2]],
  [/\.(?:title|placeholder|alt)\s*=\s*(['"])((?:(?!\1).)*)\1/g, [2]],
  [/\.setAttribute\(\s*['"](?:aria-label|title|placeholder)['"]\s*,\s*(['"])((?:(?!\1).)*)\1/g, [2]],
  // innerHTML scaffolding: only the text between tags counts.
  [/\.innerHTML\s*\+?=\s*(['"])((?:(?!\1).)*)\1/g, [2], true],
];
for (const [name, text] of Object.entries(sources)) {
  if (!name.endsWith(".js") || name === "i18n.js") continue;
  for (const [re, groups, stripTags] of jsContexts) {
    for (const m of text.matchAll(re)) {
      for (const g of groups) {
        let lit = m[g];
        if (lit === undefined) continue;
        if (stripTags) lit = lit.replace(/<[^>]*>/g, " ");
        lit = decodeEntities(lit).replace(/\s+/g, " ").trim();
        if (!lit || !/[A-Za-z]/.test(lit)) continue;
        if (!allowed(lit)) {
          untranslated.push(name + ": " + JSON.stringify(lit));
        }
      }
    }
  }
}
console.log("untranslated literals outside allowlist: " + untranslated.length);
fail("untranslated", [...new Set(untranslated)].sort());
console.log("allowlisted literals by reason: " +
  Object.entries(allowCounts).map(([k, v]) => k + " x" + v).join("; "));

console.log(failed ? "i18n coverage: FAIL" : "i18n coverage: OK");
process.exit(failed ? 1 : 0);
