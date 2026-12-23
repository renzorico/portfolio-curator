// Validates project entries with terminal-portfolio's own zod schema.
//
// Usage: node validate.mjs <path/to/lib/project-schema.ts> < {"entries": [...]}
// Prints {"enums": {...}, "fields": [...], "results": [{"ok": true} | {"ok": false, "issues": [...]}]}.
// Node >= 23.6 strips TypeScript types natively, so the schema file is imported as is,
// and `zod` resolves from that checkout's node_modules.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const schemaPath = process.argv[2];
if (!schemaPath) {
  process.stderr.write("usage: node validate.mjs <project-schema.ts>\n");
  process.exit(2);
}

const schema = await import(pathToFileURL(schemaPath).href);
const input = JSON.parse(readFileSync(0, "utf8"));

const results = input.entries.map((entry) => {
  const parsed = schema.ProjectSchema.safeParse(entry);
  if (parsed.success) return { ok: true };
  return {
    ok: false,
    issues: parsed.error.issues.map((issue) => ({
      path: issue.path.join("."),
      message: issue.message,
    })),
  };
});

const enums = {
  tiers: schema.PROJECT_TIERS ?? null,
  categories: schema.PROJECT_CATEGORIES ?? null,
  statuses: schema.PROJECT_STATUSES ?? null,
  sources: schema.ENTRY_SOURCES ?? null,
  pens: schema.DRAWING_PENS ?? null,
  motifs: schema.DRAWING_MOTIFS ?? null,
  palettes: schema.PALETTE_NAMES ?? null,
};

// Top-level keys tell the curator which entry shape the site expects.
const fields = Object.keys(schema.ProjectSchema.shape ?? {});

process.stdout.write(JSON.stringify({ enums, fields, results }));
