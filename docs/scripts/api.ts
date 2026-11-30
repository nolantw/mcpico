/// <reference types="bun" />
/**
 * Turns `mcpico.json` (written by `fumapy-generate mcpico`) into the API reference pages.
 *
 * The public API is what each public module lists in `__all__`; most of it is defined
 * in private modules, so every listed name is documented under the module that exports it.
 */
import { rm } from "node:fs/promises";
import * as Python from "fumadocs-python";
import type { ClassInterface, FunctionInterface, ModuleInterface } from "fumadocs-python";

const PUBLIC = [
  "mcpico",
  "mcpico.types",
  "mcpico.errors",
  "mcpico.jsonrpc",
  "mcpico.stdio",
  "mcpico.http",
  "mcpico.auth",
  "mcpico.auth.client",
  "mcpico.auth.jwt",
];
const OUT = "content/docs/api";

const root = (await Bun.file("mcpico.json").json()) as ModuleInterface;

function find(path: string): ModuleInterface {
  let mod = root;
  for (const part of path.split(".").slice(1)) {
    const next = mod.modules[part];
    if (!next) throw new Error(`module ${path} is missing from mcpico.json`);
    mod = next;
  }
  return mod;
}

function exported(mod: ModuleInterface): string[] {
  const all = mod.attributes.find((a) => a.name === "__all__")?.value;
  if (!all) throw new Error(`${mod.path} has no __all__`);
  return [...all.matchAll(/'([^']+)'/g)].map((m) => m[1]!);
}

/** Every class and function, by name, wherever it is defined. */
const definitions = new Map<string, ClassInterface | FunctionInterface>();
(function collect(mod: ModuleInterface) {
  for (const item of [...Object.values(mod.classes), ...Object.values(mod.functions)])
    if (!definitions.has(item.name)) definitions.set(item.name, item);
  Object.values(mod.modules).forEach(collect);
})(root);

/** Sphinx roles and reST literals as Markdown: :class:`~a.B` and ``x`` become `B` and `x`. */
function markdown(text: string): string {
  return text
    .replace(/:[a-z]+:`~?([^`]+)`/g, (_, target: string) => `\`${target.split(".").at(-1)}\``)
    .replace(/``([^`]+)``/g, "`$1`")
    .replace(/::\n/g, ":\n");
}

/** A deep copy with private members dropped, paths moved to `path` and docs as Markdown. */
function publish<T extends ClassInterface | FunctionInterface>(item: T, path: string): T {
  const copy = JSON.parse(
    JSON.stringify(item, (key, value: unknown) => {
      if (key === "path" && typeof value === "string" && value.startsWith(item.path))
        return path + value.slice(item.path.length);
      if (key === "description" && typeof value === "string") return markdown(value);
      return value;
    }),
  ) as T;
  if ("functions" in copy) {
    copy.functions = Object.fromEntries(
      Object.entries(copy.functions).filter(([name]) => !name.startsWith("_")),
    );
    copy.attributes = copy.attributes.filter((a) => !a.name.startsWith("_"));
  }
  return copy;
}

function build(path: string): ModuleInterface {
  const source = find(path);
  const mod: ModuleInterface = {
    name: path.split(".").at(-1)!,
    path,
    description: source.description && markdown(source.description),
    docstring: source.docstring,
    modules: {},
    classes: {},
    functions: {},
    attributes: [],
  };
  for (const name of exported(source)) {
    const item = source.classes[name] ?? source.functions[name] ?? definitions.get(name);
    if (item && "functions" in item) mod.classes[name] = publish(item, `${path}.${name}`);
    else if (item) mod.functions[name] = publish(item, `${path}.${name}`);
    else {
      const attribute = source.attributes.find((a) => a.name === name);
      if (attribute) mod.attributes.push(attribute);
    }
  }
  for (const child of PUBLIC.filter(
    (p) => p.startsWith(`${path}.`) && !p.slice(path.length + 1).includes("."),
  ))
    mod.modules[child.split(".").at(-1)!] = build(child);
  return mod;
}

await rm(OUT, { recursive: true, force: true });
const basePath = (process.env.DOCS_BASE_PATH ?? "").replace(/\/$/, "");
await Python.write(Python.convert(build("mcpico"), { baseUrl: `${basePath}/docs/api` }), OUT);
await Bun.write(`${OUT}/meta.json`, JSON.stringify({ title: "API Reference" }));
