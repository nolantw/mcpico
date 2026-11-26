# MCPico docs

The documentation site, built with [Fumadocs](https://fumadocs.dev) on Astro. Guides are in
`content/docs`; the API reference is generated from the package's docstrings.

Needs [Bun](https://bun.sh) and [uv](https://docs.astral.sh/uv/). From this folder:

```console
bun install
bunx vp run dev     # http://localhost:4321/docs
bunx vp run build   # static site in dist/
bunx vp check       # format, lint and type-check
```

`vp run api` regenerates the API reference alone: `fumapy-generate` collects the public modules'
docstrings into `mcpico.json`, and `scripts/api.ts` turns what each module lists in `__all__`
into pages under `content/docs/api`.
