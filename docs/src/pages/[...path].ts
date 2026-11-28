import type { APIRoute, GetStaticPaths } from "astro";
import { docsLlms } from "@/lib/source";
import { basePath } from "@/lib/shared";

export const prerender = true;

export const getStaticPaths = (async () => {
  const paths: { params: { path: string } }[] = [];
  for (const path of await docsLlms.files()) {
    const route = path.startsWith(`${basePath}/`) ? path.slice(basePath.length) : path;
    paths.push({ params: { path: decodeURI(route.slice(1)) } });
  }
  return paths;
}) satisfies GetStaticPaths;

export const GET: APIRoute = async ({ params }) =>
  (await docsLlms.serve(`/${params.path}`)) ??
  (await docsLlms.serve(`${basePath}/${params.path}`))!;
