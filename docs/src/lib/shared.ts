import { createGetUrl } from "fumadocs-core/source";

export const appName = "MCPico";
export const basePath = import.meta.env.BASE_URL.replace(/\/$/, "");
export const docsRoute = `${basePath}/docs`;
export const docsImageRoute = `${basePath}/og/docs`;

const getImageUrl = createGetUrl(docsImageRoute);

export function getPageImageUrl(page: { slugs: string[]; locale?: string }) {
  const segments = [...page.slugs, "image.webp"];

  return { segments, url: getImageUrl(segments, page.locale) };
}
