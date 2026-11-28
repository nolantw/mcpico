import type { BaseLayoutProps } from "fumadocs-ui/layouts/shared";
import { appName, basePath } from "./shared";

export function baseOptions(): BaseLayoutProps {
  return {
    nav: {
      url: `${basePath}/`,
      title: (
        <span className="flex items-center gap-2">
          <img src={`${basePath}/icon.svg`} alt="" width={24} height={24} />
          {appName}
        </span>
      ),
    },
  };
}
