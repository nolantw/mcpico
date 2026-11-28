import { HomeLayout } from "fumadocs-ui/layouts/home";
import { Provider, type ProviderProps } from "@/components/provider";
import { baseOptions } from "@/lib/layout.shared";

/**
 * The React island of pages in the home layout, the content is passed as children.
 */
export function Home({ children, ...props }: ProviderProps) {
  return (
    <Provider {...props}>
      <HomeLayout {...baseOptions()}>{children}</HomeLayout>
    </Provider>
  );
}
