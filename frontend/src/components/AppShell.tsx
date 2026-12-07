import type { PropsWithChildren } from "react";
import { useLocation } from "react-router-dom";
import { AppSidebar } from "./AppSidebar";
import { AppTopbar } from "./AppTopbar";

export function AppShell({ children }: PropsWithChildren) {
  const { pathname } = useLocation();
  const review = /\/runs\/[^/]+\/review$/.test(pathname);
  const labeling = pathname === "/labeling";
  const shellPage = pathname === "/history" || pathname === "/datasets";
  const create = pathname === "/runs/new";
  return <div className={`app-shell ${review ? "review-shell" : ""} ${labeling ? "labeling-shell" : ""} ${shellPage ? "shell-page-shell" : ""} ${create ? "create-shell" : ""}`}>
    <AppSidebar />
    <div className="app-main-column"><AppTopbar /><main className="main-content">{children}</main></div>
  </div>;
}
