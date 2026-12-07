import { createContext, useContext, useMemo, useState, type ReactNode } from "react";
import { DEMO_ROLE_STORAGE_KEY, type DemoRole, currentDemoRole } from "../api/client";

type RoleContextValue = { role: DemoRole; setRole: (role: DemoRole) => void };
const RoleContext = createContext<RoleContextValue | null>(null);

export function RoleProvider({ children }: { children: ReactNode }) {
  const [role, setRoleState] = useState<DemoRole>(currentDemoRole);
  const setRole = (next: DemoRole) => { try { window.sessionStorage.setItem(DEMO_ROLE_STORAGE_KEY, next); } catch { /* best effort */ } setRoleState(next); };
  const value = useMemo(() => ({ role, setRole }), [role]);
  return <RoleContext.Provider value={value}>{children}</RoleContext.Provider>;
}

export function useRole(): RoleContextValue {
  const value = useContext(RoleContext);
  if (!value) throw new Error("useRole must be used inside RoleProvider");
  return value;
}
