"use client";

import React, { useState } from "react";
import { Header } from "./Header";
import { Sidebar, NavSection } from "./Sidebar";
import { CalculatingOverlay } from "@/components/overlay/CalculatingOverlay";

interface AppShellProps {
  children: (activeSection: NavSection) => React.ReactNode;
  defaultSection?: NavSection;
}

export function AppShell({ children, defaultSection = "overview" }: AppShellProps) {
  const [activeSection, setActiveSection] = useState<NavSection>(defaultSection);

  return (
    <div className="app-shell">
      <CalculatingOverlay />
      <Header />
      <Sidebar activeSection={activeSection} onSelectSection={setActiveSection} />

      <div className="app-body">
        <main className="app-content">{children(activeSection)}</main>
      </div>
    </div>
  );
}
