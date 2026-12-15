"use client";

import React from "react";

export type NavSection =
  | "overview"
  | "liverace"
  | "strategy"
  | "decision"
  | "opponents"
  | "simulation"
  | "analytics"
  | "modelinsights";

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
}

const NAV_ITEMS: { id: NavSection; label: string }[] = [
  { id: "overview", label: "Pit Wall" },
  { id: "strategy", label: "Strategies" },
  { id: "liverace", label: "Timing & Pace" },
  { id: "simulation", label: "Sandbox" },
];

export function Sidebar({ activeSection, onSelectSection }: SidebarProps) {
  return (
    <div className="app-subnav">
      <nav className="app-subnav-inner" aria-label="Primary navigation">
        {NAV_ITEMS.map((item) => {
          const isActive = activeSection === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(item.id)}
              className={`nav-tab ${isActive ? "active" : ""}`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>
    </div>
  );
}
