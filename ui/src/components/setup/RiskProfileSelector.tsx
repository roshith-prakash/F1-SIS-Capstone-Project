"use client";

import React from "react";
import { RISK_PROFILES } from "@/lib/constants";

interface RiskProfileSelectorProps {
  selectedProfile: string;
  onSelectProfile: (profile: string) => void;
}

export function RiskProfileSelector({
  selectedProfile,
  onSelectProfile,
}: RiskProfileSelectorProps) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      <label
        style={{
          fontSize: "0.74rem",
          fontWeight: 600,
          color: "var(--text-secondary)",
        }}
      >
        Strategy Profile
      </label>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 165px), 1fr))",
          gap: "8px",
        }}
      >
        {RISK_PROFILES.map((p) => {
          const isSelected = p.id === selectedProfile;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => onSelectProfile(p.id)}
              style={{
                textAlign: "left",
                background: isSelected ? "var(--surface)" : "var(--surface-secondary)",
                border: `1px solid ${isSelected ? "var(--text-primary)" : "var(--border)"}`,
                borderRadius: "var(--radius-md)",
                padding: "10px 12px",
                cursor: "pointer",
                transition: "border-color 0.12s ease, background 0.12s ease",
                display: "flex",
                flexDirection: "column",
                gap: "4px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
                <span style={{ fontWeight: 600, fontSize: "0.84rem", color: "var(--text-primary)" }}>
                  {p.title}
                </span>
                {isSelected && (
                  <span
                    style={{
                      width: "6px",
                      height: "6px",
                      borderRadius: "50%",
                      background: "var(--f1-red)",
                    }}
                  />
                )}
              </div>
              <span style={{ fontSize: "0.73rem", color: "var(--text-muted)", lineHeight: 1.35 }}>
                {p.description}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
