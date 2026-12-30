"use client";

import React from "react";

interface ConfidenceIndicatorProps {
  confidence: number;
  showBar?: boolean;
  size?: "sm" | "md";
}

export function ConfidenceIndicator({
  confidence,
  showBar = true,
  size = "md",
}: ConfidenceIndicatorProps) {
  const norm = confidence > 1 ? confidence : confidence * 100;
  const rounded = Math.round(norm);

  let color = "var(--color-success)";
  if (rounded < 60) color = "var(--color-danger)";
  else if (rounded < 78) color = "var(--color-warning)";

  const isSmall = size === "sm";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
      <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "8px" }}>
        <span
          style={{
            fontSize: isSmall ? "0.7rem" : "0.74rem",
            fontWeight: 500,
            color: "var(--text-muted)",
          }}
        >
          Confidence
        </span>
        <span
          className="font-mono"
          style={{
            fontSize: isSmall ? "0.82rem" : "0.9rem",
            fontWeight: 600,
            color: "var(--text-primary)",
          }}
        >
          {rounded}%
        </span>
      </div>

      {showBar && (
        <div
          style={{
            height: "3px",
            background: "var(--surface-tertiary)",
            borderRadius: "var(--radius-pill)",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              width: `${Math.min(100, Math.max(0, rounded))}%`,
              height: "100%",
              background: color,
              borderRadius: "var(--radius-pill)",
              transition: "width 0.3s ease",
            }}
          />
        </div>
      )}
    </div>
  );
}
