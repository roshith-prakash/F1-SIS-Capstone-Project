"use client";

import React from "react";

export type RiskLevel = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

interface RiskIndicatorProps {
  level: RiskLevel | string;
  score?: number;
  label?: string;
  size?: "sm" | "md";
}

export function RiskIndicator({
  level,
  score,
  label,
  size = "md",
}: RiskIndicatorProps) {
  const normLevel = (level || "LOW").toUpperCase() as RiskLevel;

  let color = "var(--color-success)";
  if (normLevel === "MEDIUM") color = "var(--color-warning)";
  else if (normLevel === "HIGH" || normLevel === "CRITICAL") color = "var(--color-danger)";

  const isSmall = size === "sm";
  const textLabel = normLevel.charAt(0) + normLevel.slice(1).toLowerCase();

  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: "6px",
        fontSize: isSmall ? "0.74rem" : "0.78rem",
      }}
    >
      {label && (
        <span style={{ color: "var(--text-muted)", fontWeight: 500 }}>{label}</span>
      )}
      <span
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: "5px",
          fontWeight: 600,
          color,
        }}
      >
        <span
          style={{
            width: "6px",
            height: "6px",
            borderRadius: "50%",
            background: color,
          }}
        />
        <span>{textLabel}</span>
        {score !== undefined && (
          <span className="font-mono" style={{ color: "var(--text-muted)", fontWeight: 500 }}>
            {score.toFixed(2)}
          </span>
        )}
      </span>
    </span>
  );
}
