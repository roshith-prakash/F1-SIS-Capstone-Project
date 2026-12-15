"use client";

import React from "react";

interface MetricProps {
  label: string;
  value: React.ReactNode;
  subValue?: React.ReactNode;
  delta?: {
    value: string | number;
    positive?: boolean;
    neutral?: boolean;
  };
  highlight?: boolean;
  size?: "md" | "lg" | "xl";
}

export function Metric({
  label,
  value,
  subValue,
  delta,
  highlight = false,
  size = "md",
}: MetricProps) {
  const valueSizes = {
    md: "1.15rem",
    lg: "1.35rem",
    xl: "1.55rem",
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
      <div
        style={{
          fontSize: "0.7rem",
          fontWeight: 500,
          color: "var(--text-muted)",
        }}
      >
        {label}
      </div>

      <div style={{ display: "flex", alignItems: "baseline", gap: "8px" }}>
        <div
          className="font-mono"
          style={{
            fontSize: valueSizes[size],
            fontWeight: 700,
            lineHeight: 1.2,
            color: highlight ? "var(--f1-red)" : "var(--text-primary)",
            letterSpacing: "-0.02em",
          }}
        >
          {value}
        </div>

        {delta && (
          <span
            className="font-mono"
            style={{
              fontSize: "0.74rem",
              fontWeight: 600,
              color: delta.neutral
                ? "var(--text-muted)"
                : delta.positive
                ? "var(--color-success)"
                : "var(--color-danger)",
            }}
          >
            {delta.value}
          </span>
        )}
      </div>

      {subValue && (
        <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>
          {subValue}
        </div>
      )}
    </div>
  );
}

interface MetricGridProps {
  children: React.ReactNode;
  columns?: number;
}

export function MetricGrid({ children, columns = 4 }: MetricGridProps) {
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
        gap: "16px",
        padding: "16px 20px",
        background: "var(--surface)",
        border: "1px solid var(--border)",
        borderRadius: "var(--radius-lg)",
      }}
    >
      {children}
    </div>
  );
}
