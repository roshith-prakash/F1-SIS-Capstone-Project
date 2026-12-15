"use client";

import React from "react";

export type DataOriginType = "live" | "predicted" | "simulated" | "historical";

interface StatusBadgeProps {
  type: DataOriginType | "track_green" | "track_sc" | "track_vsc" | "track_red";
  label?: string;
  size?: "sm" | "md";
}

export function StatusBadge({ type, label, size = "md" }: StatusBadgeProps) {
  let text = label;
  let dotColor = "var(--text-muted)";
  let color = "var(--text-secondary)";

  switch (type) {
    case "live":
      text = text || "Live";
      dotColor = "var(--color-success)";
      color = "var(--color-success)";
      break;
    case "predicted":
      text = text || "Predicted";
      dotColor = "var(--color-info)";
      color = "var(--text-secondary)";
      break;
    case "simulated":
      text = text || "Simulated";
      dotColor = "var(--color-purple)";
      color = "var(--text-secondary)";
      break;
    case "historical":
      text = text || "Replay";
      dotColor = "var(--text-muted)";
      color = "var(--text-secondary)";
      break;
    case "track_green":
      text = text || "Green";
      dotColor = "var(--color-success)";
      color = "var(--text-primary)";
      break;
    case "track_sc":
      text = text || "Safety Car";
      dotColor = "var(--color-warning)";
      color = "var(--color-warning)";
      break;
    case "track_vsc":
      text = text || "VSC";
      dotColor = "var(--color-warning)";
      color = "var(--color-warning)";
      break;
    case "track_red":
      text = text || "Red Flag";
      dotColor = "var(--color-danger)";
      color = "var(--color-danger)";
      break;
  }

  const isSmall = size === "sm";

  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: "6px",
        padding: isSmall ? "2px 8px" : "3px 10px",
        borderRadius: "var(--radius-pill)",
        background: "var(--surface-secondary)",
        color,
        border: "1px solid var(--border)",
        fontSize: isSmall ? "0.7rem" : "0.74rem",
        fontWeight: 500,
        whiteSpace: "nowrap",
        userSelect: "none",
      }}
    >
      <span
        style={{
          width: "6px",
          height: "6px",
          borderRadius: "50%",
          background: dotColor,
          flexShrink: 0,
        }}
      />
      <span>{text}</span>
    </span>
  );
}
