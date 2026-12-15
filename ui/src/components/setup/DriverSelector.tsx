"use client";

import React from "react";

interface DriverSelectorProps {
  drivers: string[];
  selectedDriver: string;
  onSelectDriver: (driver: string) => void;
}

export function DriverSelector({
  drivers,
  selectedDriver,
  onSelectDriver,
}: DriverSelectorProps) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      <label
        style={{
          fontSize: "0.74rem",
          fontWeight: 600,
          color: "var(--text-secondary)",
        }}
      >
        Focus Driver
      </label>

      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "6px",
          maxHeight: "120px",
          overflowY: "auto",
        }}
      >
        {drivers.map((drv) => {
          const isSelected = drv === selectedDriver;
          return (
            <button
              key={drv}
              type="button"
              onClick={() => onSelectDriver(drv)}
              className="font-mono"
              style={{
                background: isSelected ? "var(--text-primary)" : "var(--surface)",
                color: isSelected ? "#FFFFFF" : "var(--text-primary)",
                border: `1px solid ${isSelected ? "var(--text-primary)" : "var(--border)"}`,
                borderRadius: "var(--radius-sm)",
                padding: "5px 10px",
                fontSize: "0.78rem",
                fontWeight: 600,
                cursor: "pointer",
                transition: "all 0.12s ease",
              }}
            >
              {drv}
            </button>
          );
        })}
      </div>
    </div>
  );
}
