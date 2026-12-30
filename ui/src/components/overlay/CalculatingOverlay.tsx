"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";

export function CalculatingOverlay() {
  const {
    isCalculating,
    calculatingLap,
    calculationStartTime,
    progressMessage,
    progressPct,
    batchTotal,
    batchDone,
    batchRemaining,
    cancelBatch,
  } = useRaceStore();

  const [elapsedSec, setElapsedSec] = React.useState(0);

  React.useEffect(() => {
    if (!isCalculating || !calculationStartTime) {
      setElapsedSec(0);
      return;
    }
    const timer = setInterval(() => {
      setElapsedSec((Date.now() - calculationStartTime) / 1000);
    }, 80);
    return () => clearInterval(timer);
  }, [isCalculating, calculationStartTime]);

  if (!isCalculating && batchRemaining === 0) return null;

  const isBatch = batchTotal > 1;

  return (
    <>
      <div
        style={{
          position: "fixed",
          top: 0,
          left: 0,
          right: 0,
          height: "2px",
          zIndex: 80,
          background: "transparent",
          pointerEvents: "none",
        }}
      >
        <div
          style={{
            width: `${Math.max(8, Math.min(100, progressPct))}%`,
            height: "100%",
            background: "var(--f1-red)",
            transition: "width 0.2s ease-out",
          }}
        />
      </div>

      <div
        className="fade-in"
        style={{
          position: "fixed",
          bottom: "20px",
          right: "24px",
          zIndex: 70,
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: "var(--radius-pill)",
          padding: "8px 14px",
          boxShadow: "var(--shadow-md)",
          display: "flex",
          alignItems: "center",
          gap: "10px",
          fontSize: "0.78rem",
          color: "var(--text-primary)",
        }}
      >
        <span className="live-indicator" style={{ background: "var(--f1-red)" }} />
        <span style={{ fontWeight: 600 }}>
          Lap {calculatingLap ?? "--"}
          {isBatch ? ` (${Math.min(batchTotal, batchDone + 1)}/${batchTotal})` : ""}
        </span>
        <span style={{ color: "var(--text-secondary)", maxWidth: "220px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {progressMessage || "Evaluating strategies"}
        </span>
        <span className="font-mono" style={{ color: "var(--text-muted)", fontSize: "0.72rem" }}>
          {elapsedSec.toFixed(1)}s
        </span>
        {isBatch && (
          <button
            type="button"
            onClick={cancelBatch}
            style={{
              background: "none",
              border: "none",
              borderLeft: "1px solid var(--border)",
              paddingLeft: "8px",
              color: "var(--f1-red)",
              fontSize: "0.74rem",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            Stop
          </button>
        )}
      </div>
    </>
  );
}
