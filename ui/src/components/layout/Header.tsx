"use client";

import React from "react";
import Link from "next/link";
import { useRaceControl } from "@/hooks/useRaceControl";
import { useRaceStore } from "@/store/raceStore";
import { StatusBadge } from "@/components/ui/StatusBadge";

export function Header() {
  const {
    advance,
    advanceLaps,
    cancelBatch,
    isCalculating,
    isRaceComplete,
    currentLap,
    totalLaps,
    remainingLaps,
    batchRemaining,
    batchTotal,
    batchDone,
    isConnected,
  } = useRaceControl();
  const { config, lapData, error, setError, calculationStartTime, lastEvaluationTimeMs } = useRaceStore();

  const [elapsedSec, setElapsedSec] = React.useState(0);
  const [simLapsInput, setSimLapsInput] = React.useState<string>("5");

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

  const cond = lapData?.conditions;
  let trackType: "track_green" | "track_sc" | "track_vsc" | "track_red" = "track_green";
  if (cond?.has_red_flag) trackType = "track_red";
  else if (cond?.has_safety_car) trackType = "track_sc";
  else if (cond?.has_vsc) trackType = "track_vsc";

  const lapProgress = totalLaps > 0 ? Math.min(100, (currentLap / totalLaps) * 100) : 0;
  const parsedBatchCount = Math.max(1, Math.min(Math.max(1, remainingLaps), parseInt(simLapsInput, 10) || 5));
  const isBatchActive = batchTotal > 1 && (batchRemaining > 0 || isCalculating);

  const handleBatchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    advanceLaps(parsedBatchCount);
  };

  return (
    <header className="app-header">
      {/* Left: Minimal Brand + Session Context */}
      <div style={{ display: "flex", alignItems: "center", gap: "12px", minWidth: 0 }}>
        <Link
          href="/"
          style={{
            textDecoration: "none",
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
            fontWeight: 700,
            fontSize: "0.9rem",
            letterSpacing: "-0.02em",
            color: "var(--text-primary)",
            flexShrink: 0,
          }}
        >
          <span
            style={{
              width: "7px",
              height: "7px",
              borderRadius: "50%",
              background: "var(--f1-red)",
            }}
          />
          <span>F1-SIS</span>
        </Link>

        <span style={{ color: "var(--border-strong)" }}>/</span>

        <div style={{ display: "flex", alignItems: "center", gap: "8px", minWidth: 0, fontSize: "0.84rem" }}>
          <span
            style={{
              fontWeight: 600,
              color: "var(--text-primary)",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
          >
            {config.raceName || "Grand Prix"}
          </span>
          <span className="font-mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)", fontWeight: 600 }}>
            {config.driver}
          </span>
          <span style={{ fontSize: "0.76rem", color: "var(--text-muted)", textTransform: "capitalize" }}>
            {config.profile}
          </span>
        </div>

        <StatusBadge type={trackType} size="sm" />
      </div>

      {/* Right: Lap Counter, Single / Multi-Lap Controls, Navigation */}
      <div style={{ display: "flex", alignItems: "center", gap: "10px", flexShrink: 0 }}>
        {/* Compact Lap Progress */}
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span className="font-mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)", fontWeight: 600 }}>
            L{currentLap}/{totalLaps || "--"}
          </span>
          <div
            style={{
              width: "70px",
              height: "3px",
              background: "var(--surface-tertiary)",
              borderRadius: "var(--radius-pill)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${lapProgress}%`,
                height: "100%",
                background: "var(--f1-red)",
                transition: "width 0.25s ease",
              }}
            />
          </div>
        </div>

        {lastEvaluationTimeMs !== null && !isCalculating && (
          <span
            className="font-mono"
            style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}
            title={`Pipeline evaluation time: ${lastEvaluationTimeMs}ms`}
          >
            {lastEvaluationTimeMs < 1000
              ? `${Math.round(lastEvaluationTimeMs)}ms`
              : `${(lastEvaluationTimeMs / 1000).toFixed(1)}s`}
          </span>
        )}

        {/* Next Single Lap */}
        <button
          type="button"
          onClick={advance}
          disabled={isCalculating || isRaceComplete || isBatchActive}
          className="btn-next-lap"
          title="Press Space or Right Arrow to advance 1 lap"
        >
          {isCalculating && !isBatchActive ? (
            <span className="font-mono">
              Lap {currentLap} · {elapsedSec.toFixed(1)}s
            </span>
          ) : isRaceComplete ? (
            <span>Finished</span>
          ) : (
            <>
              <span>Next Lap</span>
              <span
                className="font-mono"
                style={{
                  fontSize: "0.66rem",
                  opacity: 0.78,
                  padding: "1px 5px",
                  borderRadius: "3px",
                  background: "rgba(255,255,255,0.18)",
                }}
              >
                Space
              </span>
            </>
          )}
        </button>

        {/* Multi-Lap Sim X Control */}
        {!isRaceComplete && (
          isBatchActive ? (
            <button
              type="button"
              onClick={cancelBatch}
              className="btn-secondary"
              style={{
                padding: "6px 10px",
                fontSize: "0.78rem",
                borderColor: "var(--f1-red-border)",
                color: "var(--f1-red)",
              }}
              title="Stop after the current lap finishes"
            >
              <span className="font-mono">
                Stop ({Math.min(batchTotal, batchDone + 1)}/{batchTotal})
              </span>
            </button>
          ) : (
            <form
              onSubmit={handleBatchSubmit}
              style={{
                display: "inline-flex",
                alignItems: "center",
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-md)",
                background: "var(--surface)",
                overflow: "hidden",
              }}
            >
              <input
                type="number"
                min={1}
                max={Math.max(1, remainingLaps)}
                value={simLapsInput}
                onChange={(e) => setSimLapsInput(e.target.value)}
                disabled={isCalculating || remainingLaps <= 0}
                aria-label="Number of laps to simulate"
                className="font-mono"
                style={{
                  width: "42px",
                  border: "none",
                  borderRight: "1px solid var(--border-subtle)",
                  background: "transparent",
                  color: "var(--text-primary)",
                  padding: "6px 4px",
                  textAlign: "center",
                  fontSize: "0.78rem",
                  fontWeight: 600,
                  outline: "none",
                }}
              />
              <button
                type="submit"
                disabled={isCalculating || remainingLaps <= 0}
                style={{
                  border: "none",
                  background: "transparent",
                  color: "var(--text-primary)",
                  padding: "6px 10px",
                  fontSize: "0.78rem",
                  fontWeight: 500,
                  cursor: isCalculating || remainingLaps <= 0 ? "not-allowed" : "pointer",
                  opacity: isCalculating || remainingLaps <= 0 ? 0.5 : 1,
                  whiteSpace: "nowrap",
                }}
                title={`Simulate ${parsedBatchCount} consecutive laps`}
              >
                Sim {parsedBatchCount}L
              </button>
            </form>
          )
        )}

        <Link
          href="/race/replay"
          className="btn-secondary"
          style={{ textDecoration: "none", fontSize: "0.78rem", padding: "6px 10px" }}
        >
          Replay
        </Link>

        <Link
          href="/"
          className="btn-secondary"
          style={{ textDecoration: "none", fontSize: "0.78rem", padding: "6px 10px" }}
          title={isConnected ? "Stream connected · Configure session" : "Configure session"}
        >
          <span
            style={{
              width: "6px",
              height: "6px",
              borderRadius: "50%",
              background: isConnected ? "var(--color-success)" : "var(--text-dim)",
            }}
          />
          <span>Setup</span>
        </Link>
      </div>

      {/* Minimal Error Toast */}
      {error && (
        <div
          style={{
            position: "absolute",
            top: "64px",
            left: "50%",
            transform: "translateX(-50%)",
            background: "var(--surface)",
            border: "1px solid var(--f1-red-border)",
            color: "var(--color-danger)",
            padding: "6px 14px",
            borderRadius: "var(--radius-md)",
            fontSize: "0.78rem",
            display: "flex",
            alignItems: "center",
            gap: "10px",
            zIndex: 50,
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            style={{
              background: "none",
              border: "none",
              color: "var(--text-muted)",
              cursor: "pointer",
              fontWeight: 600,
            }}
          >
            Dismiss
          </button>
        </div>
      )}
    </header>
  );
}
