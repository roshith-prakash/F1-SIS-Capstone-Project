"use client";

import React, { useState } from "react";
import { useRaceStore } from "@/store/raceStore";
import { useRaceSocket } from "@/hooks/useRaceSocket";
import { simulateSandboxScenario } from "@/lib/api";
import { formatPosition, formatScore } from "@/lib/formatters";

export function StrategySandbox() {
  const { lapData, currentLap, sandboxLoading, sandboxResult, setSandboxLoading, setSandboxResult, isCalculating } = useRaceStore();
  const { armOverride } = useRaceSocket();
  const [action, setAction] = useState<string>("pit_next_lap");
  const [compound, setCompound] = useState<string>("HARD");
  const [stayOutLaps, setStayOutLaps] = useState<number>(3);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [armSuccess, setArmSuccess] = useState<string | null>(null);

  const handleSimulate = async () => {
    if (!lapData) return;
    setSandboxLoading(true);
    setErrorMsg(null);
    try {
      const res = await simulateSandboxScenario(action, compound, stayOutLaps);
      setSandboxResult(res);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to run simulation");
    } finally {
      setSandboxLoading(false);
    }
  };

  const isPitAction = action === "pit_this_lap" || action === "pit_next_lap";

  return (
    <div className="sis-card" style={{ gap: "16px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">What-If Sandbox</span>
        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
          Test an alternative call against the active AI plan
        </span>
      </div>

      <div className="sandbox-form-grid">
        <div>
          <label style={{ fontSize: "0.72rem", color: "var(--text-muted)", display: "block", marginBottom: "4px", fontWeight: 500 }}>
            Action
          </label>
          <select
            value={action}
            onChange={(e) => setAction(e.target.value)}
            disabled={sandboxLoading || !lapData}
            style={{
              width: "100%",
              background: "var(--surface-secondary)",
              border: "1px solid var(--border)",
              color: "var(--text-primary)",
              padding: "8px 10px",
              borderRadius: "var(--radius-sm)",
              fontSize: "0.84rem",
              outline: "none",
            }}
          >
            <option value="pit_next_lap">Pit Next Lap</option>
            <option value="pit_this_lap">Pit This Lap</option>
            <option value="stay_out">Stay Out</option>
          </select>
        </div>

        {isPitAction ? (
          <div>
            <label style={{ fontSize: "0.72rem", color: "var(--text-muted)", display: "block", marginBottom: "4px", fontWeight: 500 }}>
              Compound
            </label>
            <select
              value={compound}
              onChange={(e) => setCompound(e.target.value)}
              disabled={sandboxLoading || !lapData}
              style={{
                width: "100%",
                background: "var(--surface-secondary)",
                border: "1px solid var(--border)",
                color: "var(--text-primary)",
                padding: "8px 10px",
                borderRadius: "var(--radius-sm)",
                fontSize: "0.84rem",
                outline: "none",
              }}
            >
              <option value="HARD">Hard</option>
              <option value="MEDIUM">Medium</option>
              <option value="SOFT">Soft</option>
            </select>
          </div>
        ) : (
          <div>
            <label style={{ fontSize: "0.72rem", color: "var(--text-muted)", display: "block", marginBottom: "4px", fontWeight: 500 }}>
              Extend Laps
            </label>
            <input
              type="number"
              min={1}
              max={30}
              value={stayOutLaps}
              onChange={(e) => setStayOutLaps(Math.max(1, Math.min(30, parseInt(e.target.value, 10) || 1)))}
              disabled={sandboxLoading || !lapData}
              style={{
                width: "100%",
                background: "var(--surface-secondary)",
                border: "1px solid var(--border)",
                color: "var(--text-primary)",
                padding: "7px 10px",
                borderRadius: "var(--radius-sm)",
                fontSize: "0.84rem",
                outline: "none",
              }}
            />
          </div>
        )}

        <button
          type="button"
          onClick={handleSimulate}
          disabled={sandboxLoading || !lapData || isCalculating}
          className="btn-primary sandbox-submit-btn"
          style={{ height: "36px" }}
        >
          {sandboxLoading ? "Simulating..." : "Run Simulation"}
        </button>
      </div>

      {errorMsg && (
        <div style={{ color: "var(--color-danger)", fontSize: "0.78rem" }}>{errorMsg}</div>
      )}

      {sandboxResult && (
        <div
          className="fade-in"
          style={{
            borderTop: "1px solid var(--border-subtle)",
            paddingTop: "16px",
            display: "flex",
            flexDirection: "column",
            gap: "14px",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px 12px" }}>
            <span style={{ fontSize: "0.74rem", fontWeight: 600, color: "var(--text-muted)" }}>
              Scenario Comparison
            </span>
            <span
              className="font-mono"
              style={{
                fontSize: "0.74rem",
                fontWeight: 600,
                color: sandboxResult.vs_ai_delta > 0 ? "var(--color-success)" : "var(--text-secondary)",
              }}
            >
              {sandboxResult.verdict}
            </span>
          </div>

          <div className="sandbox-compare-grid">
            <div style={{ padding: "12px 14px", background: "var(--surface-secondary)", borderRadius: "var(--radius-md)" }}>
              <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", fontWeight: 600 }}>Hypothetical</div>
              <div style={{ display: "flex", alignItems: "baseline", gap: "10px", marginTop: "4px" }}>
                <span className="font-mono" style={{ fontSize: "1.2rem", fontWeight: 700, color: "var(--text-primary)" }}>
                  {formatPosition(sandboxResult.expected_position)}
                </span>
                <span className="font-mono" style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                  Score {formatScore(sandboxResult.score)}
                </span>
              </div>
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: "4px" }}>
                {Math.round(sandboxResult.p_win * 100)}% win · {Math.round(sandboxResult.p_podium * 100)}% podium
              </div>
              <div
                className="font-mono"
                style={{
                  fontSize: "0.74rem",
                  color:
                    sandboxResult.vs_ai_delta > 0.02
                      ? "var(--color-success)"
                      : sandboxResult.vs_ai_delta < -0.02
                      ? "var(--color-danger)"
                      : "var(--text-secondary)",
                  marginTop: "4px",
                  fontWeight: 600,
                }}
              >
                vs AI: {sandboxResult.vs_ai_delta >= 0 ? "+" : ""}
                {sandboxResult.vs_ai_delta.toFixed(3)}
              </div>
            </div>

            <div style={{ padding: "12px 14px", background: "var(--surface-secondary)", borderRadius: "var(--radius-md)" }}>
              <div style={{ fontSize: "0.7rem", color: "var(--f1-red)", fontWeight: 600 }}>Active AI Plan</div>
              <div style={{ display: "flex", alignItems: "baseline", gap: "10px", marginTop: "4px" }}>
                <span className="font-mono" style={{ fontSize: "1.2rem", fontWeight: 700, color: "var(--text-primary)" }}>
                  {formatPosition(sandboxResult.vs_ai_position)}
                </span>
                <span className="font-mono" style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                  Score {formatScore(sandboxResult.vs_ai_score)}
                </span>
              </div>
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: "4px" }}>
                Baseline recommendation
              </div>
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: "12px" }}>
            {armSuccess && (
              <span style={{ fontSize: "0.78rem", color: "var(--color-success)", fontWeight: 500 }}>
                {armSuccess}
              </span>
            )}
            <button
              type="button"
              onClick={async () => {
                setErrorMsg(null);
                try {
                  const targetLap = action === "pit_next_lap" ? currentLap + 2 : currentLap + 1;
                  await armOverride(
                    action,
                    isPitAction ? compound : undefined,
                    undefined,
                    targetLap
                  );
                  setArmSuccess(
                    action === "stay_out"
                      ? `Stay Out armed for Lap ${targetLap}`
                      : `Pit call armed for Lap ${targetLap} (${compound})`
                  );
                  setTimeout(() => setArmSuccess(null), 4000);
                } catch (err: unknown) {
                  setErrorMsg(err instanceof Error ? err.message : "Failed to arm override");
                }
              }}
              disabled={isCalculating}
              className="btn-secondary"
            >
              Arm as Override
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
