"use client";

import React, { useState } from "react";
import { useRaceStore } from "@/store/raceStore";
import { useRaceSocket } from "@/hooks/useRaceSocket";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { ConfidenceIndicator } from "@/components/ui/ConfidenceIndicator";
import { RiskIndicator } from "@/components/ui/RiskIndicator";
import { formatScore } from "@/lib/formatters";

export function DecisionCenterpiece() {
  const {
    lapData,
    currentLap,
    config,
    activeOverride,
    adoptedStrategyId,
    isCalculating,
  } = useRaceStore();
  const { armOverride } = useRaceSocket();

  const [showOverride, setShowOverride] = useState<boolean>(false);
  const [overrideAction, setOverrideAction] = useState<string>("pit_next_lap");
  const [overrideCompound, setOverrideCompound] = useState<string>("MEDIUM");
  const [overrideArming, setOverrideArming] = useState<boolean>(false);

  const rec = lapData?.recommendation;

  if (!rec) {
    return (
      <div
        className="sis-card"
        style={{
          padding: "40px 24px",
          textAlign: "center",
          borderStyle: "dashed",
        }}
      >
        <div style={{ fontSize: "0.75rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.06em" }}>
          Decision Engine Standby
        </div>
        <div style={{ fontSize: "1rem", fontWeight: 600, color: "var(--text-primary)", marginTop: "6px" }}>
          Awaiting initial race telemetry
        </div>
        <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: "4px" }}>
          Evaluating Lap 1 strategy candidates...
        </p>
      </div>
    );
  }

  const isPit = rec.action.toUpperCase().includes("PIT");
  const actionText = isPit ? "PIT NOW" : "STAY OUT";
  const ego = lapData?.participants ? lapData.participants[config.driver] : null;
  const currentPos = ego?.position ?? rec.expected_position;
  const gain = currentPos - rec.expected_position;
  const gainFormatted = gain > 0.05 ? `+${gain.toFixed(1)} pos` : gain < -0.05 ? `${gain.toFixed(1)} pos` : "Even";

  const topStrat = lapData?.strategies?.[0];
  const tyreRisk = topStrat?.tyre_risk ?? 0.3;
  const riskLevel = tyreRisk > 0.65 ? "HIGH" : tyreRisk > 0.35 ? "MEDIUM" : "LOW";

  const plannedCompounds = rec.planned_compounds || topStrat?.compounds || [ego?.compound || "MEDIUM", rec.target_compound || "HARD"];
  const plannedPitLaps = rec.planned_pit_laps || topStrat?.pit_laps || (rec.target_pit_lap ? [rec.target_pit_lap] : []);
  const targetPitLap = rec.target_pit_lap ?? (plannedPitLaps.find((l) => l >= currentLap) ?? plannedPitLaps[0] ?? null);
  const targetCompound = rec.target_compound || (plannedCompounds.length > 1 ? plannedCompounds[plannedCompounds.length - 1] : "HARD");
  const stratName = rec.planned_strategy_name || topStrat?.name || "Active Strategy";
  const currentCompound = ego?.compound || plannedCompounds[0] || "MEDIUM";

  let strategyNarrative = "";
  let statusChip = "Planned";

  if (targetPitLap) {
    if (currentLap < targetPitLap) {
      const lapsRemaining = targetPitLap - currentLap;
      strategyNarrative = `Target Lap ${targetPitLap} box for ${targetCompound} (${lapsRemaining} lap${lapsRemaining === 1 ? "" : "s"} away).`;
      statusChip = `Pit L${targetPitLap}`;
    } else if (currentLap === targetPitLap || isPit) {
      strategyNarrative = `Box on Lap ${currentLap} to switch from ${currentCompound} to ${targetCompound}.`;
      statusChip = "Box now";
    } else {
      strategyNarrative = `Running ${currentCompound} to the chequered flag.`;
      statusChip = "Final stint";
    }
  } else {
    strategyNarrative = `Running ${currentCompound} to the finish with no scheduled stops.`;
    statusChip = "Zero stop";
  }

  const reasons = (rec.explanation || []).slice(0, 3);

  return (
    <div
      className="sis-card fade-in"
      style={{
        borderColor: isPit ? "var(--f1-red-border)" : "var(--border)",
        gap: "18px",
      }}
    >
      {/* Top Meta Row */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span className="sis-card-title">Recommendation · Lap {currentLap}</span>
          {rec.changed_from_last_lap && (
            <span
              className="font-mono"
              style={{
                fontSize: "0.68rem",
                fontWeight: 600,
                background: "var(--color-warning-bg)",
                color: "var(--color-warning)",
                padding: "1px 7px",
                borderRadius: "var(--radius-pill)",
              }}
            >
              Updated
            </span>
          )}
        </div>
        <RiskIndicator level={riskLevel} label="Risk" size="sm" />
      </div>

      {/* Active Override or Adopted Plan Banner */}
      {activeOverride && (
        <div
          style={{
            background: "var(--f1-red-subtle)",
            border: "1px solid var(--f1-red-border)",
            borderRadius: "var(--radius-md)",
            padding: "10px 14px",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "10px",
          }}
        >
          <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--f1-red)" }}>
            Manual override armed:{" "}
            {activeOverride.action === "stay_out"
              ? `Stay out on Lap ${activeOverride.target_lap ?? currentLap + 1}`
              : `Box on Lap ${activeOverride.target_lap ?? currentLap + 1} (${activeOverride.compound || "NEW"})`}
          </div>
          <button
            type="button"
            onClick={async () => {
              setOverrideArming(true);
              try {
                await armOverride("clear");
              } finally {
                setOverrideArming(false);
              }
            }}
            disabled={isCalculating || overrideArming}
            className="btn-secondary"
            style={{ padding: "4px 10px", fontSize: "0.74rem" }}
          >
            Cancel
          </button>
        </div>
      )}

      {adoptedStrategyId && (
        <div
          style={{
            background: "var(--color-purple-bg)",
            border: "1px solid var(--color-purple-border)",
            borderRadius: "var(--radius-md)",
            padding: "8px 14px",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "10px",
          }}
        >
          <span style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--color-purple)" }}>
            Adopted plan: {stratName}
          </span>
          <button
            type="button"
            onClick={async () => {
              setOverrideArming(true);
              try {
                await armOverride("clear");
              } finally {
                setOverrideArming(false);
              }
            }}
            disabled={isCalculating || overrideArming}
            style={{
              background: "none",
              border: "none",
              color: "var(--color-purple)",
              fontSize: "0.76rem",
              fontWeight: 600,
              cursor: "pointer",
              textDecoration: "underline",
            }}
          >
            Revert to AI
          </button>
        </div>
      )}

      {/* Primary Action & Metrics */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "16px",
          padding: "18px 20px",
          borderRadius: "var(--radius-md)",
          background: isPit ? "var(--f1-red-subtle)" : "var(--surface-secondary)",
          border: `1px solid ${isPit ? "var(--f1-red-border)" : "var(--border-subtle)"}`,
        }}
      >
        <div>
          <div style={{ fontSize: "0.7rem", fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Call
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "10px", marginTop: "2px" }}>
            <span
              className="font-mono"
              style={{
                fontSize: "1.9rem",
                fontWeight: 700,
                letterSpacing: "-0.02em",
                color: isPit ? "var(--f1-red)" : "var(--text-primary)",
              }}
            >
              {actionText}
            </span>
            {isPit && rec.target_compound && (
              <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                <span style={{ color: "var(--text-muted)" }}>→</span>
                <CompoundBadge compound={rec.target_compound} size="md" showLabel />
              </div>
            )}
          </div>
        </div>

        <div style={{ display: "flex", gap: "24px" }}>
          <div>
            <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", fontWeight: 500 }}>
              Expected Finish
            </div>
            <div className="font-mono" style={{ fontSize: "1.2rem", fontWeight: 700, color: "var(--text-primary)", marginTop: "2px" }}>
              P{rec.expected_position.toFixed(1)}
              {(rec.position_std ?? topStrat?.position_std) != null && (
                <span style={{ fontSize: "0.76rem", color: "var(--text-muted)", fontWeight: 500 }}>
                  {" "}± {(rec.position_std ?? topStrat?.position_std)!.toFixed(1)}
                </span>
              )}
            </div>
          </div>

          <div>
            <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", fontWeight: 500 }}>
              Net Delta
            </div>
            <div
              className="font-mono"
              style={{
                fontSize: "1.2rem",
                fontWeight: 700,
                color: gain > 0.05 ? "var(--color-success)" : gain < -0.05 ? "var(--color-danger)" : "var(--text-primary)",
                marginTop: "2px",
              }}
            >
              {gainFormatted}
            </div>
          </div>
        </div>
      </div>

      {/* Planned Sequence */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: "10px",
          paddingBottom: "16px",
          borderBottom: "1px solid var(--border-subtle)",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
          <span style={{ fontSize: "0.82rem", fontWeight: 600, color: "var(--text-primary)" }}>
            {stratName}
          </span>
          <span
            className="font-mono"
            style={{
              fontSize: "0.7rem",
              fontWeight: 600,
              color: isPit ? "var(--f1-red)" : "var(--text-secondary)",
              background: "var(--surface-secondary)",
              padding: "2px 8px",
              borderRadius: "var(--radius-pill)",
            }}
          >
            {statusChip}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "8px" }}>
          {plannedCompounds.map((comp, idx) => (
            <React.Fragment key={idx}>
              <CompoundBadge compound={comp} size="sm" showLabel />
              {idx < plannedCompounds.length - 1 && (
                <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  — L{plannedPitLaps[idx] ?? targetPitLap ?? "?"} →
                </span>
              )}
            </React.Fragment>
          ))}
        </div>

        <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", lineHeight: 1.45 }}>
          {strategyNarrative}
        </p>
      </div>

      {/* Confidence & Margin */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "18px", alignItems: "center" }}>
        <ConfidenceIndicator confidence={rec.confidence} />

        <div style={{ display: "flex", flexDirection: "column", gap: "2px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.74rem" }}>
            <span style={{ color: "var(--text-muted)", fontWeight: 500 }}>Margin vs 2nd</span>
            <span className="font-mono" style={{ fontWeight: 600, color: "var(--color-success)" }}>
              +{rec.score_delta >= 0 ? rec.score_delta.toFixed(3) : "0.000"}
            </span>
          </div>
          <div style={{ fontSize: "0.74rem", color: "var(--text-secondary)" }}>
            Score <span className="font-mono" style={{ fontWeight: 600, color: "var(--text-primary)" }}>{formatScore(rec.score)}</span> vs {rec.runner_up_name || "Alt"}
          </div>
        </div>
      </div>

      {/* Concise Reasoning */}
      {reasons.length > 0 && (
        <ul
          style={{
            listStyle: "none",
            display: "flex",
            flexDirection: "column",
            gap: "6px",
            paddingTop: "14px",
            borderTop: "1px solid var(--border-subtle)",
          }}
        >
          {reasons.map((r, i) => (
            <li key={i} style={{ fontSize: "0.8rem", color: "var(--text-secondary)", display: "flex", alignItems: "baseline", gap: "8px" }}>
              <span style={{ color: "var(--text-muted)" }}>·</span>
              <span>{r}</span>
            </li>
          ))}
        </ul>
      )}

      {/* Subtle Collapsible Manual Override */}
      <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: "12px" }}>
        <button
          type="button"
          onClick={() => setShowOverride((prev) => !prev)}
          style={{
            background: "none",
            border: "none",
            padding: 0,
            fontSize: "0.78rem",
            fontWeight: 500,
            color: "var(--text-secondary)",
            cursor: "pointer",
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
          }}
        >
          <span>{showOverride ? "− Hide Manual Override" : "+ Manual Pit Wall Override"}</span>
        </button>

        {showOverride && (
          <div
            className="fade-in"
            style={{
              marginTop: "12px",
              display: "grid",
              gridTemplateColumns: overrideAction === "stay_out" ? "1.4fr auto" : "1.2fr 1fr auto",
              gap: "8px",
              alignItems: "center",
            }}
          >
            <select
              value={overrideAction}
              onChange={(e) => setOverrideAction(e.target.value)}
              disabled={isCalculating || overrideArming}
              style={{
                background: "var(--surface-secondary)",
                border: "1px solid var(--border)",
                color: "var(--text-primary)",
                padding: "7px 10px",
                borderRadius: "var(--radius-sm)",
                fontSize: "0.8rem",
                outline: "none",
              }}
            >
              <option value="pit_next_lap">Pit Next Lap (L{currentLap + 1})</option>
              <option value="pit_this_lap">Pit Immediately (L{currentLap})</option>
              <option value="stay_out">Stay Out (L{currentLap + 1})</option>
            </select>

            {overrideAction !== "stay_out" && (
              <select
                value={overrideCompound}
                onChange={(e) => setOverrideCompound(e.target.value)}
                disabled={isCalculating || overrideArming}
                style={{
                  background: "var(--surface-secondary)",
                  border: "1px solid var(--border)",
                  color: "var(--text-primary)",
                  padding: "7px 10px",
                  borderRadius: "var(--radius-sm)",
                  fontSize: "0.8rem",
                  outline: "none",
                }}
              >
                <option value="HARD">Hard</option>
                <option value="MEDIUM">Medium</option>
                <option value="SOFT">Soft</option>
              </select>
            )}

            <button
              type="button"
              onClick={async () => {
                setOverrideArming(true);
                try {
                  await armOverride(
                    overrideAction,
                    overrideAction !== "stay_out" ? overrideCompound : undefined
                  );
                } finally {
                  setOverrideArming(false);
                }
              }}
              disabled={isCalculating || overrideArming}
              className="btn-primary"
              style={{ padding: "7px 14px", fontSize: "0.78rem" }}
            >
              {overrideArming ? "Arming..." : "Arm Override"}
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
