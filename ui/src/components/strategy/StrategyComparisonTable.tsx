"use client";

import React from "react";
import type { StrategyItem } from "@/types/race";
import { useRaceStore } from "@/store/raceStore";
import { useRaceSocket } from "@/hooks/useRaceSocket";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { RiskIndicator } from "@/components/ui/RiskIndicator";
import { formatPosition, formatPct, formatScore } from "@/lib/formatters";

interface StrategyComparisonTableProps {
  strategies: StrategyItem[];
  recommendedId?: string;
}

export function StrategyComparisonTable({
  strategies,
  recommendedId,
}: StrategyComparisonTableProps) {
  const { adoptedStrategyId, isCalculating } = useRaceStore();
  const { armOverride } = useRaceSocket();

  if (!strategies || strategies.length === 0) {
    return (
      <div style={{ padding: "24px", textAlign: "center", color: "var(--text-muted)", fontSize: "0.82rem" }}>
        No strategies evaluated yet.
      </div>
    );
  }

  const displayStrats = strategies.slice(0, 6);

  return (
    <div className="table-scroll table-scroll-wide">
      <table
        style={{
          width: "100%",
          borderCollapse: "collapse",
          fontSize: "0.82rem",
          textAlign: "left",
        }}
      >
        <thead>
          <tr style={{ borderBottom: "1px solid var(--border)", color: "var(--text-muted)", fontSize: "0.7rem", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>#</th>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>Plan</th>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>Compounds</th>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>Exp Pos</th>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>Win / Pod</th>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>Tyre Risk</th>
            <th style={{ padding: "8px 10px", fontWeight: 600 }}>Score</th>
            <th style={{ padding: "8px 10px", fontWeight: 600, textAlign: "right" }}>Action</th>
          </tr>
        </thead>
        <tbody>
          {displayStrats.map((s, idx) => {
            const isAdopted = s.is_user_adopted || s.id === adoptedStrategyId;
            const isRec = !isAdopted && (s.id === recommendedId || idx === 0);
            const rLevel = s.tyre_risk > 0.65 ? "HIGH" : s.tyre_risk > 0.35 ? "MEDIUM" : "LOW";

            return (
              <tr
                key={s.id}
                style={{
                  borderBottom: "1px solid var(--border-subtle)",
                  background: isRec ? "var(--f1-red-subtle)" : isAdopted ? "var(--color-purple-bg)" : "transparent",
                }}
              >
                <td className="font-mono" style={{ padding: "12px 10px", fontWeight: 700, color: isRec ? "var(--f1-red)" : "var(--text-muted)" }}>
                  {s.rank ?? idx + 1}
                </td>

                <td style={{ padding: "12px 10px" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                    <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>{s.name}</span>
                    {isRec && (
                      <span
                        className="font-mono"
                        style={{
                          fontSize: "0.64rem",
                          fontWeight: 600,
                          color: "var(--f1-red)",
                          border: "1px solid var(--f1-red-border)",
                          background: "var(--surface)",
                          padding: "1px 6px",
                          borderRadius: "var(--radius-pill)",
                        }}
                      >
                        Active
                      </span>
                    )}
                    {isAdopted && (
                      <span
                        className="font-mono"
                        style={{
                          fontSize: "0.64rem",
                          fontWeight: 600,
                          color: "var(--color-purple)",
                          border: "1px solid var(--color-purple-border)",
                          background: "var(--surface)",
                          padding: "1px 6px",
                          borderRadius: "var(--radius-pill)",
                        }}
                      >
                        Adopted
                      </span>
                    )}
                  </div>
                </td>

                <td style={{ padding: "12px 10px" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: "4px" }}>
                    {s.compounds.map((cmp, cIdx) => (
                      <React.Fragment key={cIdx}>
                        <CompoundBadge compound={cmp} size="sm" />
                        {cIdx < s.compounds.length - 1 && (
                          <span style={{ color: "var(--text-dim)", fontSize: "0.7rem" }}>→</span>
                        )}
                      </React.Fragment>
                    ))}
                  </div>
                </td>

                <td className="font-mono" style={{ padding: "12px 10px", fontWeight: 600, color: "var(--text-primary)" }}>
                  {formatPosition(s.expected_position)}
                </td>

                <td className="font-mono" style={{ padding: "12px 10px", color: "var(--text-secondary)" }}>
                  {formatPct(s.p_win)} / {formatPct(s.p_podium)}
                </td>

                <td style={{ padding: "12px 10px" }}>
                  <RiskIndicator level={rLevel} score={s.tyre_risk} size="sm" />
                </td>

                <td className="font-mono" style={{ padding: "12px 10px", fontWeight: 600, color: "var(--text-primary)" }}>
                  {formatScore(s.score)}
                </td>

                <td style={{ padding: "12px 10px", textAlign: "right" }}>
                  {isAdopted ? (
                    <button
                      type="button"
                      onClick={() => armOverride("clear")}
                      disabled={isCalculating}
                      className="btn-secondary"
                      style={{ padding: "4px 10px", fontSize: "0.74rem" }}
                    >
                      Revert
                    </button>
                  ) : !isRec ? (
                    <button
                      type="button"
                      onClick={() => armOverride("adopt_strategy", undefined, s.id)}
                      disabled={isCalculating}
                      className="btn-secondary"
                      style={{ padding: "4px 10px", fontSize: "0.74rem" }}
                    >
                      Adopt
                    </button>
                  ) : (
                    <span style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>—</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
