"use client";

import { Badge } from "@/components/ui/badge";
import { FailureType } from "@/lib/types";
import { cn } from "@/lib/utils";
import { CheckCircle2, AlertTriangle, Wrench } from "lucide-react";

interface PredictionBadgeProps {
  type: FailureType;
  /** Probability of the reported label (0-1). */
  confidence: number;
  /** Calibrated P(any failure) (0-1). Omitted for predictions stored before this field existed. */
  failureProbability?: number | null;
  /** True when failureProbability crossed the cost-optimal alert threshold. */
  alert?: boolean | null;
  /** True when the tool is worn and should be replaced soon (independent of `alert`). */
  toolWearAdvisory?: boolean | null;
  className?: string;
}

/** "<1%" instead of a misleading "0%" for small non-zero risks. */
function formatPercent(p: number): string {
  if (p > 0 && p < 0.01) return "<1%";
  return `${Math.round(p * 100)}%`;
}

export function PredictionBadge({
  type,
  confidence,
  failureProbability,
  alert,
  toolWearAdvisory,
  className,
}: PredictionBadgeProps) {
  const isHealthy = type === "No Failure";
  const confidencePercent = Math.round(confidence * 100);
  const hasRisk = failureProbability !== null && failureProbability !== undefined;

  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="flex items-center gap-2">
        <Badge
          className={cn(
            "px-3 py-1 text-sm font-semibold flex items-center gap-2",
            isHealthy ? "bg-emerald-500 hover:bg-emerald-600" : "bg-destructive hover:bg-destructive/90"
          )}
        >
          {isHealthy ? <CheckCircle2 className="h-4 w-4" /> : <AlertTriangle className="h-4 w-4" />}
          {type}
        </Badge>
        <span className="text-xs text-muted-foreground font-medium">
          {confidencePercent}% Confidence
        </span>
      </div>
      <div className="w-full bg-muted rounded-full h-1.5 overflow-hidden">
        <div
          className={cn("h-full transition-all duration-500", isHealthy ? "bg-emerald-500" : "bg-destructive")}
          style={{ width: `${confidencePercent}%` }}
        />
      </div>

      {hasRisk && (
        <div className="flex items-center justify-between text-xs" data-testid="failure-risk">
          <span className="text-muted-foreground">
            Failure risk:{" "}
            <span className={cn("font-semibold", alert ? "text-destructive" : "text-foreground")}>
              {formatPercent(failureProbability as number)}
            </span>
          </span>
          {alert !== null && alert !== undefined && (
            <Badge variant={alert ? "destructive" : "outline"} className="text-[10px] px-2 py-0">
              {alert ? "ALERT" : "No alert"}
            </Badge>
          )}
        </div>
      )}

      {toolWearAdvisory && (
        <div
          className="flex items-start gap-2 p-2 rounded-md bg-amber-50 border border-amber-200 text-amber-800 text-xs dark:bg-amber-950/30 dark:border-amber-800 dark:text-amber-400"
          data-testid="tool-wear-advisory"
        >
          <Wrench className="h-4 w-4 shrink-0 mt-0.5" />
          <p>
            <span className="font-semibold">Tool worn:</span> plan a replacement soon. Tool-wear failures are
            effectively random past ~200 min, so this is an advisory, not a prediction.
          </p>
        </div>
      )}
    </div>
  );
}
