import { useMemo, useState } from "react";
import rawBundle from "../demo/verifiedDemoBundle.json";
import { useReplayController } from "../state/replayEngine";
import { buildReplayState, type RequestTraceState } from "../state/telemetryStore";
import type {
  ArmName,
  BenchmarkCategory,
  DemoScenario,
  SessionStatusPayload,
  VerifiedDemoBundle,
} from "../types/telemetry";
import { ControlRoomHeader } from "./ControlRoomHeader";
import { DemoReplayBar } from "./DemoReplayBar";
import { KpiStrip } from "./KpiStrip";
import { ParetoComparisonPanel } from "./ParetoComparisonPanel";
import { TelemetryInspector } from "./TelemetryInspector";
import { TrajectoryCanvas } from "./TrajectoryCanvas";
import { VisualizationErrorBoundary } from "./VisualizationErrorBoundary";

const DEMO_BUNDLE = rawBundle as unknown as VerifiedDemoBundle;

const DEMO_SESSION_STATUS: SessionStatusPayload = {
  bind: "offline-verified-bundle",
  mode: "active",
  capability_mode: "FULL_ACTIVE",
  embedder_backend: "tier0",
  offline_tier0: true,
  demo_mode: true,
};

export function DemoWorkspace() {
  const [selectedCategory, setSelectedCategory] = useState<"all" | BenchmarkCategory>("all");
  const [selectedItemId, setSelectedItemId] = useState<string>(
    DEMO_BUNDLE.scenarios[0]?.item_id ?? "osc_arith_01",
  );
  const [selectedArm, setSelectedArm] = useState<ArmName>("revlim_active");
  const [selectedStepIndex, setSelectedStepIndex] = useState<number | null>(null);

  const filteredScenarios = useMemo<DemoScenario[]>(() => {
    if (selectedCategory === "all") {
      return DEMO_BUNDLE.scenarios;
    }
    return DEMO_BUNDLE.scenarios.filter((s) => s.category === selectedCategory);
  }, [selectedCategory]);

  const activeScenario = useMemo<DemoScenario | null>(() => {
    return (
      filteredScenarios.find((s) => s.item_id === selectedItemId) ??
      filteredScenarios[0] ??
      DEMO_BUNDLE.scenarios[0] ??
      null
    );
  }, [filteredScenarios, selectedItemId]);

  const handleSelectCategory = (cat: "all" | BenchmarkCategory) => {
    setSelectedCategory(cat);
    const matching =
      cat === "all"
        ? DEMO_BUNDLE.scenarios
        : DEMO_BUNDLE.scenarios.filter((s) => s.category === cat);
    if (matching.length > 0 && !matching.some((s) => s.item_id === selectedItemId)) {
      setSelectedItemId(matching[0].item_id);
      setSelectedStepIndex(null);
    }
  };

  const handleSelectItemId = (itemId: string) => {
    setSelectedItemId(itemId);
    setSelectedStepIndex(null);
  };

  const handleSelectArm = (arm: ArmName) => {
    setSelectedArm(arm);
    setSelectedStepIndex(null);
  };

  const activeArmExec = activeScenario ? activeScenario.arms[selectedArm] : null;
  const activeEvents = activeArmExec ? activeArmExec.events : [];
  const resetKey = `${activeScenario?.item_id ?? "none"}:${selectedArm}`;
  const replay = useReplayController(activeEvents, resetKey);

  const replayStore = useMemo(
    () => buildReplayState(activeEvents, replay.cursor, DEMO_SESSION_STATUS),
    [activeEvents, replay.cursor],
  );

  const activeRequest: RequestTraceState | null =
    replayStore.selectedRequestId && replayStore.requestsById[replayStore.selectedRequestId]
      ? replayStore.requestsById[replayStore.selectedRequestId]
      : null;

  const baselineTokens = activeScenario
    ? activeScenario.arms.observe_baseline.reasoning_tokens
    : null;

  return (
    <main className="control-room">
      <ControlRoomHeader
        isDemoMode={true}
        modeLabel={selectedArm}
        capabilityMode={
          activeRequest?.capabilityMode ??
          activeArmExec?.capability_mode ??
          "FULL_ACTIVE"
        }
        embedderBackend="tier0"
        malformedFramesDropped={replayStore.malformedFramesDropped}
      />

      <DemoReplayBar
        scenarios={filteredScenarios}
        selectedCategory={selectedCategory}
        onSelectCategory={handleSelectCategory}
        selectedItemId={activeScenario?.item_id ?? ""}
        onSelectItemId={handleSelectItemId}
        selectedArm={selectedArm}
        onSelectArm={handleSelectArm}
        replay={replay}
      />

      <KpiStrip request={activeRequest} baselineTokens={baselineTokens} />

      <VisualizationErrorBoundary panelName="Reasoning Trajectory & Dynamics">
        <TrajectoryCanvas
          steps={activeRequest ? activeRequest.steps : []}
          selectedStepIndex={selectedStepIndex}
          onSelectStep={setSelectedStepIndex}
          requestId={activeRequest ? activeRequest.requestId : null}
        />
      </VisualizationErrorBoundary>

      <VisualizationErrorBoundary panelName="Verified Benchmark Pareto Comparison">
        <ParetoComparisonPanel
          summary={DEMO_BUNDLE.summary}
          sourceLabel={DEMO_BUNDLE.source_label}
          itemsChecked={DEMO_BUNDLE.verification.items_checked}
          telemetryEventsChecked={DEMO_BUNDLE.verification.telemetry_events_checked}
        />
      </VisualizationErrorBoundary>

      <TelemetryInspector
        request={activeRequest}
        selectedStepIndex={selectedStepIndex}
      />
    </main>
  );
}