import "./index.css";
import { Suspense, lazy } from "react";
import { DemoWorkspace } from "./components/DemoWorkspace";

const LazyLiveWorkspace = __REVLIM_DEMO_BUILD__
  ? null
  : lazy(() =>
      import("./components/LiveWorkspace").then((mod) => ({
        default: mod.LiveWorkspace,
      })),
    );

export function App({ forceDemoMode }: { forceDemoMode?: boolean } = {}) {
  const isRuntimeDemo =
    __REVLIM_DEMO_BUILD__ ||
    forceDemoMode === true ||
    import.meta.env.MODE === "demo" ||
    import.meta.env.VITE_DEMO_MODE === "true";

  if (isRuntimeDemo || !LazyLiveWorkspace) {
    return <DemoWorkspace />;
  }

  return (
    <Suspense
      fallback={
        <main className="control-room">
          <div className="glass-panel">
            <p className="eyebrow">RevLim Control Room</p>
            <p className="muted-copy">Initializing Live Proxy workspace...</p>
          </div>
        </main>
      }
    >
      <LazyLiveWorkspace />
    </Suspense>
  );
}

export default App;
