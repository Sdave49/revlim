import { Component, type ErrorInfo, type ReactNode } from "react";

interface VisualizationErrorBoundaryProps {
  panelName: string;
  sanitizeMessage?: (msg: string) => string;
  children: ReactNode;
}

interface VisualizationErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class VisualizationErrorBoundary extends Component<
  VisualizationErrorBoundaryProps,
  VisualizationErrorBoundaryState
> {
  constructor(props: VisualizationErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: "" };
  }

  static getDerivedStateFromError(error: Error): VisualizationErrorBoundaryState {
    const raw = error?.message || "Unexpected rendering error";
    return {
      hasError: true,
      errorMessage: raw.slice(0, 256),
    };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error boundary isolates panel failures without crashing the Control Room.
  }

  private readonly handleReset = () => {
    this.setState({ hasError: false, errorMessage: "" });
  };

  render() {
    if (this.state.hasError) {
      const displayMsg = this.props.sanitizeMessage
        ? this.props.sanitizeMessage(this.state.errorMessage)
        : this.state.errorMessage;
      return (
        <section
          className="glass-panel error-boundary-card"
          role="alert"
          aria-live="polite"
        >
          <div className="panel-head">
            <div>
              <p className="eyebrow eyebrow-danger">Fail-Open Panel Recovery</p>
              <h2>{this.props.panelName}</h2>
            </div>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={this.handleReset}
            >
              Reset View
            </button>
          </div>
          <p className="muted-copy">
            Visualization tripped a safety boundary and isolated cleanly:{" "}
            <code className="mono-inline">{displayMsg}</code>
          </p>
        </section>
      );
    }
    return this.props.children;
  }
}
