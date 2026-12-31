// Sends uncaught browser errors to the API, which writes them to the
// server log as `client.error` (see LOGGING.md). React reports uncaught
// render errors through window "error" too, so these two events cover it.

const MAX_REPORTS_PER_PAGE = 5;
const reported = new Set<string>();

function report(
  kind: "error" | "unhandled_rejection",
  error: unknown,
  message: string,
  source = "",
) {
  if (!message || reported.has(message) || reported.size >= MAX_REPORTS_PER_PAGE) return;
  reported.add(message);
  const body = JSON.stringify({
    kind,
    message: message.slice(0, 500),
    source: source.slice(0, 300),
    stack: (error instanceof Error ? (error.stack ?? "") : "").slice(0, 4000),
    screen: (new URLSearchParams(window.location.search).get("screen") ?? "").slice(0, 40),
  });
  // Reporting must never cause another error.
  fetch("/api/client-errors", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
    keepalive: true,
  }).catch(() => undefined);
}

export function installErrorReporting() {
  window.addEventListener("error", (event) => {
    const source = event.filename ? `${event.filename}:${event.lineno}:${event.colno}` : "";
    report("error", event.error, event.message, source);
  });
  window.addEventListener("unhandledrejection", (event) => {
    const reason: unknown = event.reason;
    report(
      "unhandled_rejection",
      reason,
      reason instanceof Error ? reason.message : String(reason),
    );
  });
}
