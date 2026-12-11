import type { AssistantMessage } from "@earendil-works/pi-ai";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { BashAnalysis } from "./bash.ts";

export type DecisionGateMode = "off" | "shadow" | "enforce";

/** Structural types for Pi's typed classifier registry (compatible with pi-ai ^0.86.0). */
export type DecisionClassifierModel = {
  type?: "classifier";
  provider: string;
  id: string;
  name?: string;
  api?: string;
  contextWindow?: number;
};

export type DecisionClassifierQuestion =
  | { type: "choice"; instructions: string; criteria: Record<string, string> }
  | { type: "score"; instructions: string; criteria: string[] }
  | { type: "bool"; instructions: string; criteria: { true: string; false: string } };

export type DecisionClassifierContext = {
  state: Record<string, unknown>;
  questions: Record<string, DecisionClassifierQuestion>;
};

export type DecisionClassifierAnswer =
  | { type: "choice"; choice: string; probabilities: Record<string, number>; confidence?: number }
  | { type: "score"; score: number; confidence?: number }
  | { type: "bool"; probability: number };

export type DecisionClassifierResult = {
  provider?: string;
  model?: string;
  answers?: Record<string, DecisionClassifierAnswer>;
  usage?: AssistantMessage["usage"];
  responseId?: string;
  stopReason: "stop" | "error" | "aborted" | (string & {});
  errorMessage?: string;
  timestamp?: number;
};

export type DecisionRegistryApi = {
  findOfType?: (
    type: "classifier",
    provider: string,
    modelId: string,
  ) => DecisionClassifierModel | undefined;
  classify?: (
    model: DecisionClassifierModel,
    context: DecisionClassifierContext,
    options?: {
      signal?: AbortSignal;
      timeoutMs?: number;
      sessionId?: string;
    },
  ) => Promise<DecisionClassifierResult>;
};

export type ClassifierActionContext = {
  toolName: string;
  bashAnalysis?: BashAnalysis;
  resolvedPath?: string;
  cwd?: string;
  askRequiresClassifier: boolean;
  protectedPathMatch: boolean;
};

export type ClassifierReasoningLevel =
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";

export type EffectiveClassifierReasoningLevel =
  | "off"
  | "minimal"
  | ClassifierReasoningLevel;

export type ClassifierReasoning =
  | { mode: "server-default" }
  | { mode: "not-applicable" }
  | {
    mode: "explicit";
    requestedLevel: ClassifierReasoningLevel;
    effectiveLevel: EffectiveClassifierReasoningLevel;
  };

export type ClassifierReasoningLog =
  | ClassifierReasoning
  | {
    mode: "explicit";
    requestedLevel: ClassifierReasoningLevel;
    effectiveLevel?: undefined;
  };

/** Observability log configuration. Off by default. */
export type LogConfig = {
  enabled: boolean;
  /** When true, also log classifier prompt/response payloads. */
  classifierIo: boolean;
};

export type AutoModeSettings = {
  enabled?: boolean;
  classifierModel?: string;
  classifierFallbackModels?: string[];
  classifierReasoningLevel?: ClassifierReasoningLevel;
  decisionGateModel?: string;
  decisionGateMode?: DecisionGateMode;
  decisionGateAllowThreshold?: number;
  decisionGateTimeoutMs?: number;
  /** Additional narrow `bash(...)` patterns eligible for the decision gate (global/inline only). */
  decisionGateAllow?: unknown;
  /** Narrow `edit(...)` / `write(...)` path patterns eligible for the write decision gate (global/inline only). */
  decisionGateWriteAllow?: unknown;
  /** When true, read-only tools (read/grep/find/ls) are classified instead of auto-allowed. */
  classifyReadOnlyTools?: boolean;
  /** Override the fast-stage completion token budget (default 512). */
  fastClassifierMaxTokens?: number;
  /** Per-request timeout for classifier completions in milliseconds (default 20000). */
  classifierTimeoutMs?: number;
  /** When true, file tools whose resolved path is inside the working directory are allowed deterministically (no classifier), and outside-CWD file access is classified. */
  allowInsideWorkingDirectory?: boolean;
  /** Path glob patterns (file tools) that are always denied before the classifier. Supports `~` and `*` (matches any characters, including `/`). */
  deniedPaths?: unknown;
  maxUserTranscriptTokens?: number;
  maxToolTranscriptTokens?: number;
  environment?: unknown;
  allow?: unknown;
  protectedPaths?: unknown;
  soft_deny?: unknown;
  softDeny?: unknown;
  hard_deny?: unknown;
  hardDeny?: unknown;
  log?: Partial<LogConfig>;
};

export type SettingsFile = {
  autoMode?: AutoModeSettings;
  permissions?: {
    deny?: unknown;
    ask?: unknown;
    /**
     * Deterministic allow tier: matching calls skip the classifier only. Read
     * from user-owned config sources, never shared project config.
     */
    allow?: unknown;
  };
};

export type LoadedSettingsFile = {
  path: string;
  settings?: SettingsFile;
  diagnostics: string[];
};

export type ToolPattern = {
  raw: string;
  toolName?: string;
  argumentPattern?: string;
};

export type EffectiveConfig = {
  enabled: boolean;
  classifierModel?: string;
  classifierFallbackModels: string[];
  classifierReasoningLevel?: ClassifierReasoningLevel;
  decisionGateModel?: string;
  decisionGateMode: DecisionGateMode;
  decisionGateAllowThreshold: number;
  decisionGateTimeoutMs: number;
  decisionGateAllow: ToolPattern[];
  decisionGateWriteAllow: ToolPattern[];
  classifyReadOnlyTools: boolean;
  fastClassifierMaxTokens: number;
  classifierTimeoutMs: number;
  allowInsideWorkingDirectory: boolean;
  deniedPaths: string[];
  maxUserTranscriptTokens: number;
  maxToolTranscriptTokens: number;
  environment: string[];
  allow: string[];
  protectedPaths: string[];
  softDeny: string[];
  hardDeny: string[];
  permissionDeny: ToolPattern[];
  permissionAsk: ToolPattern[];
  permissionAllow: ToolPattern[];
  log: LogConfig;
};

export type AutoModeState = {
  enabledOverride?: boolean;
  lastDecision?: "allow" | "block";
  lastReason?: string;
  lastClassifier?: ClassifierRun;
  checkedActions: number;
  blockedActions: number;
  classifierAllowed: number;
  classifierDenied: number;
  recentDenials: DenialRecord[];
};

export type DenialRecord = {
  timestamp: number;
  toolName: string;
  reason: string;
  action: string;
  kind:
    | "permissions.deny"
    | "permissions.ask"
    | "deterministic-hard-deny"
    | "deterministic-path-deny"
    | "classifier"
    | "setup";
};

/** Denial kind plus the deterministic allow fast paths, used for decision log entries. */
export type DecisionKind =
  | DenialRecord["kind"]
  | "permissions.allow"
  | "read-only"
  | "inside-working-directory";

export type ClassificationDecision = {
  decision: "allow" | "block";
  tier: "hard_deny" | "soft_deny" | "allow" | "explicit_intent" | "none";
  reason: string;
};

/** Model selection and infrastructure failures for one classification. */
export type ClassifierRun = {
  /** Last model sent a classification request, absent if none was called. */
  model?: string;
  failures: Array<{
    model: string;
    kind: "resolution" | "credentials" | "request";
    reason: string;
  }>;
};

export type DecisionGateAttemptMeta = {
  mode: DecisionGateMode;
  effectiveMode: DecisionGateMode;
  schemaVersion: string;
  threshold: number;
  eligible: boolean;
  ineligibleReason?: string;
  wouldAllow?: boolean;
  passed: boolean;
  failureCode?: string;
};

/** One classifier attempt: the raw model response (or error) and parsed decision. */
export type ClassifierIoAttempt = {
  model?: string;
  reasoning?: ClassifierReasoning;
  stage: "decision" | "fast" | "detailed";
  attempt: number;
  response?: {
    stopReason?: string;
    text?: string;
    toolCalls?: Array<{
      name: string;
      arguments: Record<string, unknown>;
    }>;
    decisionAnswers?: Record<string, DecisionClassifierAnswer>;
    model: string;
    timestamp: number;
    usage?: AssistantMessage["usage"];
    errorMessage?: string;
  };
  decisionGate?: DecisionGateAttemptMeta;
  parsed?: ClassificationDecision;
  error?: string;
  durationMs: number;
};

/** Full classifier I/O for an action, surfaced for optional observability logging. */
export type ClassifierIo = {
  model: string;
  reasoning: ClassifierReasoning;
  prompt: {
    system?: string;
    context?: string;
    action: string;
    fastInstruction?: string;
    detailedInstruction?: string;
    decisionState?: Record<string, unknown>;
    decisionQuestions?: Record<string, DecisionClassifierQuestion>;
  };
  attempts: ClassifierIoAttempt[];
  durationMs: number;
};

/** Classification decision plus resolved reasoning and the I/O that produced it (when available). */
export type ClassifyResult = ClassificationDecision & {
  reasoning?: ClassifierReasoningLog;
  classifier?: ClassifierRun;
  io?: ClassifierIo;
};

export type SettingsSources = {
  globalSettings?: SettingsFile[];
  projectLocalSettings?: SettingsFile[];
  projectSharedSettings?: SettingsFile[];
  inlineSettings?: SettingsFile[];
};

export type ConfigLoadResult = {
  config: EffectiveConfig;
  diagnostics: string[];
};

export type ClassifyAction = (
  ctx: ExtensionContext,
  config: EffectiveConfig,
  action: string,
  loadedContext: string,
  actionContext?: ClassifierActionContext,
) => Promise<ClassifyResult>;
