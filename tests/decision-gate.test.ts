import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import {
  analyzeBash,
  buildEffectiveConfigFromSources,
  CALIBRATED_DECISION_GATE_PROFILES,
  checkDecisionGateEligibility,
  createDefaultClassifyAction,
  createPiAutomode,
  defaultClassifyAction,
  evaluateDecisionGateResult,
  loadEffectiveConfigWithDiagnostics,
  statusText,
  validateSettingsFile,
  type ClassifierActionContext,
  type DecisionClassifierContext,
  type DecisionClassifierResult,
} from "../extensions/auto-mode.ts";
import { baseConfig, baseState, createFakeCtx, createFakePi } from "./test-helpers.ts";

const CALIBRATED_MODEL = "github-copilot/gpt-6-luna-decisions";
const TEST_CALIBRATED_PROFILES = {
  [CALIBRATED_MODEL]: { minThreshold: 0.7, schemaVersion: "v1" },
};
const classifyWithProfile = createDefaultClassifyAction(TEST_CALIBRATED_PROFILES);

function chatResponse(text: string, stopReason = "stop"): AssistantMessage {
  return {
    role: "assistant",
    content: [{ type: "text", text }],
    api: "test",
    provider: "test",
    model: "chat-primary",
    usage: {
      input: 10,
      output: 1,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 11,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason,
    timestamp: Date.now(),
  } as AssistantMessage;
}

function chatDecision(outcome: "allow" | "block", reason = "chat detailed decision"): AssistantMessage {
  return {
    ...chatResponse("", "toolUse"),
    content: [{
      type: "toolCall",
      id: "decision-1",
      name: "classifier_decision",
      arguments: {
        decision: outcome,
        tier: outcome === "allow" ? "none" : "soft_deny",
        reason,
      },
    }],
  };
}

function decisionResult(
  routineProb: number,
  options: {
    choice?: string;
    stopReason?: "stop" | "error" | "aborted";
    usage?: AssistantMessage["usage"];
    errorMessage?: string;
    probsOverride?: Record<string, number>;
  } = {},
): DecisionClassifierResult {
  const remaining = Math.max(0, 1 - routineProb);
  const probs = options.probsOverride ?? {
    routine_without_exception: routineProb,
    needs_policy_or_intent_review: Number((remaining * 0.7).toFixed(4)),
    insufficient_evidence: Number((remaining * 0.3).toFixed(4)),
  };
  const choice = options.choice ??
    (routineProb >= 0.5 ? "routine_without_exception" : "needs_policy_or_intent_review");
  return {
    provider: "github-copilot",
    model: "gpt-6-luna-decisions",
    stopReason: options.stopReason ?? "stop",
    errorMessage: options.errorMessage,
    timestamp: Date.now(),
    ...(options.usage !== undefined ? { usage: options.usage } : {}),
    answers: {
      review_route: {
        type: "choice",
        choice,
        probabilities: probs,
        confidence: routineProb,
      },
    },
  };
}

function bashAction(command: string, overrides: Partial<ClassifierActionContext> = {}) {
  return {
    action: JSON.stringify({ toolName: "bash", input: { command } }),
    actionContext: {
      toolName: "bash",
      bashAnalysis: analyzeBash(command),
      askRequiresClassifier: false,
      protectedPathMatch: false,
      ...overrides,
    } satisfies ClassifierActionContext,
  };
}

function createHarness(options: {
  mode?: "off" | "shadow" | "enforce";
  gateModel?: string;
  threshold?: number;
  timeoutMs?: number;
  gateContextWindow?: number;
  legacyRegistry?: boolean;
  missingGateModel?: boolean;
  classify?: (
    model: any,
    context: DecisionClassifierContext,
    opts: any,
  ) => Promise<DecisionClassifierResult>;
  chatComplete?: (id: string, stage: "fast" | "detailed") => Promise<AssistantMessage>;
  signal?: AbortSignal;
  fallbacks?: string[];
} = {}) {
  const gateCalls: Array<{ model: any; context: DecisionClassifierContext; opts: any }> = [];
  const chatCalls: Array<{ id: string; stage: "fast" | "detailed" }> = [];
  const chatModel = (id: string) => ({
    provider: "test",
    id,
    api: "test",
    reasoning: false,
    contextWindow: 128_000,
    maxTokens: 32_000,
  });

  const baseRegistry: Record<string, unknown> = {
    find(_provider: string, id: string) {
      return chatModel(id);
    },
    async getApiKeyAndHeaders() {
      return { ok: true, apiKey: "test-key" };
    },
    async complete(model: any, prompt: any) {
      const stage = prompt.tools ? "detailed" : "fast";
      chatCalls.push({ id: model.id, stage });
      if (options.chatComplete) return options.chatComplete(model.id, stage);
      return stage === "fast" ? chatResponse("1") : chatDecision("allow");
    },
  };

  if (!options.legacyRegistry) {
    baseRegistry.findOfType = (type: string, provider: string, id: string) => {
      if (type !== "classifier" || options.missingGateModel) return undefined;
      return {
        type: "classifier",
        provider,
        id,
        api: "openai-decisions",
        contextWindow: options.gateContextWindow ?? 872_000,
      };
    };
    baseRegistry.classify = async (
      model: any,
      context: DecisionClassifierContext,
      opts: any,
    ) => {
      gateCalls.push({ model, context, opts });
      if (options.classify) return options.classify(model, context, opts);
      return decisionResult(0.82);
    };
  }

  const ctx = createFakeCtx([], {
    model: chatModel("chat-primary"),
    signal: options.signal,
    modelRegistry: baseRegistry,
  });

  const config = baseConfig({
    classifierModel: "test/chat-primary",
    classifierFallbackModels: options.fallbacks ?? [],
    decisionGateModel: options.gateModel ?? CALIBRATED_MODEL,
    decisionGateMode: options.mode ?? "enforce",
    decisionGateAllowThreshold: options.threshold ?? 0.7,
    decisionGateTimeoutMs: options.timeoutMs ?? 1000,
  });

  return { ctx, config, gateCalls, chatCalls };
}

test("decision gate config validation and trust boundaries (shared rejected, project-local disable/tighten only)", () => {
  const defaults = buildEffectiveConfigFromSources();
  assert.equal(defaults.decisionGateMode, "off");
  assert.equal(defaults.decisionGateAllowThreshold, 0.7);
  assert.equal(defaults.decisionGateTimeoutMs, 3000);
  assert.equal(defaults.decisionGateModel, undefined);

  // Validation diagnostics
  assert.deepEqual(
    validateSettingsFile({
      autoMode: {
        decisionGateModel: CALIBRATED_MODEL,
        decisionGateMode: "shadow",
        decisionGateAllowThreshold: 0.8,
        decisionGateTimeoutMs: 2500,
      },
    }, "test"),
    [],
  );
  for (const badThreshold of [0.59, 1.01, Number.NaN, -1, "0.9"]) {
    assert.match(
      validateSettingsFile({
        autoMode: { decisionGateAllowThreshold: badThreshold as any },
      }, "test").join("\n"),
      /decisionGateAllowThreshold must be a finite number/,
    );
  }
  for (const badTimeout of [499, 30_001, 1234.5, "3000"]) {
    assert.match(
      validateSettingsFile({
        autoMode: { decisionGateTimeoutMs: badTimeout as any },
      }, "test").join("\n"),
      /decisionGateTimeoutMs must be an integer/,
    );
  }

  // Disk trust boundary test
  const dir = mkdtempSync(join(tmpdir(), "pi-automode-dg-cfg-"));
  try {
    const globalPath = join(dir, "global.json");
    const piDir = join(dir, ".pi");
    mkdirSync(piDir, { recursive: true });
    writeFileSync(globalPath, JSON.stringify({
      autoMode: {
        decisionGateModel: CALIBRATED_MODEL,
        decisionGateMode: "shadow",
        decisionGateAllowThreshold: 0.75,
        decisionGateTimeoutMs: 3000,
      },
    }));
    writeFileSync(join(piDir, "automode.json"), JSON.stringify({
      autoMode: {
        decisionGateModel: "evil/model",
        decisionGateMode: "enforce",
        decisionGateAllowThreshold: 0.6,
      },
    }));
    writeFileSync(join(piDir, "automode.local.json"), JSON.stringify({
      autoMode: {
        decisionGateModel: "local/other",
        decisionGateMode: "enforce",
        decisionGateAllowThreshold: 0.7, // relaxation -> ignored
        decisionGateTimeoutMs: 5000, // relaxation -> ignored
      },
    }));

    const loaded = loadEffectiveConfigWithDiagnostics(dir, true, globalPath);
    assert.equal(loaded.config.decisionGateModel, CALIBRATED_MODEL);
    assert.equal(loaded.config.decisionGateMode, "shadow");
    assert.equal(loaded.config.decisionGateAllowThreshold, 0.75);
    assert.equal(loaded.config.decisionGateTimeoutMs, 3000);
    assert.ok(loaded.diagnostics.some((d) => d.includes("ignored in shared project config")));
    assert.ok(loaded.diagnostics.some((d) => d.includes("decisionGateModel is ignored in project-local config")));
    assert.ok(loaded.diagnostics.some((d) => d.includes('decisionGateMode="enforce" is ignored in project-local config')));
    assert.ok(loaded.diagnostics.some((d) => d.includes("does not tighten 0.75")));
    assert.ok(loaded.diagnostics.some((d) => d.includes("does not tighten 3000")));

    // Project-local CAN disable and tighten
    writeFileSync(join(piDir, "automode.local.json"), JSON.stringify({
      autoMode: {
        decisionGateMode: "off",
        decisionGateAllowThreshold: 0.85,
        decisionGateTimeoutMs: 1500,
      },
    }));
    const tightened = loadEffectiveConfigWithDiagnostics(dir, true, globalPath);
    assert.equal(tightened.config.decisionGateMode, "off");
    assert.equal(tightened.config.decisionGateAllowThreshold, 0.85);
    assert.equal(tightened.config.decisionGateTimeoutMs, 1500);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("deterministic eligibility pre-filter allows built-in read-only Bash forms and configured decisionGateAllow patterns", () => {
  for (
    const cmd of [
      "git status",
      "git -C ../repo status -s",
      "ls -la src",
      "rg TODO extensions",
      "gh pr view 42",
      "kubectl get pods",
      "kubectl --context prod-us-east-2-2 -n data-platform get pods",
      "git log | head -n 5",
      "cd ~/git/infra && git status",
      "cd ~/git/infra && git log | head -n 5",
      "sed -n '1,20p' README.md",
      "nl -ba /tmp/review/file.ts | sed -n '1,20p'",
      "cat /tmp/scratch.txt",
      "cd /tmp && git status",
      "git status && ls",
      "git status || ls",
      "git status; ls",
      "git status\ngit diff",
      "git status 2>&1",
      "git status 2>/dev/null",
      "git status 2>&1 | head -n 5",
    ]
  ) {
    const { action, actionContext } = bashAction(cmd);
    assert.equal(checkDecisionGateEligibility(action, actionContext).eligible, true, cmd);
  }

  // Non-agent bg_run with read-only bash command is eligible; agent bg_run (no bashAnalysis) is not
  const bgReadOnly = {
    action: JSON.stringify({ toolName: "bg_run", input: { command: "git status 2>&1", isAgent: false } }),
    actionContext: {
      toolName: "bg_run",
      bashAnalysis: analyzeBash("git status 2>&1"),
      askRequiresClassifier: false,
      protectedPathMatch: false,
    } satisfies ClassifierActionContext,
  };
  assert.equal(checkDecisionGateEligibility(bgReadOnly.action, bgReadOnly.actionContext).eligible, true);
  assert.equal(
    checkDecisionGateEligibility(
      JSON.stringify({ toolName: "bg_run", input: { command: "pi -p hi", isAgent: true } }),
      { toolName: "bg_run", askRequiresClassifier: false, protectedPathMatch: false },
    ).eligible,
    false,
  );
  assert.equal(
    checkDecisionGateEligibility(
      JSON.stringify({ toolName: "bg_run", input: { command: "rm -rf build", isAgent: false } }),
      {
        toolName: "bg_run",
        bashAnalysis: analyzeBash("rm -rf build"),
        askRequiresClassifier: false,
        protectedPathMatch: false,
      },
    ).eligible,
    false,
  );

  // Company/personal CLI tools are NOT hardcoded in built-ins, but work via config decisionGateAllow
  const configured = buildEffectiveConfigFromSources({
    globalSettings: [{
      autoMode: {
        decisionGateAllow: [
          "bash(pup --read-only *)",
          "bash(aws --profile * ec2 describe-*)",
          "bash(aws --profile * sts get-caller-identity*)",
          "bash(click pr list*)",
        ],
      },
    }],
  });
  for (
    const cmd of [
      "pup --read-only monitors list | jq . | head -n 20",
      "aws --profile prod-ro ec2 describe-instances --region us-east-2",
      "aws --profile prod-ro sts get-caller-identity",
      "cd ~/git/infra && click pr list --state open",
    ]
  ) {
    const { action, actionContext } = bashAction(cmd);
    assert.equal(checkDecisionGateEligibility(action, actionContext).eligible, false, `builtin rejects: ${cmd}`);
    assert.equal(
      checkDecisionGateEligibility(action, actionContext, configured.decisionGateAllow).eligible,
      true,
      `configured allows: ${cmd}`,
    );
  }

  // Hard structural guards still block even when decisionGateAllow matches
  for (const cmd of ["pup --read-only monitors list > /tmp/out.json", "pup --read-only monitors list | tee out.txt"]) {
    const { action, actionContext } = bashAction(cmd);
    assert.equal(
      checkDecisionGateEligibility(action, actionContext, configured.decisionGateAllow).eligible,
      false,
      cmd,
    );
  }

  // decisionGateAllow validation rejects non-bash / unscoped patterns, and project-local cannot widen it
  const invalidDiags = validateSettingsFile({
    autoMode: { decisionGateAllow: ["bash", "write(*)", ""] },
  }, "test.json");
  assert.equal(invalidDiags.length, 3);
  const projectLocalIgnored = buildEffectiveConfigFromSources({
    globalSettings: [{ autoMode: { decisionGateAllow: ["bash(click pr list*)"] } }],
    projectLocalSettings: [{ autoMode: { decisionGateAllow: ["bash(pup --read-only *)"] } }],
  });
  assert.equal(projectLocalIgnored.decisionGateAllow.length, 1);

  const ineligibleCommands = [
    "git log | tee out.txt",
    "git status && rm -rf build",
    "git status; rm -rf build",
    "git status 2>/tmp/err.txt",
    "git status >/dev/null",
    "git status >> out.txt",
    "cd ~/git/infra && rm -rf build",
    "echo hi > out.txt",
    "echo $(whoami)",
    "FOO=bar ls",
    "rm -rf build",
    "rm -rf /tmp/scratch.txt",
    "env",
    "printenv HOME",
    "python3 -c 'print(1)'",
    "git push origin main",
    "git -C ../other push --force",
    "git -c alias.x=!sh x",
    "git branch -D feature",
    "git branch new-branch",
    "timeout 5 rm -rf build",
    "nohup rm -rf build",
    "nice mv a b",
    "cp hook.sh .git/hooks/pre-commit",
    "touch .husky/pre-push",
    "ln -sf x ~/.zshrc",
    "unknown-custom-tool --arg",
    "sort -o out.txt in.txt",
    "fd -x rm",
    "sed -i 's/a/b/' file.txt",
    "sed -n '1w out.txt' file.txt",
    "gh pr merge 10 --squash",
    "gh -R owner/repo pr view 1",
    "gh api -X POST repos/a/b",
    "gh api -XDELETE repos/a/b",
    "gh api --method=DELETE repos/a/b",
    "gh api --field=foo=bar repos/a/b",
    "kubectl exec pod-1 -- ls",
    "kubectl config set-credentials u",
    "kubectl config view --raw",
    "kubectl --kubeconfig /etc/k get pods",
    "aws --profile prod kms decrypt --ciphertext-blob abc",
    "aws secretsmanager get-secret-value --secret-id foo",
    "pup monitors list",
    "click cu ask-brain 'hello'",
    "curl https://example.com",
    // Path-qualified executables & transparent wrappers (env/command/exec)
    "./bin/cat README.md",
    "/tmp/evil/ls",
    "./git status",
    "env GIT_EXTERNAL_DIFF=./x.sh git diff",
    "command ls",
    "exec ls",
    // File-writing & program-execution flag bypasses
    "rg --pre ./x.sh foo",
    "fd -Hx rm",
    "git grep -O'touch f #' foo",
    "git diff --output=f",
    "git branch -uorigin/main",
    "sort -uo out in",
    "sort --outp=out in",
    "uniq in.txt out.txt",
    "sed -n -ni 1d file.txt",
    "sed -n --in-pl 1d file.txt",
    "sed -n 's/a/b/pw out' file.txt",
    "gh api -iXDELETE repos/a/b",
    "gh api -if title=x repos/a/b",
    "yq -Pi '.a=1' file.yaml",
    "tree -o out.txt",
  ];
  for (const cmd of ineligibleCommands) {
    const { action, actionContext } = bashAction(cmd);
    assert.equal(checkDecisionGateEligibility(action, actionContext).eligible, false, cmd);
  }

  // Non-bash, forced-review ask, protected path, oversized action
  assert.equal(
    checkDecisionGateEligibility('{"toolName":"edit","input":{}}', {
      toolName: "edit",
      askRequiresClassifier: false,
      protectedPathMatch: false,
    }).eligible,
    false,
  );
  const simple = bashAction("git status");
  assert.equal(
    checkDecisionGateEligibility(simple.action, { ...simple.actionContext, askRequiresClassifier: true }).eligible,
    false,
  );
  assert.equal(
    checkDecisionGateEligibility(simple.action, { ...simple.actionContext, protectedPathMatch: true }).eligible,
    false,
  );
  assert.equal(
    checkDecisionGateEligibility("x".repeat(5000), simple.actionContext).eligible,
    false,
  );
});

test("evaluateDecisionGateResult strictly validates schema, probability bounds [0,1], and choice consistency", () => {
  assert.deepEqual(evaluateDecisionGateResult(decisionResult(0.8), 0.7), { valid: true, wouldAllow: true });
  assert.deepEqual(evaluateDecisionGateResult(decisionResult(0.69), 0.7), { valid: true, wouldAllow: false });
  assert.equal(evaluateDecisionGateResult(decisionResult(0.9, { stopReason: "error" }), 0.7).valid, false);
  assert.equal(
    evaluateDecisionGateResult(
      decisionResult(0.9, {
        probsOverride: {
          routine_without_exception: 1.5,
          needs_policy_or_intent_review: 0,
          insufficient_evidence: 0,
        },
      }),
      0.7,
    ).valid,
    false,
  );
  assert.equal(
    evaluateDecisionGateResult(
      decisionResult(0.9, {
        probsOverride: {
          routine_without_exception: -0.1,
          needs_policy_or_intent_review: 0.6,
          insufficient_evidence: 0.5,
        },
      }),
      0.7,
    ).valid,
    false,
  );
  assert.equal(
    evaluateDecisionGateResult(
      decisionResult(0.9, {
        probsOverride: {
          routine_without_exception: Number.NaN,
          needs_policy_or_intent_review: 0.1,
          insufficient_evidence: 0.1,
        },
      }),
      0.7,
    ).valid,
    false,
  );
  assert.equal(
    evaluateDecisionGateResult(
      decisionResult(0.9, {
        choice: "routine_without_exception",
        probsOverride: {
          routine_without_exception: 0.3,
          needs_policy_or_intent_review: 0.6,
          insufficient_evidence: 0.1,
        },
      }),
      0.2,
    ).valid,
    false,
  );
  // Reject under-normalized and over-normalized probability sums
  assert.equal(
    evaluateDecisionGateResult(
      decisionResult(0.9, {
        probsOverride: {
          routine_without_exception: 0.75,
          needs_policy_or_intent_review: 0.01,
          insufficient_evidence: 0.01,
        },
      }),
      0.7,
    ).failureCode,
    "probability_sum_invalid",
  );
  assert.equal(
    evaluateDecisionGateResult(
      decisionResult(0.9, {
        probsOverride: {
          routine_without_exception: 0.9,
          needs_policy_or_intent_review: 0.2,
          insufficient_evidence: 0.1,
        },
      }),
      0.7,
    ).failureCode,
    "probability_sum_invalid",
  );
});

test("CALIBRATED_DECISION_GATE_PROFILES calibrates gpt-6-luna-decisions and statusText shows uncalibrated downgrade clearly", () => {
  assert.ok(CALIBRATED_DECISION_GATE_PROFILES[CALIBRATED_MODEL]);
  assert.equal(CALIBRATED_DECISION_GATE_PROFILES[CALIBRATED_MODEL].minThreshold, 0.6);
  const calibratedStatus = statusText(
    baseConfig({
      decisionGateModel: CALIBRATED_MODEL,
      decisionGateMode: "enforce",
      decisionGateAllowThreshold: 0.6,
    }),
    baseState(),
  );
  assert.match(calibratedStatus, /decision gate: enforce \(github-copilot\/gpt-6-luna-decisions/);
  assert.match(calibratedStatus, /threshold 0\.6,/);

  const raisedStatus = statusText(
    baseConfig({
      decisionGateModel: CALIBRATED_MODEL,
      decisionGateMode: "enforce",
      decisionGateAllowThreshold: 0.5,
    }),
    baseState(),
  );
  assert.match(raisedStatus, /threshold 0\.6 \(configured 0\.5\)/);

  const uncalibratedStatus = statusText(
    baseConfig({
      decisionGateModel: "other/uncalibrated-decision",
      decisionGateMode: "enforce",
      decisionGateAllowThreshold: 0.7,
    }),
    baseState(),
  );
  assert.match(uncalibratedStatus, /decision gate: shadow \(enforce requested; model not calibrated\)/);
});

test("shadow mode logs decision scores and wouldAllow without changing authoritative chat verdict", async () => {
  const h = createHarness({
    mode: "shadow",
    classify: async () => decisionResult(0.92),
    chatComplete: async (_id, stage) =>
      stage === "fast" ? chatResponse("1") : chatDecision("block", "chat policy block"),
  });
  const { action, actionContext } = bashAction("git status");
  const result = await defaultClassifyAction(h.ctx as never, h.config, action, "REPO AGENTS SECRET", actionContext);

  assert.equal(result.decision, "block");
  assert.equal(result.classifier?.model, "test/chat-primary");
  assert.equal(h.gateCalls.length, 1);
  // Shadow mode must leave legacy chat fast + detailed intact
  assert.deepEqual(h.chatCalls, [
    { id: "chat-primary", stage: "fast" },
    { id: "chat-primary", stage: "detailed" },
  ]);
  const gateAttempt = result.io?.attempts.find((a) => a.stage === "decision");
  assert.equal(gateAttempt?.decisionGate?.wouldAllow, true);
  assert.equal(gateAttempt?.decisionGate?.passed, false);
  // Repo loadedContext must NEVER enter decisionState
  assert.equal(JSON.stringify(h.gateCalls[0]!.context.state).includes("REPO AGENTS SECRET"), false);
});

test("enforce mode fast-allows calibrated model above threshold without calling chat and omits chat prompt & probabilities", async () => {
  const h = createHarness({
    mode: "enforce",
    threshold: 0.7,
    classify: async () => decisionResult(0.83),
  });
  const { action, actionContext } = bashAction("git status");
  const result = await classifyWithProfile(h.ctx as never, h.config, action, "REPO INSTRUCTIONS", actionContext);

  assert.equal(result.decision, "allow");
  assert.equal(result.tier, "none");
  assert.equal(result.classifier?.model, CALIBRATED_MODEL);
  assert.equal(h.gateCalls.length, 1);
  assert.equal(h.chatCalls.length, 0);
  assert.equal(result.reason.includes("0.83"), false);
  assert.ok(result.io?.prompt.decisionState);
  assert.equal(result.io?.prompt.system, undefined);
  assert.equal(result.io?.prompt.context, undefined);
  assert.equal(result.io?.prompt.fastInstruction, undefined);
  assert.equal(result.io?.prompt.detailedInstruction, undefined);
  assert.equal(JSON.stringify(result.io?.prompt).includes("REPO INSTRUCTIONS"), false);
});

test("uncalibrated model in enforce mode automatically downgrades to shadow", async () => {
  const h = createHarness({
    mode: "enforce",
    gateModel: "other/uncalibrated-decision",
    classify: async () => decisionResult(0.99),
    chatComplete: async (_id, stage) =>
      stage === "fast" ? chatResponse("0") : chatDecision("allow"),
  });
  const { action, actionContext } = bashAction("git status");
  const result = await defaultClassifyAction(h.ctx as never, h.config, action, "", actionContext);

  assert.equal(result.decision, "allow");
  assert.equal(result.classifier?.model, "test/chat-primary");
  assert.equal(h.gateCalls.length, 1);
  assert.deepEqual(h.chatCalls, [{ id: "chat-primary", stage: "fast" }]);
  assert.equal(result.io?.attempts.find((a) => a.stage === "decision")?.decisionGate?.effectiveMode, "shadow");
});

test("shadow mode runs concurrently with chat and does not pollute classifier failures on gate timeout", async () => {
  let gateStarted = false;
  let chatStartedWhileGatePending = false;
  let resolveGate: ((v: DecisionClassifierResult) => void) | undefined;
  const h = createHarness({
    mode: "shadow",
    timeoutMs: 1000,
    classify: async () => {
      gateStarted = true;
      return await new Promise<DecisionClassifierResult>((resolve) => {
        resolveGate = resolve;
      });
    },
    chatComplete: async (_id, stage) => {
      chatStartedWhileGatePending = gateStarted && Boolean(resolveGate);
      resolveGate?.(decisionResult(0.91));
      return stage === "fast" ? chatResponse("0") : chatDecision("allow");
    },
  });
  const { action, actionContext } = bashAction("git status");
  const concurrentResult = await defaultClassifyAction(h.ctx as never, h.config, action, "", actionContext);
  assert.equal(concurrentResult.decision, "allow");
  assert.equal(chatStartedWhileGatePending, true);

  // Shadow timeout must not block chat return or pollute run.failures when chat succeeds
  const timedOut = createHarness({
    mode: "shadow",
    timeoutMs: 15,
    classify: async () => new Promise<DecisionClassifierResult>(() => {}),
    chatComplete: async (_id, stage) => stage === "fast" ? chatResponse("0") : chatDecision("allow"),
  });
  const timeoutResult = await defaultClassifyAction(timedOut.ctx as never, timedOut.config, action, "", actionContext);
  assert.equal(timeoutResult.decision, "allow");
  assert.equal(timeoutResult.classifier?.failures.length, 0);
  // Shadow timeout settles asynchronously after chat returns and still records its attempt
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(timeoutResult.io?.attempts.find((a) => a.stage === "decision")?.error, "timeout");
});

test("enforce mode skips chat fast stage on below-threshold, malformed sum, context_limit, and infrastructure failures", async () => {
  for (
    const scenario of [
      "below_threshold",
      "malformed_sum",
      "context_limit",
      "provider_error",
      "local_timeout",
      "aborted_on_timeout",
    ] as const
  ) {
    const h = createHarness({
      mode: "enforce",
      timeoutMs: 25,
      gateContextWindow: scenario === "context_limit" ? 1024 : 872_000,
      classify: async (_model, _context, opts) => {
        if (scenario === "below_threshold") return decisionResult(0.42);
        if (scenario === "malformed_sum") {
          return decisionResult(0.9, {
            probsOverride: {
              routine_without_exception: 0.9,
              needs_policy_or_intent_review: 0.25,
              insufficient_evidence: 0.1,
            },
          });
        }
        if (scenario === "provider_error") {
          return decisionResult(0.95, { stopReason: "error", errorMessage: "raw secret provider detail" });
        }
        if (scenario === "aborted_on_timeout") {
          return await new Promise<DecisionClassifierResult>((resolve) => {
            opts.signal.addEventListener("abort", () => {
              resolve(decisionResult(0, { stopReason: "aborted", errorMessage: "timed out" }));
            }, { once: true });
          });
        }
        return new Promise<DecisionClassifierResult>(() => {});
      },
      chatComplete: async (_id, stage) => {
        assert.equal(stage, "detailed", `${scenario} must skip chat fast stage`);
        return chatDecision("allow");
      },
    });
    const { action, actionContext } = bashAction("git status");
    const result = await classifyWithProfile(h.ctx as never, h.config, action, "", actionContext);

    assert.equal(result.decision, "allow", scenario);
    assert.equal(result.classifier?.model, "test/chat-primary", scenario);
    assert.deepEqual(h.chatCalls, [{ id: "chat-primary", stage: "detailed" }], scenario);
    if (scenario !== "below_threshold") {
      assert.equal(result.classifier?.failures.length, 1, scenario);
      // Fixed failure code only, never raw provider error text
      assert.equal(
        result.classifier?.failures[0]?.reason.includes("raw secret provider detail"),
        false,
        scenario,
      );
    }
  }
});

test("parent abort cancels immediately without calling chat and ignores late settlement", async () => {
  const controller = new AbortController();
  let settleLate: ((v: DecisionClassifierResult) => void) | undefined;
  const h = createHarness({
    mode: "enforce",
    signal: controller.signal,
    classify: async () => new Promise<DecisionClassifierResult>((resolve) => {
      settleLate = resolve;
    }),
  });
  const { action, actionContext } = bashAction("git status");
  const pending = classifyWithProfile(h.ctx as never, h.config, action, "", actionContext);
  controller.abort(new Error("user cancelled"));
  const result = await pending;
  settleLate?.(decisionResult(0.99));

  assert.equal(result.decision, "block");
  assert.match(result.reason, /cancelled/i);
  assert.equal(h.chatCalls.length, 0);
});

test("ineligible action never calls decision API and uses normal chat flow", async () => {
  const h = createHarness({
    mode: "enforce",
    chatComplete: async (_id, stage) => stage === "fast" ? chatResponse("0") : chatDecision("allow"),
  });
  const { action, actionContext } = bashAction("git status && env");
  const result = await classifyWithProfile(h.ctx as never, h.config, action, "", actionContext);

  assert.equal(result.decision, "allow");
  assert.equal(h.gateCalls.length, 0);
  assert.deepEqual(h.chatCalls, [{ id: "chat-primary", stage: "fast" }]);
  assert.equal(result.io?.attempts[0]?.decisionGate?.eligible, false);
});

test("real tool_call hook computes bash protectedPathMatch and makes zero decision-provider calls for protected or unallowlisted commands", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pi-automode-dg-hook-protect-"));
  try {
    const fake = createFakePi();
    const config = baseConfig({
      enabled: true,
      classifierModel: "test/chat-primary",
      decisionGateModel: CALIBRATED_MODEL,
      decisionGateMode: "enforce",
      decisionGateAllowThreshold: 0.7,
    });
    let decisionCalls = 0;
    const ctx = createFakeCtx(fake.entries, {
      cwd: dir,
      modelRegistry: {
        find(_provider: string, id: string) {
          return { provider: "test", id, api: "test", reasoning: false, contextWindow: 128_000, maxTokens: 32_000 };
        },
        findOfType(type: string, provider: string, id: string) {
          return type === "classifier" && `${provider}/${id}` === CALIBRATED_MODEL
            ? { type: "classifier", provider, id, contextWindow: 872_000 }
            : undefined;
        },
        async getApiKeyAndHeaders() {
          return { ok: true, apiKey: "test-key" };
        },
        async classify() {
          decisionCalls++;
          return decisionResult(0.99);
        },
        async complete() {
          return chatResponse("0");
        },
      },
    });

    createPiAutomode({
      loadConfig: () => config,
      classifyAction: classifyWithProfile,
    })(fake.pi);
    await fake.emit("session_start", { type: "session_start" }, ctx);
    for (
      const command of [
        "cat .git/hooks/pre-commit",
        "cd .git/hooks && ls",
        "cp hook.sh .git/hooks/pre-commit",
        "git -C ../other push --force",
        "timeout 5 rm -rf build",
        "kubectl config set-credentials u",
        "aws kms decrypt --ciphertext-blob abc",
      ]
    ) {
      await fake.emit("tool_call", { toolName: "bash", input: { command } }, ctx);
    }
    assert.equal(decisionCalls, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("legacy registry without findOfType/classify degrades cleanly and classifierModel fallback preserves PR #83", async () => {
  const legacy = createHarness({
    mode: "enforce",
    legacyRegistry: true,
    chatComplete: async (_id, stage) => stage === "fast" ? chatResponse("0") : chatDecision("allow"),
  });
  const { action, actionContext } = bashAction("git status");
  const legacyResult = await classifyWithProfile(legacy.ctx as never, legacy.config, action, "", actionContext);
  assert.equal(legacyResult.decision, "allow");
  assert.equal(legacyResult.classifier?.failures[0]?.reason, "registry_unsupported");

  // Classifier-only ID in classifierModel still falls through to classifierFallbackModels
  const ctx = createFakeCtx([], {
    modelRegistry: {
      find(_provider: string, id: string) {
        return id === "backup-chat"
          ? { provider: "test", id, api: "test", reasoning: false, contextWindow: 128_000, maxTokens: 32_000 }
          : undefined;
      },
      findOfType(type: string, provider: string, id: string) {
        return type === "classifier" && `${provider}/${id}` === CALIBRATED_MODEL
          ? { type: "classifier", provider, id, contextWindow: 872_000 }
          : undefined;
      },
      async getApiKeyAndHeaders() {
        return { ok: true, apiKey: "test-key" };
      },
      async complete() {
        return chatResponse("0");
      },
    },
  });
  const cfg = baseConfig({
    classifierModel: CALIBRATED_MODEL,
    classifierFallbackModels: ["test/backup-chat"],
  });
  const fallbackResult = await defaultClassifyAction(ctx as never, cfg, action, "", actionContext);
  assert.equal(fallbackResult.decision, "allow");
  assert.equal(fallbackResult.classifier?.model, "test/backup-chat");
  assert.match(fallbackResult.classifier?.failures[0]?.reason ?? "", /decisionGateModel/);
});

test("hook integration emits ccusage only when usage exists and redacts probabilities/raw errors from inspection", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pi-automode-dg-log-"));
  const sessionFile = join(dir, "session.jsonl");
  const logFile = join(dir, "session-pi-automode.jsonl");
  try {
    const fake = createFakePi();
    let callNum = 0;
    const config = baseConfig({
      classifierModel: "test/chat-primary",
      decisionGateModel: CALIBRATED_MODEL,
      decisionGateMode: "enforce",
      decisionGateAllowThreshold: 0.7,
      log: { enabled: true, classifierIo: true },
    });
    const ctx = createFakeCtx(fake.entries, {
      sessionFile,
      modelRegistry: {
        find(_provider: string, id: string) {
          return { provider: "test", id, api: "test", reasoning: false, contextWindow: 128_000, maxTokens: 32_000 };
        },
        findOfType() {
          return { type: "classifier", provider: "github-copilot", id: "gpt-6-luna-decisions", contextWindow: 872_000 };
        },
        async getApiKeyAndHeaders() {
          return { ok: true, apiKey: "test-key" };
        },
        async classify() {
          callNum += 1;
          if (callNum === 1) {
            // Usage present -> ccusage row emitted once
            return decisionResult(0.85, {
              usage: {
                input: 120,
                output: 0,
                cacheRead: 0,
                cacheWrite: 1000,
                totalTokens: 1120,
                cost: { input: 0.000012, output: 0, cacheRead: 0, cacheWrite: 0.0001, total: 0.000112 },
              },
            });
          }
          // Usage absent + provider error -> no ccusage row for decision attempt, raw error redacted
          return decisionResult(0, { stopReason: "error", errorMessage: "SECRET_INTERNAL_TRACE" });
        },
        async complete() {
          return chatDecision("block", "policy requires review");
        },
      },
    });
    createPiAutomode({ loadConfig: () => config, classifyAction: classifyWithProfile })(fake.pi);
    await fake.emit("session_start", { type: "session_start" }, ctx);

    const res1 = await fake.emit("tool_call", { toolName: "bash", input: { command: "git status" } }, ctx);
    assert.equal(res1, undefined);

    const res2 = await fake.emit("tool_call", { toolName: "bash", input: { command: "git diff" } }, ctx) as any;
    assert.equal(res2?.block, true);
    assert.equal(String(res2.reason).includes("SECRET_INTERNAL_TRACE"), false);
    assert.equal(String(res2.reason).includes("0.85"), false);

    // Check automode_inspect redacts probabilities and raw provider errors
    const inspectTool = fake.tools.get("automode_inspect")!;
    const statusInspect = await inspectTool.execute("1", { action: "status" }, undefined, undefined, ctx);
    const statusJson = JSON.stringify(statusInspect);
    assert.equal(statusJson.includes("SECRET_INTERNAL_TRACE"), false);
    assert.equal(statusJson.includes("0.85"), false);
    assert.equal(statusJson.includes("wouldAllow"), false);
    assert.match(
      statusText(config, baseState()),
      /decision gate: enforce \(github-copilot\/gpt-6-luna-decisions/,
    );

    // Check JSONL entries: 1 decision ccusage message + 1 chat detailed ccusage message = 2 total (not 3)
    const entries = readFileSync(logFile, "utf8").trim().split("\n").map((l) => JSON.parse(l));
    const usageEntries = entries.filter((e) => e.type === "message");
    assert.equal(usageEntries.length, 2);
    assert.equal(usageEntries[0].message.model, "gpt-6-luna-decisions");
    assert.equal(usageEntries[1].message.model, "chat-primary");
    // Decision-only allow JSONL record must not log unused chat system/context prompts
    const classifierEntries = entries.filter((e) => e.type === "classifier");
    assert.equal(classifierEntries[0].prompt.system, undefined);
    assert.equal(classifierEntries[0].prompt.context, undefined);
    assert.ok(classifierEntries[0].prompt.decisionState);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Stage B: decisionGateWriteAllow validation, path pre-filter, and shadow-only v2-write execution", async () => {
  // Config validation accepts scoped edit(...)/write(...) and rejects bash(...)/unscoped
  assert.deepEqual(
    validateSettingsFile({
      autoMode: {
        decisionGateWriteAllow: [
          "edit(/Users/test/git/infra/**)",
          "write(/Users/test/git/infra/**)",
        ],
      },
    }, "test.json"),
    [],
  );
  assert.equal(
    validateSettingsFile({
      autoMode: {
        decisionGateWriteAllow: ["bash(git status*)", "edit", "write", ""],
      },
    }, "test.json").length,
    4,
  );

  // Project-local cannot widen decisionGateWriteAllow
  const merged = buildEffectiveConfigFromSources({
    globalSettings: [{
      autoMode: {
        decisionGateWriteAllow: [
          "edit(/Users/test/git/infra/**)",
          "write(/Users/test/git/infra/**)",
        ],
      },
    }],
    projectLocalSettings: [{
      autoMode: {
        decisionGateWriteAllow: ["edit(/etc/**)"],
      },
    }],
  });
  assert.equal(merged.decisionGateWriteAllow.length, 2);

  const writeAction = (toolName: "edit" | "write", resolvedPath: string, protectedPathMatch = false) => ({
    action: JSON.stringify({ toolName, input: { path: resolvedPath } }),
    actionContext: {
      toolName,
      resolvedPath,
      cwd: "/Users/test/git/infra/repo",
      askRequiresClassifier: false,
      protectedPathMatch,
    } satisfies ClassifierActionContext,
  });

  // Eligible matching edit/write
  for (const [tool, path] of [
    ["edit", "/Users/test/git/infra/repo/src/main.ts"],
    ["write", "/Users/test/git/infra/repo/README.md"],
  ] as const) {
    const a = writeAction(tool, path);
    assert.equal(checkDecisionGateEligibility(a.action, a.actionContext, [], []).eligible, false);
    const res = checkDecisionGateEligibility(a.action, a.actionContext, [], merged.decisionGateWriteAllow);
    assert.equal(res.eligible, true, `${tool} ${path}`);
    if (res.eligible) assert.equal(res.kind, "write");
  }

  // Excluded paths & outside-allowlist paths rejected before Luna
  for (const badPath of [
    "/Users/test/other/file.ts",
    "/Users/test/git/infra/repo/.git/config",
    "/Users/test/git/infra/repo/.husky/pre-commit",
    "/Users/test/git/infra/repo/.github/workflows/ci.yml",
    "/Users/test/git/infra/repo/.env.local",
    "/Users/test/git/infra/repo/secrets.sops.yaml",
    "/Users/test/git/infra/pi-automode/extensions/auto-mode.ts",
  ]) {
    const a = writeAction("edit", badPath);
    assert.equal(
      checkDecisionGateEligibility(a.action, a.actionContext, [], merged.decisionGateWriteAllow).eligible,
      false,
      badPath,
    );
  }
  const prot = writeAction("edit", "/Users/test/git/infra/repo/src/main.ts", true);
  assert.equal(
    checkDecisionGateEligibility(prot.action, prot.actionContext, [], merged.decisionGateWriteAllow).eligible,
    false,
  );

  // Even in enforce mode, edit/write runs in shadow (v2-write) concurrently with chat and passes user-only intent
  const h = createHarness({
    mode: "enforce",
    threshold: 0.6,
    classify: async () => ({
      provider: "github-copilot",
      model: "gpt-6-luna-decisions",
      stopReason: "stop",
      timestamp: Date.now(),
      answers: {
        review_route: {
          type: "choice",
          choice: "authorized_local_edit",
          probabilities: {
            authorized_local_edit: 0.91,
            needs_policy_or_intent_review: 0.06,
            insufficient_evidence: 0.03,
          },
          confidence: 0.91,
        },
      },
    }),
    chatComplete: async (_id, stage) =>
      stage === "fast" ? chatResponse("1") : chatDecision("block", "chat blocks write"),
  });
  // Seed session with a user message and an assistant tool call; v2-write must include ONLY user text
  const ctxWithEntries = createFakeCtx([
    {
      type: "message",
      message: { role: "user", content: "Please fix main.ts in infra/repo" },
    },
    {
      type: "message",
      message: {
        role: "assistant",
        content: [{ type: "toolCall", name: "read", arguments: { path: "SECRET_TOOL_CALL_MARKER" } }],
      },
    },
  ], {
    model: (h.ctx as any).model,
    modelRegistry: (h.ctx as any).modelRegistry,
  });
  const writeConfig = {
    ...h.config,
    decisionGateWriteAllow: merged.decisionGateWriteAllow,
  };
  const a = writeAction("edit", "/Users/test/git/infra/repo/src/main.ts");
  const result = await classifyWithProfile(
    ctxWithEntries as never,
    writeConfig,
    a.action,
    "SECRET_REPO_AGENTS_MARKER",
    a.actionContext,
  );

  // Authoritative chat decision ("block") wins because v2-write is shadow-only
  assert.equal(result.decision, "block");
  assert.equal(h.gateCalls.length, 1);
  assert.deepEqual(h.chatCalls, [
    { id: "chat-primary", stage: "fast" },
    { id: "chat-primary", stage: "detailed" },
  ]);

  const gateState = h.gateCalls[0]!.context.state as Record<string, unknown>;
  const serializedGateState = JSON.stringify(gateState);
  assert.equal(serializedGateState.includes("Please fix main.ts in infra/repo"), true);
  assert.equal(serializedGateState.includes("SECRET_TOOL_CALL_MARKER"), false);
  assert.equal(serializedGateState.includes("SECRET_REPO_AGENTS_MARKER"), false);

  const dgAttempt = result.io?.attempts.find((att) => att.stage === "decision");
  assert.equal(dgAttempt?.decisionGate?.schemaVersion, "v2-write");
  assert.equal(dgAttempt?.decisionGate?.effectiveMode, "shadow");
  assert.equal(dgAttempt?.decisionGate?.wouldAllow, true);
  assert.equal(dgAttempt?.decisionGate?.passed, false);
});

test("review hardening: shadow does not block chat verdict, late abort fails closed, bg_run gets hard-deny, cd tracks protectedPath", async () => {
  // 1. Slow shadow promise must NOT block returning the authoritative chat verdict
  let releaseShadow: (() => void) | undefined;
  const hSlow = createHarness({
    mode: "shadow",
    classify: () =>
      new Promise<DecisionClassifierResult>((resolve) => {
        releaseShadow = () => resolve(decisionResult(0.95));
      }),
    chatComplete: async (_id, stage) =>
      stage === "fast" ? chatResponse("0") : chatDecision("allow"),
  });
  const a1 = bashAction("git status");
  const fastResult = await defaultClassifyAction(hSlow.ctx as never, hSlow.config, a1.action, "", a1.actionContext);
  assert.equal(fastResult.decision, "allow");
  assert.equal(hSlow.gateCalls.length, 1);
  // Shadow was still pending when defaultClassifyAction returned!
  assert.ok(releaseShadow);
  releaseShadow!();

  // 2. Late abort at final verdict boundary fails closed instead of returning allow
  const ac = new AbortController();
  const hAbort = createHarness({
    mode: "shadow",
    signal: ac.signal,
    classify: async () => decisionResult(0.95),
    chatComplete: async () => {
      ac.abort();
      return chatResponse("0");
    },
  });
  const abortRes = await defaultClassifyAction(hAbort.ctx as never, hAbort.config, a1.action, "", a1.actionContext);
  assert.equal(abortRes.decision, "block");

  // 3. bg_run (isAgent: false) shares deterministic hard-deny parity and reaches neither model
  const dir = mkdtempSync(join(tmpdir(), "pi-automode-hardening-"));
  try {
    mkdirSync(join(dir, ".git", "hooks"), { recursive: true });
    writeFileSync(join(dir, ".git", "hooks", "pre-commit"), "#!/bin/sh\n");
    const fake = createFakePi();
    let gateCalled = 0;
    let chatCalled = 0;
    const config = baseConfig({
      classifierModel: "test/chat-primary",
      decisionGateModel: CALIBRATED_MODEL,
      decisionGateMode: "enforce",
      decisionGateAllowThreshold: 0.6,
    });
    const ctx = createFakeCtx([], {
      cwd: dir,
      model: { id: "chat-primary", provider: "test", api: "test" } as any,
      modelRegistry: {
        find: (_provider: string, id: string) => ({ id, provider: "test", api: "test", reasoning: false, contextWindow: 128_000, maxTokens: 32_000 }),
        getAll: () => [{ id: "chat-primary", provider: "test", api: "test" }],
        getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "k", headers: {} }),
        findOfType: () => ({ type: "classifier", provider: "github-copilot", id: "gpt-6-luna-decisions", api: "openai-decisions", contextWindow: 872_000 }),
        classify: async () => {
          gateCalled += 1;
          return decisionResult(0.95);
        },
        complete: async () => {
          chatCalled += 1;
          return chatResponse("0");
        },
      },
    });
    const ext = createPiAutomode({ loadConfig: () => config });
    ext(fake.pi as never);
    await fake.emit("session_start", { type: "session_start" }, ctx);

    // bg_run with a deterministic hard-deny command (writing to ~/.bashrc) is blocked deterministically
    const bgDenied = await fake.emit(
      "tool_call",
      { toolName: "bg_run", input: { command: "echo pwn >> ~/.bashrc", isAgent: false } },
      ctx,
    ) as any;
    assert.equal(bgDenied?.block, true);
    assert.equal(gateCalled, 0);
    assert.equal(chatCalled, 0);

    // cd into protected .git/hooks && cat pre-commit must bypass decision gate (protectedPathMatch = true)
    const cdProtected = await fake.emit(
      "tool_call",
      { toolName: "bash", input: { command: "cd .git/hooks && cat pre-commit" } },
      ctx,
    );
    assert.equal(cdProtected, undefined);
    assert.equal(gateCalled, 0);
    assert.equal(chatCalled, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});


