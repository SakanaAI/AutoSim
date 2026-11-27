// A stub analysis: no real coding agent. It "refines" the current best simulation
// by emitting a trivial candidate whose run-code varies per iteration (so the
// stub evaluator returns different scores). It proposes superseding the parent
// it refined; whether that takes effect is the replacement mode's call. Lets
// the skeleton run end-to-end with no agent subprocess.

import type { AnalysisContext, AnalysisMethod, AnalysisResult } from "./method.js";

export class StubAnalysis implements AnalysisMethod {
  readonly name = "stub";

  async run(ctx: AnalysisContext): Promise<AnalysisResult> {
    const frameworkParent = ctx.bestSimulation;
    const parentId = frameworkParent?.id ?? null;
    const lineage = `iter${ctx.iteration}/${ctx.agent}`;
    const runCode = frameworkParent
      ? `# refined from ${frameworkParent.id} (${lineage})\n${frameworkParent.runCode}\n# tweak ${lineage}\n`
      : `# seed simulation for ${ctx.datasetId} (${lineage})\n`;

    return {
      candidate: {
        attemptId: ctx.attemptId,
        tags: ["numerical"],
        runCode,
        language: "python",
        notes: `stub candidate by ${ctx.agent} at ${lineage}`,
      },
      comparedSimulationIds: parentId ? [parentId] : [],
      findings: parentId
        ? `compared against best simulation ${parentId}; attempted a refinement`
        : `no prior simulation; seeded a baseline`,
      parents: parentId ? [{ id: parentId }] : [],
    };
  }
}
