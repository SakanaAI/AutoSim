// The in-run skill renderer. Pure and hermetic: run toggles + probe results in, files out.
//
// Most of these are NEGATIVE assertions, and deliberately so. The renderer's risk is not that it
// forgets a sentence — it is that it makes every run carry a dataset hint, an
// imposed scalar objective, or a hidden-target leak in a durable file that nobody re-reads.

import { describe, it, expect } from "vitest";
import { mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";

import {
  renderAgentSkill,
  writeAgentSkill,
  skillContentSha256,
  SKILL_ROUTER_FILE,
  SKILL_HUB_FILE,
  SKILL_ROUTER_MAX_BYTES,
  SKILL_CHAPTER_MAX_BYTES,
  type SkillRunFacts,
} from "./skill.js";
import { CAPABILITY_SHELF_LIMIT } from "../protocol/capabilityProtocol.js";

const facts = (over: Partial<SkillRunFacts> = {}): SkillRunFacts => ({
  language: "python",
  staticFields: false,
  observe: false,
 
  mc: "execution",
  pythonLibs: ["numpy", "scipy", "dedalus"],
  ...over,
});

const chapter = (bundle: ReturnType<typeof renderAgentSkill>, name: string): string | undefined =>
  bundle.files.find((f) => f.name === name)?.content;

const allText = (bundle: ReturnType<typeof renderAgentSkill>): string =>
  bundle.files.map((f) => f.content).join("\n");

describe("renderAgentSkill — tree shape", () => {
  it("always writes the router, the hub and the run-independent chapters", () => {
    const names = renderAgentSkill(facts()).files.map((f) => f.name);
    expect(names).toEqual([
      "AGENTS.md",
      "autosim/SKILL.md",
      "autosim/references/contract.md",
      "autosim/references/environment.md",
      "autosim/references/kb.md",
      "autosim/references/evaluation.md",
      "autosim/references/capabilities.md",
    ]);
  });

  it("adds the observation chapter only under observe=on", () => {
    expect(renderAgentSkill(facts({ observe: true })).files.map((f) => f.name))
      .toContain("autosim/references/observation.md");
    expect(renderAgentSkill(facts()).files.map((f) => f.name))
      .not.toContain("autosim/references/observation.md");
  });

  it("works the PROBE instruction through in observation.md and points contract.md at it", () => {
    const bundle = renderAgentSkill(facts({ observe: true }));
    const observation = chapter(bundle, "autosim/references/observation.md")!;
    const contract = chapter(bundle, "autosim/references/contract.md")!;

    // The worked form lives beside the tool that performs it.
    expect(observation).toContain("which operators explain dt-derivatives");
    expect(observation).toContain("autosim observe operator");
    expect(observation).toContain("--nonlinearity");
    expect(observation).toContain("--reduction");
    // And the three refusals are in the chapter, not only in the JSON the agent may never print.
    expect(observation).toContain("EFFECTIVE symbol");
    expect(observation).toContain("destroys a direction-dependent one");
    expect(observation).toContain("derivativeStress");
    // contract.md keeps the instruction and gains the pointer.
    expect(contract).toContain("PROBE the data here");
    expect(contract).toContain("`observation.md` works that instruction through");
  });

  it("keeps the full PROBE sentence in contract.md when there is no observation chapter", () => {
    // The absence of this sentence suppresses fit authorship. Relocating it into a chapter that only renders under observe=on would delete it
    // outright for every observe=off run — the regression this pins.
    const bundle = renderAgentSkill(facts({ observe: false }));
    expect(bundle.files.map((f) => f.name)).not.toContain("autosim/references/observation.md");
    const contract = chapter(bundle, "autosim/references/contract.md")!;
    expect(contract).toContain(
      "measure spectra, dominant balances, which operators explain dt-derivatives, conservation.");
    expect(contract).not.toContain("observation.md");
  });

  it("keeps the router under the project-doc budget and every chapter cheap to re-read", () => {
    const bundle = renderAgentSkill(facts({
      observe: true, language: "julia", staticFields: true,
      juliaLibs: { available: ["WaterLily"], unavailable: ["Trixi", "Gridap"] },
    }));
    for (const file of bundle.files) {
      const cap = file.name === SKILL_ROUTER_FILE ? SKILL_ROUTER_MAX_BYTES : SKILL_CHAPTER_MAX_BYTES;
      expect(`${file.name}=${Buffer.byteLength(file.content)}`)
        .toBe(`${file.name}=${Math.min(Buffer.byteLength(file.content), cap)}`);
    }
    // AGGREGATE budget for the whole tree, in the heaviest configuration (every optional chapter on).
    // The per-chapter caps above are the real guard — this one keeps the TREE from growing by
    // accretion. Like SKILL_CHAPTER_MAX_BYTES, it moves only for a reason written down here.
    //
    // The largest contributions: capabilities.md carries the `manifest.runtime` block (`runtime` is
    // `.strict()` with required `language`/`entrypoint`, and the child hard-refuses a language
    // mismatch at preflight, so an agent must not have to invent it); environment.md carries the
    // julia fit-tooling list; observation.md carries the worked PROBE instruction (what
    // `autosim observe operator` measures, the term-list declaration with a runnable example, and
    // what each part of its output means, including the three things it refuses to hide: an
    // undeclared nonlinearity measures the EFFECTIVE symbol, a radial reduction destroys an angular
    // signature, shells above |λ|·dt ~0.5 are biased) and the reading guide for the basis sweep, the
    // trace-sign verdict, the |A2|/|A4| harmonic split and the null control. A tool the agent cannot
    // find is the same as a tool that does not exist, so the chapter carries the worked form. See
    // SKILL_CHAPTER_MAX_BYTES for why the guards belong in this file.
    expect(bundle.bytes).toBeLessThan(27_000);
  });

  it("gives SKILL.md codex-compatible frontmatter so a wrapper-side symlink install stays possible", () => {
    const hub = chapter(renderAgentSkill(facts()), SKILL_HUB_FILE)!;
    expect(hub.startsWith("---\nname: autosim\ndescription: ")).toBe(true);
    expect(hub).toMatch(/\n---\n/);
  });
});

describe("renderAgentSkill — the emission-discipline guard", () => {
  it("tells the agent, in the auto-injected router, that the chapters are not prerequisites", () => {
    // EMISSION_DISCIPLINE exists because the coding agent zero-emitted on ~64% of iterations
    // by over-exploring. A skill that reads as a checklist attacks that fix directly.
    const router = chapter(renderAgentSkill(facts()), SKILL_ROUTER_FILE)!;
    expect(router).toContain("reference, not prerequisites");
    expect(router).toContain("Every turn must end with runnable code");
    expect(router).toContain("re-read `autosim/references/contract.md`");
  });

  it("names the output contract in the router for both languages", () => {
    for (const language of ["python", "julia"]) {
      expect(chapter(renderAgentSkill(facts({ language })), SKILL_ROUTER_FILE)!)
        .toContain("Emit the candidate artifact set declared in your prompt's Output section");
    }
  });
});

describe("renderAgentSkill — scope discipline (what must NOT be in a durable file)", () => {
  const wide = renderAgentSkill(facts({
    observe: true, staticFields: true,
    mc: "mc1_finite",
  }));

  it("carries no dataset identity, physics or rubric", () => {
    const text = allText(wide).toLowerCase();
    for (const leak of [
      "rotation", "the_well",
      "waterlily.jl", "reynolds", "strouhal", "shedding", "cross-stream", "streamwise", "mask",
    ]) {
      expect(`${leak}:${text.includes(leak)}`).toBe(`${leak}:false`);
    }
  });

  it("names metric families but imposes no scalar objective", () => {
    const text = allText(wide);
    expect(text).toContain("scores your trajectory against hidden ground truth");
    expect(text).toContain("none is designated the thing to minimise");
    expect(text).not.toMatch(/minimi[sz]e (the )?(rmse|error)/i);
    expect(text).not.toContain("scored on rollout RMSE");
    expect(text).not.toMatch(/lower (rmse|error) is better/i);
  });

  it("leaks no held-out value, path or cheat catalogue", () => {
    const text = allText(wide);
    expect(text).not.toMatch(/\/home\/shared/);
    expect(text).not.toMatch(/testRmse|oodRmse|val_rmse=/);
    expect(text).not.toMatch(/known cheats/i);
  });

  it("never carries a credential-shaped value", () => {
    const text = allText(wide);
    expect(text).not.toMatch(/sk-[A-Za-z0-9]{8}/);
    expect(text).not.toMatch(/(api[_-]?key|secret|password|token)\s*[:=]\s*\S/i);
  });
});

describe("renderAgentSkill — run facts actually reach the chapters", () => {
  it("renders the 5-argument signature under static-fields, without naming any dataset's channels", () => {
    const contract = chapter(renderAgentSkill(facts({ staticFields: true })), "autosim/references/contract.md")!;
    expect(contract).toContain("rollout(initial_window, scalars, dt, n_steps, static_fields)");
    expect(contract).toContain("in the channel order your prompt names");
    const plain = chapter(renderAgentSkill(facts()), "autosim/references/contract.md")!;
    expect(plain).toContain("rollout(initial_window, scalars, dt, n_steps)");
    expect(plain).not.toContain("static_fields");
  });

  it("states the fit hook", () => {
    expect(chapter(renderAgentSkill(facts()), "autosim/references/contract.md"))
      .toContain("You MAY additionally define `fit(train)`");
  });

  // `manifest.runtime` is `.strict()` with REQUIRED `language`/`entrypoint`, and the child
  // hard-refuses a language mismatch at preflight. Without this chapter an agent authoring a
  // capability would have to invent the whole block.
  it("documents manifest.runtime in the RUN's language, and says a mismatch is fatal", () => {
    for (const [language, entry] of [["python", "solver.py"], ["julia", "solver.jl"]] as const) {
      const cap = chapter(
        renderAgentSkill(facts({ language })),
        "autosim/references/capabilities.md",
      )!;
      expect(cap, language).toContain(`"language": "${language}"`);
      expect(cap, language).toContain(`"entrypoint": "${entry}"`);
      // Every field of the strict schema is named, so nothing has to be invented and no unknown key
      // is guessed at (an unknown key is REJECTED, not ignored).
      for (const field of ["rollout", "fit", "configure", "projectLockSha256"]) {
        expect(cap, `${language}: ${field}`).toContain(`\`${field}\``);
      }
      // The consequence, stated: this is a preflight refusal, not a warning or a coercion.
      expect(cap, language).toMatch(/REFUSES a mismatch/);
      expect(cap, language).toMatch(/lost with no score/);
      // …and the OTHER language is never shown as a model to copy.
      expect(cap, language).not.toContain(`"language": "${language === "julia" ? "python" : "julia"}"`);
    }
  });

  it("gives a julia run fit tooling, not the python lists", () => {
    // §3.7: the ranked fitting-tool list sat inside the PYTHON branch of renderEnvironment, so a
    // julia run got NO fitting guidance at all.
    const env = chapter(renderAgentSkill(facts({
      language: "julia",
      juliaLibs: { available: ["WaterLily"], unavailable: ["Trixi"] },
    })), "autosim/references/environment.md")!;
    expect(env).toMatch(/backslash least-squares|A \\\\ b/);
    expect(env).toContain("LinearAlgebra");
    expect(env).toContain("LsqFit");
    // Optional packages are CONDITIONED on the probe, never asserted — the advertise-from-reality
    // rule this chapter already lives by.
    expect(env).toMatch(/only if the availability list/);
    expect(env).not.toContain("scipy.optimize");

    // The python chapter is untouched: its own list, and no julia tooling leaking in.
    const py = chapter(renderAgentSkill(facts()), "autosim/references/environment.md")!;
    expect(py).toContain("scipy.optimize");
    expect(py).not.toContain("LsqFit");
  });

  it("states the measured Python↔Julia marshalling facts on the julia contract only", () => {
    // Measured with julia 1.12.6. The dimension-order half is the only one
    // a wrong guess is SILENT about — everything else raises BoundsError — so it is the sentence
    // that has to be there.
    const jl = chapter(renderAgentSkill(facts({ language: "julia" })),
                       "autosim/references/contract.md")!;
    expect(jl).toContain("PyArray");
    expect(jl).toMatch(/NOT\s*\n?transposed|NOT transposed/);
    expect(jl).toContain("BoundsError");
    expect(jl).toContain("`train[1]` IS the first record");
    expect(jl).toMatch(/Return a `String`/);
    const py = chapter(renderAgentSkill(facts()), "autosim/references/contract.md")!;
    expect(py).not.toContain("PyArray");
    expect(py).not.toContain("BoundsError");
  });

  it("advertises the probed Julia packages positively AND negatively", () => {
    // A measured environment: the CFD stack loads, DifferentialEquations does not,
    // and the active project is the juliapkg per-venv env — not a named project.
    const env = chapter(renderAgentSkill(facts({
      language: "julia",
      juliaLibs: {
        available: ["WaterLily", "Trixi"], unavailable: ["DifferentialEquations", "OrdinaryDiffEq"],
        project: "/venv/julia_env/Project.toml", depot: "/home/u/.julia", version: "1.12.6",
      },
    })), "autosim/references/environment.md")!;
    expect(env).toContain("Verified to load here");
    expect(env).toContain("NOT available here");
    expect(env).toContain("`DifferentialEquations`");
    expect(env).toContain("active project: `/venv/julia_env/Project.toml`");
    expect(env).toContain("Julia `1.12.6`");
  });

  it("says so plainly when the Julia probe did not run", () => {
    const env = chapter(renderAgentSkill(facts({ language: "julia" })), "autosim/references/environment.md")!;
    expect(env).toContain("did NOT run");
    expect(env).toContain("UNCONFIRMED");
    expect(env).not.toContain("NOT available here");   // no fabricated negative list
  });

  it("offers the note as the one write", () => {
    const rw = chapter(renderAgentSkill(facts()), "autosim/references/kb.md")!;
    expect(rw).toContain("autosim simulation note");
    expect(rw).toContain("The KB only grows");
  });

  it("resolves the gate tier to this run's value and states the physics-ok limits", () => {
    const evaluation = chapter(renderAgentSkill(facts({ mc: "mc1_finite" })), "autosim/references/evaluation.md")!;
    expect(evaluation).toContain("Admission tier: `mc1_finite`");
    expect(evaluation).toContain("stability ratio is at most `1000`");
    expect(evaluation).toContain("conservation drift is at most `1e5`");
  });

  // The shelf an iteration sees is TRUNCATED (capped) and REORDERED (ranked). An agent that reads it
  // as the complete catalogue re-authors a utility that already exists — so the chapter must disclose
  // scope, cap and ranking. These assertions exist because the disclosure was once silently deleted
  // by an unrelated edit to the same chapter; pin it so that cannot recur unnoticed.
  describe("the capability-shelf truncation disclosure", () => {
    const capabilities = (over: Partial<SkillRunFacts> = {}): string =>
      chapter(
        renderAgentSkill(facts({ ...over })),
        "autosim/references/capabilities.md",
      )!;

    it("states the cap and the ranking rule", () => {
      const text = capabilities();
      expect(text).toContain(`CAPPED at ${CAPABILITY_SHELF_LIMIT} entries`);
      expect(text).toContain("RANKED by reuse evidence");
      expect(text).toContain("newest-competitive as the tiebreak");
      // The consequence, not just the mechanism: a shown shelf is not the whole catalogue.
      expect(text).toContain("NOT a");
      expect(text).toContain("complete catalogue");
    });

    it("names the scope of the shelf", () => {
      expect(capabilities()).toContain("spans THIS dataset only");
    });

    it("documents `uses` as an import, not a fifth operation", () => {
      const python = capabilities();
      expect(python).toContain('"uses":["<hash>"]');
      expect(python).toContain("`sys.path`");
      expect(python).toContain("`configure()` is");
      expect(python).toContain("NOT called");
      expect(capabilities({ language: "julia" })).toContain("`LOAD_PATH`");
    });
  });

  it("states the CPU target", () => {
    expect(chapter(renderAgentSkill(facts()), "autosim/references/environment.md")!)
      .toContain("CPU. numpy/scipy-class work");
  });
});

describe("renderAgentSkill — content addressing", () => {
  it("is pure: identical facts render byte-identical files and the same hash", () => {
    const a = renderAgentSkill(facts({ observe: true }));
    const b = renderAgentSkill(facts({ observe: true }));
    expect(a.files).toEqual(b.files);
    expect(a.contentSha256).toBe(b.contentSha256);
  });

  it("changes the hash when any run fact changes the bytes", () => {
    const base = renderAgentSkill(facts()).contentSha256;
    expect(renderAgentSkill(facts({ mc: "mc1_finite" })).contentSha256).not.toBe(base);
    expect(renderAgentSkill(facts({ observe: true })).contentSha256).not.toBe(base);
  });

  it("is order-independent over the file list", () => {
    const files = [{ name: "b", sha256: "2" }, { name: "a", sha256: "1" }];
    expect(skillContentSha256(files)).toBe(skillContentSha256([...files].reverse()));
    expect(skillContentSha256(files)).not.toBe(skillContentSha256([{ name: "a", sha256: "2" }, { name: "b", sha256: "1" }]));
  });
});

describe("writeAgentSkill", () => {
  it("writes the tree read-only and reports the bytes that actually landed", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-skill-"));
    try {
      const bundle = renderAgentSkill(facts({ observe: true }));
      const written = writeAgentSkill(dir, bundle);
      expect(written.map((f) => f.name)).toEqual(bundle.files.map((f) => f.name));
      for (const file of written) {
        const path = join(dir, file.name);
        const onDisk = readFileSync(path);
        expect(createHash("sha256").update(onDisk).digest("hex")).toBe(file.sha256);
        expect(onDisk.length).toBe(file.bytes);
        expect(statSync(path).mode & 0o777).toBe(0o444);
      }
      // The recorded content address must be recomputable from what is on disk.
      expect(skillContentSha256(written)).toBe(bundle.contentSha256);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("observation.md — the measured guards on the operator reading", () => {
  const chapterOf = () =>
    chapter(renderAgentSkill(facts({ observe: true })),
            "autosim/references/observation.md")!;

  it("documents all three failure modes the tool is measured to have", () => {
    const text = chapterOf();
    // 1. A reaction basis too poor returns a confident WRONG sign, warned only by a lower R².
    expect(text).toContain("--reaction-basis");
    expect(text).toContain("WRONG SIGN");
    expect(text).toContain("signStableAcrossBasis");
    // 2. A radial reduction destroys an angular signature exactly.
    expect(text).toContain("destroys a direction-dependent one");
    // 3. An angular harmonic without its null control is not a measurement.
    expect(text).toContain("angularHarmonics.control");
    expect(text).toContain("does NOT bound reaction misspecification");
  });

  it("states the harmonic SPLIT and what it implies, not just an anisotropy number", () => {
    const text = chapterOf();
    expect(text).toContain("a2OverA0");
    expect(text).toContain("a4OverA0");
    expect(text).toContain("EXACTLY harmonics 0 and 2");
    // The G13 remedy: the split has to say what to STOP trying, or it recreates the dead end.
    expect(text).toContain("NO tensor model will help");
  });

  it("states the sign convention the falsification tests turn on", () => {
    // A sign error here inverts the verdict, so the convention is spelled out rather than implied.
    expect(chapterOf()).toContain("symbol(∇²) = −|k|²");
  });
});

describe("train_data documentation across the in-run skill tree", () => {
  const bundle = renderAgentSkill(facts({ observe: true }));

  it("documents ./train_data/ tools across router, contract, environment, and evaluation chapters", () => {
    expect(chapter(bundle, SKILL_ROUTER_FILE)!).toContain("./train_data/");
    const contract = chapter(bundle, "autosim/references/contract.md")!;
    expect(contract).toContain("./train_data/eval_train.py");
    expect(contract).not.toContain("ONLY place you get labelled data");
    const env = chapter(bundle, "autosim/references/environment.md")!;
    expect(env).toContain("## Training data workspace (`./train_data/`)");
    expect(env).toContain("metadata.json");
    expect(env).toContain("load_train.py");
    expect(env).toContain("eval_train.py");
    const evaluation = chapter(bundle, "autosim/references/evaluation.md")!;
    expect(evaluation).toContain("./train_data/eval_train.py");
    expect(evaluation).toContain("held-out `val` evaluation");
  });
});
