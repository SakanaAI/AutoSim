import { describe, expect, it } from "vitest";
import { classifyChange, literalValue } from "./changeKind.js";

const PY_PARENT = `"""Advection-diffusion surrogate."""
import numpy as np

NU = 0.01  # viscosity


def _lap(u):
    """Five-point Laplacian."""
    return np.roll(u, 1, 0) + np.roll(u, -1, 0) - 4 * u + np.roll(u, 1, 1) + np.roll(u, -1, 1)


def rollout(initial_window, scalars, dt, n_steps):
    u = initial_window[-1].copy()
    out = []
    for _ in range(n_steps):
        u = u + dt * (NU * _lap(u) - 0.5 * u)  # damping
        out.append(u.copy())
    return np.stack(out)
`;

const JL_PARENT = `"""
Diffusion surrogate.
"""
module Sim

const NU = 0.01 # viscosity

#= block comment
   with several lines =#
function lap(u)
    return circshift(u, 1) .+ circshift(u, -1) .- 2 .* u
end

function rollout(initial_window, scalars, dt, n_steps)
    u = copy(initial_window[end, :])
    out = zeros(n_steps, length(u))
    for t in 1:n_steps
        u = u .+ dt .* (NU .* lap(u) .- 0.5 .* u)
        out[t, :] = u
    end
    return out
end

end
`;

describe("classifyChange: Python", () => {
  it("identical after comments, docstrings and whitespace change", () => {
    const child = PY_PARENT.replace("# damping", "# linear damping term")
      .replace('"""Five-point Laplacian."""', '"""Laplacian on a periodic grid."""')
      .replace("u = u + dt", "u =  u +  dt")
      .replace("import numpy as np\n", "import numpy as np\n\n\n");
    const r = classifyChange(PY_PARENT, child, "python");
    expect(r.kind).toBe("identical");
    expect(r.changedLiterals).toEqual([]);
  });

  it("parameter_only when a literal changes, with the changed literal listed", () => {
    const child = PY_PARENT.replace("- 0.5 * u", "- 0.75 * u");
    const r = classifyChange(PY_PARENT, child, "python");
    expect(r.kind).toBe("parameter_only");
    expect(r.changedTokens).toBe(0);
    expect(r.changedLines).toBe(0);
    expect(r.changedLiterals).toEqual([{ parent: "0.5", child: "0.75", line: 16 }]);
  });

  it("compares literals by value: scientific notation, underscores, trailing dot", () => {
    const a = "x = f(1.0, 1000, 0.001, 2.)\n";
    const b = "x = f(1e0, 1_000, 1e-3, 2)\n";
    expect(classifyChange(a, b, "python").kind).toBe("identical");
    expect(classifyChange(a, "x = f(1.0, 1000, 0.002, 2.)\n", "python").kind).toBe("parameter_only");
  });

  it("folds a unary minus into the literal and keeps binary minus", () => {
    const r = classifyChange("y = a * 0.5\n", "y = a * -0.5\n", "python");
    expect(r.kind).toBe("parameter_only");
    expect(r.changedLiterals[0]).toMatchObject({ parent: "0.5", child: "-0.5" });
    expect(classifyChange("y = x - 1\n", "y = x - 2\n", "python").kind).toBe("parameter_only");
    expect(classifyChange("y = x - 1\n", "y = x + 1\n", "python").kind).toBe("structural");
    expect(classifyChange("return -1\n", "return -2\n", "python").kind).toBe("parameter_only");
    expect(classifyChange("y = x[-1]\n", "y = x[-2]\n", "python").kind).toBe("parameter_only");
  });

  it("treats digits inside identifiers as identifiers", () => {
    const r = classifyChange("y = x1 + k_2\n", "y = x2 + k_2\n", "python");
    expect(r.kind).toBe("structural");
    expect(r.changedTokens).toBe(2);
    expect(classifyChange("z = np.float64(1)\n", "z = np.float32(1)\n", "python").kind).toBe("structural");
  });

  it("masks strings by default, compares them exactly on request, and ignores numbers inside strings", () => {
    const a = 'm = solve(f, method="RK45")\n';
    const b = 'm = solve(f, method="DOP853")\n';
    const masked = classifyChange(a, b, "python");
    expect(masked.kind).toBe("parameter_only");
    expect(masked.changedStringCount).toBe(1);
    expect(masked.changedLiterals).toEqual([]);
    expect(classifyChange(a, b, "python", { strings: "exact" }).kind).toBe("structural");
    expect(classifyChange('s = "1.5"\nt = 2\n', 's = "2.5"\nt = 2\n', "python", { strings: "exact" }).kind).toBe("structural");
    expect(classifyChange('r = {"model": "s001 column"}\n', 'r = {"model": "s002 column"}\n', "python").kind).toBe("parameter_only");
    expect(classifyChange("s = 'a#b'\nt = 2  # c\n", "s = 'a#b'\nt = 3\n", "python").kind).toBe("parameter_only");
  });

  it("arrays of constants: same length is parameter_only, other length is structural", () => {
    expect(classifyChange("W = np.array([0.1, 0.2, 0.3])\n", "W = np.array([0.1, 0.25, -0.3])\n", "python").kind).toBe("parameter_only");
    const r = classifyChange("W = np.array([0.1, 0.2])\n", "W = np.array([0.1, 0.2, 0.3])\n", "python");
    expect(r.kind).toBe("structural");
    expect(r.changedTokens).toBe(2);
  });

  it("imaginary literals differ from real literals", () => {
    expect(literalValue("2j", "python")).toBe("j:2");
    expect(classifyChange("z = 2j\n", "z = 2\n", "python").kind).toBe("parameter_only");
    expect(classifyChange("z = 2j\n", "z = 2.0j\n", "python").kind).toBe("identical");
  });

  it("moving a literal into a top-level named constant is not structural", () => {
    const parent = "def rollout(u):\n    return u * 0.3\n";
    const child = "K = 0.3\n\ndef rollout(u):\n    return u * K\n";
    const r = classifyChange(parent, child, "python");
    expect(r.kind).toBe("identical");
    expect(r.inlinedConstants).toEqual(["K"]);
    const tuned = classifyChange(child, child.replace("K = 0.3", "K: float = 0.4"), "python");
    expect(tuned.kind).toBe("parameter_only");
    expect(tuned.changedLiterals).toEqual([{ parent: "0.3", child: "0.4", line: 1, name: "K" }]);
  });

  it("does not inline a constant that is assigned again, and a parameter container is structural", () => {
    const reassigned = "K = 0.3\nK += 1\ny = K\n";
    expect(classifyChange("K = 0.3\nK += 1\ny = 0.3\n", reassigned, "python").kind).toBe("structural");
    const container = "P = {'k': 0.3}\n\ndef rollout(u):\n    return u * P['k']\n";
    expect(classifyChange("def rollout(u):\n    return u * 0.3\n", container, "python").kind).toBe("structural");
  });

  it("reordered top-level definitions are not structural", () => {
    const a = "def f(x):\n    return x + 1\n\ndef g(x):\n    return 2 * x\n";
    const b = "def g(x):\n    return 2 * x\n\ndef f(x):\n    return x + 1\n";
    const r = classifyChange(a, b, "python");
    expect(r.kind).toBe("identical");
    expect(r.reordered).toBe(true);
    const tuned = classifyChange(a, b.replace("2 * x", "3 * x"), "python");
    expect(tuned.kind).toBe("parameter_only");
    expect(tuned.reordered).toBe(true);
  });

  it("indentation changes that move a statement are structural", () => {
    const a = "for i in range(3):\n    x = f(x)\n    y = g(x)\n";
    const b = "for i in range(3):\n    x = f(x)\ny = g(x)\n";
    const r = classifyChange(a, b, "python");
    expect(r.kind).toBe("structural");
    expect(r.changedLines).toBe(2);
  });

  it("reports the size of a structural change", () => {
    const child = PY_PARENT.replace("- 0.5 * u)", "- 0.5 * u + 0.1 * _lap(_lap(u)))");
    const r = classifyChange(PY_PARENT, child, "python");
    expect(r.kind).toBe("structural");
    expect(r.changedLines).toBe(2);
    expect(r.changedTokens).toBe(10);
    expect(r.tokens.child).toBeGreaterThan(r.tokens.parent);
  });

  it("handles string prefixes, triple-quoted strings and line continuations", () => {
    const a = 'x = rb"\\d+"\ny = f"{a}"\nz = 1 + \\\n    2\n';
    const b = 'x = rb"\\d+"\ny = f"{a}"\nz = 1 + 3\n';
    expect(classifyChange(a, b, "python").kind).toBe("parameter_only");
    const doc = 'def f():\n    """Doc with "quotes"\n    and lines."""\n    return 1\n';
    expect(classifyChange(doc, "def f():\n    return 1\n", "python").kind).toBe("identical");
  });
});

describe("classifyChange: Julia", () => {
  it("identical after comments, block comments and docstrings change", () => {
    const child = JL_PARENT.replace("# viscosity", "").replace("with several lines", "rewritten")
      .replace('"""\nDiffusion surrogate.\n"""', '"Another docstring."');
    expect(classifyChange(JL_PARENT, child, "julia").kind).toBe("identical");
  });

  it("parameter_only for a literal change, structural for a new term", () => {
    const tuned = classifyChange(JL_PARENT, JL_PARENT.replace(".- 0.5 .* u", ".- 0.25 .* u"), "julia");
    expect(tuned.kind).toBe("parameter_only");
    expect(tuned.changedLiterals).toEqual([{ parent: "0.5", child: "0.25", line: 18 }]);
    const tunedConst = classifyChange(JL_PARENT, JL_PARENT.replace("const NU = 0.01", "const NU = 0.02"), "julia");
    expect(tunedConst.kind).toBe("parameter_only");
    expect(tunedConst.changedLiterals).toEqual([{ parent: "0.01", child: "0.02", line: 6, name: "NU" }]);
    const term = classifyChange(JL_PARENT, JL_PARENT.replace(".- 0.5 .* u)", ".- 0.5 .* u .+ 0.1 .* u .^ 3)"), "julia");
    expect(term.kind).toBe("structural");
    expect(term.changedLines).toBe(2);
  });

  it("parses Julia numeric forms", () => {
    expect(literalValue("1f-3", "julia")).toBe(literalValue("0.001", "julia"));
    expect(literalValue("0x1p-3", "julia")).toBe("0.125");
    expect(literalValue("0x1.8p3", "julia")).toBe("12");
    expect(literalValue("1_000", "julia")).toBe("1000");
    expect(literalValue("0xff", "julia")).toBe("255");
    expect(literalValue("0b101", "julia")).toBe("5");
    expect(classifyChange("x = 1f-3\n", "x = 0.001\n", "julia").kind).toBe("identical");
    expect(classifyChange("x = 0x1p-3\n", "x = 0.125\n", "julia").kind).toBe("identical");
    expect(classifyChange("x = 1_000\n", "x = 2_000\n", "julia").kind).toBe("parameter_only");
  });

  it("2im is a literal times im, and a rational is two literals", () => {
    expect(classifyChange("z = 2im\n", "z = 3im\n", "julia").kind).toBe("parameter_only");
    expect(classifyChange("z = 2im\n", "z = 2\n", "julia").kind).toBe("structural");
    const r = classifyChange("q = 1//3\n", "q = 2//3\n", "julia");
    expect(r.kind).toBe("parameter_only");
    expect(r.changedLiterals).toEqual([{ parent: "1//3", child: "2//3", line: 1 }]);
  });

  it("keeps juxtaposed coefficients and identifiers apart", () => {
    expect(classifyChange("y = x1 + x2\n", "y = x1 + x3\n", "julia").kind).toBe("structural");
  });

  it("distinguishes transpose from character literals and handles broadcasting dots", () => {
    expect(classifyChange("y = 2.0 .* x .^ 2\n", "y = 3.0 .* x .^ 2\n", "julia").kind).toBe("parameter_only");
    expect(classifyChange("y = x .- 1\n", "y = x .- 2\n", "julia").kind).toBe("parameter_only");
    expect(classifyChange("y = x[end-1]\n", "y = x[end-2]\n", "julia").kind).toBe("parameter_only");
  });

  it("handles string interpolation with nested quotes and string macros", () => {
    const a = 'println("v=$(get(d, "k", 1))")\nr = r"\\d+"\nx = 1\n';
    expect(classifyChange(a, a.replace("x = 1", "x = 2"), "julia").kind).toBe("parameter_only");
    expect(classifyChange(a, a.replace('"k"', '"j"'), "julia", { strings: "exact" }).kind).toBe("structural");
    expect(classifyChange(a, a.replace('"k"', '"j"'), "julia").kind).toBe("parameter_only");
  });

  it("const with a type annotation is inlined; a NamedTuple of parameters is structural", () => {
    const parent = "f(u) = u * 0.3\n";
    const child = "const K::Float64 = 0.3\nf(u) = u * K\n";
    expect(classifyChange(parent, child, "julia").kind).toBe("identical");
    const nt = "const P = (k = 0.3,)\nf(u) = u * P.k\n";
    expect(classifyChange(parent, nt, "julia").kind).toBe("structural");
  });

  it("reordered function definitions are not structural", () => {
    const a = "function f(x)\n    return x + 1\nend\n\nfunction g(x)\n    if x > 0\n        return 2x\n    end\n    return 0\nend\n";
    const b = "function g(x)\n    if x > 0\n        return 2x\n    end\n    return 0\nend\n\nfunction f(x)\n    return x + 1\nend\n";
    const r = classifyChange(a, b, "julia");
    expect(r.kind).toBe("identical");
    expect(r.reordered).toBe(true);
  });

  it("a statement reflowed after a trailing operator is the same statement", () => {
    const a = "m = max(m, k2)\nok = ndims(x) == 2 || throw(ArgumentError(\"bad\"))\n";
    const b = "m =\n    max(m, k2)\nok = ndims(x) == 2 ||\n    throw(ArgumentError(\"bad\"))\n";
    expect(classifyChange(a, b, "julia").kind).toBe("identical");
  });

  it("negative literals and exponents", () => {
    expect(classifyChange("y = x^-2\n", "y = x^-3\n", "julia").kind).toBe("parameter_only");
    expect(classifyChange("y = 1e-3 * x\n", "y = -1e-3 * x\n", "julia").kind).toBe("parameter_only");
    expect(classifyChange("y = -0.0\n", "y = 0.0\n", "julia").kind).toBe("identical");
  });

  it("folds arithmetic over literals, respecting precedence", () => {
    expect(classifyChange("y = x * 0.3\n", "y = x * 0.3 * 1.1\n", "julia").kind).toBe("parameter_only");
    expect(classifyChange("y = x * 0.3\n", "y = x * (3/10)\n", "julia").kind).toBe("identical");
    expect(classifyChange("y = 0.125 * x\n", "y = 2^-3 * x\n", "julia").kind).toBe("identical");
    expect(classifyChange("y = -0.5 * x\n", "y = -(0.5) * x\n", "julia").kind).toBe("identical");
    expect(classifyChange("y = 6 * x\n", "y = 2 * 3 * x\n", "julia").kind).toBe("identical");
    expect(classifyChange("y = x + 3\n", "y = x + (1 + 2)\n", "julia").kind).toBe("identical");
    expect(classifyChange("y = x * 0.3\n", "y = x * 0.3 + 0.1\n", "julia").kind).toBe("structural");
    expect(classifyChange("y = x ^ 2\n", "y = x ^ 2 * 3\n", "julia").kind).toBe("structural");
    expect(classifyChange("y = 1 + 2 * x\n", "y = 3 * x\n", "julia").kind).toBe("structural");
    expect(classifyChange("y = 0.125 * x\n", "y = 2 ** -3 * x\n", "python").kind).toBe("identical");
    expect(classifyChange("y = x // 2\n", "y = x // 3\n", "python").kind).toBe("parameter_only");
  });

  it("empty and equal sources are identical", () => {
    expect(classifyChange("", "", "julia").kind).toBe("identical");
    expect(classifyChange(JL_PARENT, JL_PARENT, "julia").kind).toBe("identical");
  });

  it("a large rewrite stays fast and structural", () => {
    const big = Array.from({ length: 1500 }, (_, k) => `a${k} = b${k} * ${k}.5`).join("\n");
    const other = Array.from({ length: 1500 }, (_, k) => `c${k} = d${k} + ${k}`).join("\n");
    const t0 = Date.now();
    const r = classifyChange(big, other, "julia");
    expect(r.kind).toBe("structural");
    expect(r.changedLines).toBe(3000);
    expect(Date.now() - t0).toBeLessThan(4000);
  });
});

describe("classifyChange: regions, fitOnly and plumbingOnly", () => {
  const PY = `import numpy as np
from scipy.optimize import least_squares

PARAMS = {"k": 0.3}


def _decay(u, k):
    return u * np.exp(-k)


def _loss(theta, train):
    return [theta[0] - 1.0]


def fit(train):
    sol = least_squares(_loss, [PARAMS["k"]], args=(train,))
    PARAMS["k"] = float(sol.x[0])
    return "fitted"


def rollout(initial_window, scalars, dt, n_steps):
    u = initial_window[-1]
    out = []
    for _ in range(n_steps):
        u = _decay(u, PARAMS["k"])
        out.append(u)
    return np.stack(out)
`;

  it("a change inside fit() and its helpers is fitOnly", () => {
    const child = PY.replace("return [theta[0] - 1.0]", "return [theta[0] - 1.0, 0.1 * theta[0] ** 2]")
      .replace('return "fitted"', 'print(sol.cost)\n    return "fitted"');
    const r = classifyChange(PY, child, "python");
    expect(r.kind).toBe("structural");
    expect(r.fitOnly).toBe(true);
    expect(r.plumbingOnly).toBe(false);
    expect(r.changedTokensByRegion!.prediction).toBe(0);
    expect(r.changedTokensByRegion!.fit).toBeGreaterThan(0);
  });

  it("a change in a helper the prediction reaches is not fitOnly", () => {
    const child = PY.replace("return u * np.exp(-k)", "return u * np.exp(-k) + 0.01 * np.tanh(u)");
    const r = classifyChange(PY, child, "python");
    expect(r.fitOnly).toBe(false);
    expect(r.changedTokensByRegion!.prediction).toBeGreaterThan(0);
  });

  it("a constant moved into a parameter container and a consistent rename are plumbing", () => {
    const parent = "def rollout(w, s, dt, n):\n    state = w[-1]\n    return state * 0.3\n";
    const child = "P = {'gain': 0.3}\n\ndef rollout(w, s, dt, n):\n    current = w[-1]\n    return current * P['gain']\n";
    const r = classifyChange(parent, child, "python");
    expect(r.kind).toBe("structural");
    expect(r.plumbingOnly).toBe(true);
    expect(r.fitOnly).toBe(true);
    expect(r.changedTokensByRegion).toEqual({ prediction: 0, fit: 0, other: 0 });
  });

  it("an entry added to a sequence container is not plumbing, a key added to a dict is", () => {
    const parent = "REGIONS = ((\"a\", 1.0), (\"b\", 2.0))\n\ndef rollout(w, s, dt, n):\n    return [w[-1] * r[1] for r in REGIONS]\n";
    const child = parent.replace('(\"b\", 2.0))', '(\"b\", 2.0), (\"c\", 3.0))');
    expect(classifyChange(parent, child, "python")).toMatchObject({ kind: "structural", fitOnly: false, plumbingOnly: false });
    const dictParent = "P = {'a': 1.0}\n\ndef rollout(w, s, dt, n):\n    return w[-1] * 0.3 * P['a']\n";
    const dictChild = "P = {'a': 1.0, 'k': 0.3}\n\ndef rollout(w, s, dt, n):\n    return w[-1] * P['k'] * P['a']\n";
    expect(classifyChange(dictParent, dictChild, "python")).toMatchObject({ kind: "structural", plumbingOnly: true });
  });

  it("a class built in fit() whose method rollout calls is on the prediction path", () => {
    const cls = (body: string) => "class Model:\n    def predict(self, u):\n        return " + body + "\n\nSTATE = {}\n\ndef fit(train):\n    STATE['m'] = Model()\n    return 'ok'\n\ndef rollout(w, s, dt, n):\n    return [STATE['m'].predict(w[-1]) for _ in range(n)]\n";
    expect(classifyChange(cls("u * 0.5"), cls("u * 0.5 + u ** 2"), "python").fitOnly).toBe(false);
  });

  it("swapping which variable is used is not a rename", () => {
    const parent = "def rollout(w, s, dt, n):\n    a = w[-1]\n    b = w[-2]\n    return a - b\n";
    const child = "def rollout(w, s, dt, n):\n    a = w[-1]\n    b = w[-2]\n    return b - a\n";
    expect(classifyChange(parent, child, "python").fitOnly).toBe(false);
  });

  it("Julia: Ref parameters, fit-only changes, and a load-time statement on the prediction path", () => {
    const jl = `using LinearAlgebra

const GAIN = Ref{Float64}(0.9)

function _features(train)
    return [norm(x) for x in train]
end

function fit(train)
    f = _features(train)
    GAIN[] = sum(f) / length(f)
    return "gain=$(GAIN[])"
end

step(u) = GAIN[] .* u

function rollout(initial_window, scalars, dt, n_steps)
    u = initial_window[end, :]
    out = zeros(n_steps, length(u))
    for t in 1:n_steps
        u = step(u)
        out[t, :] = u
    end
    return out
end
`;
    const fitChange = classifyChange(jl, jl.replace("return [norm(x) for x in train]", "return [norm(x, 1) for x in train if !isempty(x)]"), "julia");
    expect(fitChange).toMatchObject({ kind: "structural", fitOnly: true, plumbingOnly: false });
    const prediction = classifyChange(jl, jl.replace("step(u) = GAIN[] .* u", "step(u) = GAIN[] .* u .- 0.01 .* u .^ 3"), "julia");
    expect(prediction.fitOnly).toBe(false);
    const sideEffect = classifyChange(jl, jl.replace("using LinearAlgebra", "using LinearAlgebra\nBLAS.set_num_threads(1)"), "julia");
    expect(sideEffect.fitOnly).toBe(false);
  });

  it("without the rollout entry function the regions are unknown", () => {
    const a = "def predict(x):\n    return x * 2\n\ndef fit(t):\n    return 'a'\n";
    const b = "def predict(x):\n    return x * 2\n\ndef fit(t):\n    print(t)\n    return 'a'\n";
    const none = classifyChange(a, b, "python");
    expect(none.changedTokensByRegion).toBeNull();
    expect(none.fitOnly).toBe(false);
  });
});
