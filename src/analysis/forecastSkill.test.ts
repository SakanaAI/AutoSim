// Rendering of application metrics from a display file: templates, formats, the prompt pieces, the
// version record labels, and the absence of any output for datasets without a display.
import { describe, expect, it } from "vitest";
import { MetricDisplay, type MetricDisplay as Display } from "../config/application.js";
import {
  forecastSkillBests, forecastSkillFacet, forecastSkillLegend, forecastSkillLines,
  forecastSkillMetrics, forecastSkillRows, formatMetricValue, pickForecastSkill, renderMetricTemplate,
} from "./forecastSkill.js";

const display: Display = {
  ...MetricDisplay.parse({
    keys: ["valFxCorr", "valFxAmp"],
    labels: { valFxCorr: "Correlation (dimensionless)", valFxCount: "Windows (count)", valRmse: "Masked RMSE (mag)" },
    prompt: {
      legend: "`fx ...`: legend",
      facet: "fx {valFxCorr} amp {valFxAmp:.3f}",
      lines: ["Fx skill: corr {valFxCorr}", { text: "- amplitude {valFxAmp:.1f}", optional: true }],
      bests: [{ key: "valFxCorr", label: "highest correlation", direction: "max" }],
    },
  }),
  kind: "fx",
  source: "/apps/x/autosim/metrics/fx.json",
};
const displays = [display];

describe("metric formats", () => {
  it("formats fixed, significant and integer specs, and n/a", () => {
    expect(formatMetricValue(0.123456)).toBe("0.12");
    expect(formatMetricValue(0.123456, ".3f")).toBe("0.123");
    expect(formatMetricValue(1234.5, ".3g")).toBe("1230");
    expect(formatMetricValue(0.0001234, ".3g")).toBe("1.23e-4");
    expect(formatMetricValue(41.6, "d")).toBe("42");
    expect(formatMetricValue(null)).toBe("n/a");
    expect(formatMetricValue(Number.NaN)).toBe("n/a");
    expect(renderMetricTemplate("a {x} b {y:.1f} c {z}", { x: 1, y: 2.25 })).toBe("a 1.00 b 2.3 c n/a");
  });
});

describe("prompt pieces", () => {
  it("render nothing for metrics without a display (prompts of other datasets unchanged)", () => {
    const m = { valRmse: 0.3 };
    expect(pickForecastSkill(m, displays)).toBeUndefined();
    expect(forecastSkillLines(m, displays)).toEqual([]);
    expect(forecastSkillFacet(m, displays)).toBeNull();
    expect(forecastSkillLegend([m, undefined], displays)).toBeNull();
    expect(forecastSkillRows(m, displays)).toEqual([]);
    expect(forecastSkillLines(m, [])).toEqual([]);
  });

  it("render the display's legend, facet, lines, rows and bests", () => {
    const m = { valRmse: 0.3, valFxCorr: 0.61, valFxAmp: 0.8766 };
    expect(pickForecastSkill(m, displays)).toEqual({ valFxCorr: 0.61, valFxAmp: 0.8766 });
    expect(forecastSkillFacet(m, displays)).toBe("fx 0.61 amp 0.877");
    expect(forecastSkillLegend([undefined, m], displays)).toBe("`fx ...`: legend");
    expect(forecastSkillLines(m, displays)).toEqual(["Fx skill: corr 0.61", "- amplitude 0.9"]);
    expect(forecastSkillLines({ valFxCorr: 0.61 }, displays)).toEqual(["Fx skill: corr 0.61"]);
    expect(forecastSkillRows(m, displays)).toEqual([
      { label: "Correlation (dimensionless)", value: 0.61 }, { label: "valFxAmp", value: 0.8766 }]);
    expect(forecastSkillBests(displays)).toEqual([{ metric: "valFxCorr", label: "highest correlation", kind: "max" }]);
  });

  it("copies only finite validation keys into KB metrics", () => {
    expect(forecastSkillMetrics({ valFxCorr: 0.5, valFxAmp: null, testFxCorr: 0.9 })).toEqual({ valFxCorr: 0.5 });
    expect(forecastSkillMetrics(null)).toEqual({});
  });
});
