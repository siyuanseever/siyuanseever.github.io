(() => {
  if (typeof vegaEmbed !== "function") return;

  const dataPath = "/assets/data/eci-math/";
  const ink = "var(--global-text-color)";
  const divider = "var(--global-divider-color)";
  const palette = ["#377fba", "#cf6a31"];
  const schema = "https://vega.github.io/schema/vega-lite/v5.json";
  const scoreDomain = [0, 1];
  const normalizedTitle = (t) => t("归一化得分", "Normalized score");
  const densityTitle = (t) => t("概率密度", "Probability density");

  const quantitative = (field, title, domain, options = {}) => ({
    field,
    type: "quantitative",
    title,
    ...(domain && { scale: { domain, nice: false } }),
    ...options,
  });

  const tooltip = (field, title, format) => ({
    field,
    title,
    type: format ? "quantitative" : "nominal",
    ...(format && { format }),
  });

  const slider = (name, label, value, min, max, step) => ({
    name,
    value,
    bind: { input: "range", min, max, step, name: label },
  });

  const seriesColor = (field, domain) => ({
    field,
    type: "nominal",
    title: null,
    scale: { domain, range: palette },
    legend: { orient: "top", columns: 2, symbolType: "stroke" },
  });

  const values = (rows) => ({ values: rows });
  const sampleScores = () => Array.from({ length: 201 }, (_, i) => i / 200);

  function plotSpec(spec) {
    return {
      $schema: schema,
      width: "container",
      height: 230,
      autosize: { type: "fit-x", contains: "padding" },
      background: "transparent",
      config: {
        axis: { labelColor: ink, titleColor: ink, gridColor: divider, tickColor: "#89939d", domainColor: "#89939d" },
        legend: { labelColor: ink, titleColor: ink },
        title: { color: ink, anchor: "start" },
        view: { stroke: null },
      },
      ...spec,
    };
  }

  function intervalPlot(t, { data, category, label, transform, rows, domain, digits, extraTooltip = [] }) {
    const format = "." + digits + "f";
    const tip = [
      tooltip(category, label),
      tooltip("mean", t("后验均值", "Posterior mean"), format),
      tooltip("interval", t("90% 可信区间", "90% credible interval")),
      ...extraTooltip,
    ];
    const x = quantitative("mean", t("ECI 分数", "ECI score"), domain, { axis: { tickCount: 5 } });
    const y = {
      field: category,
      type: "nominal",
      sort: { field: "mean", order: "descending" },
      axis: { title: null, ticks: false, domain: false, labelLimit: 110 },
    };
    return plotSpec({
      height: rows * 33,
      data,
      transform: [
        ...transform,
        {
          calculate:
            "isValid(datum.low) ? format(datum.low, '" +
            format +
            "') + ' – ' + format(datum.high, '" +
            format +
            "') : " +
            JSON.stringify(t("固定锚点", "Fixed anchor")),
          as: "interval",
        },
      ],
      encoding: { y },
      layer: [
        {
          transform: [{ filter: "isValid(datum.low)" }],
          mark: { type: "rule", strokeWidth: 3, color: palette[0], opacity: 0.65 },
          encoding: { x: { ...x, field: "low" }, x2: { field: "high" }, tooltip: tip },
        },
        {
          mark: { type: "point", filled: true, size: 115, opacity: 1 },
          encoding: {
            x,
            shape: { condition: { test: "!isValid(datum.low)", value: "diamond" }, value: "circle" },
            color: { condition: { test: "!isValid(datum.low)", value: palette[1] }, value: palette[0] },
            tooltip: tip,
          },
        },
      ],
    });
  }

  function leaderboard(t, rows) {
    if (rows.length !== 7 || rows.some((row) => !row.replication_eci)) {
      throw new Error("Incomplete ECI leaderboard replication data");
    }
    const anchor = JSON.stringify(t("固定锚点", "Fixed anchor"));
    return intervalPlot(t, {
      data: values(rows),
      category: "Model",
      label: t("模型", "Model"),
      transform: [
        { calculate: "datum.eci", as: "mean" },
        { calculate: "datum.eci_ci_low ? toNumber(datum.eci_ci_low) : null", as: "low" },
        { calculate: "datum.eci_ci_high ? toNumber(datum.eci_ci_high) : null", as: "high" },
        { calculate: "toNumber(datum.replication_eci)", as: "replicationMean" },
        {
          calculate:
            "isValid(datum.low) ? format(toNumber(datum.replication_eci_ci_low), '.2f') + ' – ' + format(toNumber(datum.replication_eci_ci_high), '.2f') : " +
            anchor,
          as: "replicationInterval",
        },
      ],
      extraTooltip: [
        tooltip("replicationMean", t("复现均值", "Replicated mean"), ".2f"),
        tooltip("replicationInterval", t("复现的 90% 可信区间", "Replicated 90% credible interval")),
      ],
      rows: 7,
      domain: [125, 180],
      digits: 2,
    });
  }

  function adjustableLines({ data, params, x, y, color, transform, marker, tooltip: tip, pointLabels = false }) {
    const points = {
      transform: marker.transform,
      mark: { type: "point", filled: true, size: 85, opacity: 1 },
      encoding: { x, y, color, tooltip: tip },
    };
    const markLayers = [points];
    if (pointLabels) {
      markLayers.push({
        ...points,
        mark: {
          type: "text",
          align: { expr: "observed > 0.8 ? 'right' : 'left'" },
          dx: { expr: "observed > 0.8 ? -8 : 8" },
          dy: { expr: "datum.series === 'Beta(3, 1)' ? -9 : 10" },
          fontSize: 12,
          fontWeight: 600,
        },
        encoding: { x, y, color, text: { field: y.field, type: "quantitative", format: ".2f" }, tooltip: tip },
      });
    }
    return plotSpec({
      data,
      params,
      transform,
      layer: [
        {
          mark: { type: "line", strokeWidth: 2.6, clip: true },
          encoding: { x, y, color },
        },
        {
          data: values([{}]),
          transform: [{ calculate: marker.signal, as: x.field }],
          mark: { type: "rule", strokeDash: [4, 4], color: "#89939d" },
          encoding: { x },
        },
        ...markLayers,
      ],
    });
  }

  function irt(t) {
    const x = quantitative("ability", t("模型能力（ECI）", "Model capability (ECI)"), [125, 166], { axis: { tickCount: 5 } });
    const y = quantitative("probability", t("预期得分", "Expected score"), scoreDomain, { axis: { format: ".0%", tickCount: 5 } });
    const names = ["WeirdML · 0.08", "ARC-AGI · 0.21"];
    const probability = "1 / (1 + exp(-datum.slope * (datum.ability - 145.4)))";
    return adjustableLines({
      data: values([
        { series: names[0], slope: 0.08 },
        { series: names[1], slope: 0.21 },
      ]),
      params: [slider("abilityControl", t("模型能力", "Model capability"), 150, 125, 166, 0.1)],
      x,
      y,
      color: seriesColor("series", names),
      marker: {
        signal: "abilityControl",
        transform: [
          { filter: "datum.ability === 125" },
          { calculate: "abilityControl", as: "ability" },
          { calculate: probability, as: "probability" },
        ],
      },
      transform: [
        { calculate: "sequence(125, 166.25, 0.25)", as: "samples" },
        { flatten: ["samples"], as: ["ability"] },
        { calculate: probability, as: "probability" },
      ],
      tooltip: [
        tooltip("series", t("基准 · 斜率", "Benchmark · slope")),
        tooltip("ability", "ECI", ".1f"),
        tooltip("probability", t("预期得分", "Expected score"), ".1%"),
      ],
    });
  }

  // The Beta slider uses integer shapes: k is a multiple of four and each mean is a quarter multiple.
  const logFactorial = [0];
  for (let i = 1; i <= 96; i++) logFactorial[i] = logFactorial[i - 1] + Math.log(i);
  vega.expressionFunction("eciIntegerBetaDensity", (x, a, b) => {
    const logNormalizer = logFactorial[a + b - 1] - logFactorial[a - 1] - logFactorial[b - 1];
    if (x === 0) return a === 1 ? Math.exp(logNormalizer) : 0;
    if (x === 1) return b === 1 ? Math.exp(logNormalizer) : 0;
    return Math.exp(logNormalizer + (a - 1) * Math.log(x) + (b - 1) * Math.log1p(-x));
  });

  function beta(t) {
    const series = ["μ = 0.50", "μ = 0.75"];
    const x = quantitative("score", normalizedTitle(t), scoreDomain, { axis: { tickCount: 5 } });
    const y = quantitative("density", densityTitle(t), [0, 10]);
    const color = seriesColor("series", series);
    return plotSpec({
      data: values([
        { mean: 0.5, series: series[0], samples: sampleScores() },
        { mean: 0.75, series: series[1], samples: sampleScores() },
      ]),
      params: [slider("concentration", t("浓度 κ", "Concentration κ"), 24, 4, 96, 4)],
      layer: [
        {
          transform: [
            { flatten: ["samples"], as: ["score"] },
            { calculate: "datum.mean * concentration", as: "a" },
            { calculate: "(1 - datum.mean) * concentration", as: "b" },
            { calculate: "eciIntegerBetaDensity(datum.score, datum.a, datum.b)", as: "density" },
          ],
          mark: { type: "line", strokeWidth: 2.6 },
          encoding: { x, y, color },
        },
        {
          mark: { type: "rule", strokeDash: [4, 4], opacity: 0.7 },
          encoding: { x: { ...x, field: "mean" }, color, tooltip: [tooltip("mean", t("固定均值", "Fixed mean"), ".2f")] },
        },
      ],
    });
  }

  function likelihood(t) {
    const x = quantitative("score", normalizedTitle(t), scoreDomain, { axis: { tickCount: 5 } });
    const y = quantitative("density", densityTitle(t), [0, 3.2]);
    const names = ["Beta(2, 2)", "Beta(3, 1)"];
    const density = "eciIntegerBetaDensity(datum.score, datum.a, datum.b)";
    return adjustableLines({
      data: values([
        { series: names[0], a: 2, b: 2, samples: sampleScores() },
        { series: names[1], a: 3, b: 1, samples: sampleScores() },
      ]),
      params: [slider("observed", t("观测得分", "Observed score"), 0.8, 0.01, 0.99, 0.01)],
      x,
      y,
      color: seriesColor("series", names),
      marker: {
        signal: "observed",
        transform: [{ filter: "datum.score === 0" }, { calculate: "observed", as: "score" }, { calculate: density, as: "density" }],
      },
      transform: [
        { flatten: ["samples"], as: ["score"] },
        { calculate: density, as: "density" },
      ],
      tooltip: [
        tooltip("series", t("候选分布", "Candidate distribution")),
        tooltip("score", t("观测得分", "Observed score"), ".2f"),
        tooltip("density", t("似然（密度）", "Likelihood (density)"), ".3f"),
      ],
      pointLabels: true,
    });
  }

  function posterior(t, data) {
    const x = quantitative("score", t("定标后的 ECI 分数", "Calibrated ECI score"), [120, 160], { axis: { tickCount: 5 } });
    const grid = { filter: "datum.method === 'grid'" };
    const pmf = tooltip("mass", t("该分数的后验概率", "Probability at this score"), ".2%");
    const cdf = tooltip("cumulative", t("累计后验概率", "Cumulative probability"), ".2%");
    const score = tooltip("score", "ECI", ".3f");
    return [
      plotSpec({
        height: 155,
        data: values(data.posterior),
        title: t("各分数的后验概率", "Probability at each score"),
        layer: [
          {
            transform: [{ filter: "datum.score >= 120 && datum.score <= 160" }],
            mark: { type: "rule", strokeWidth: 4, color: palette[0] },
            encoding: { x, y: quantitative("mass", null, [0, 0.4], { axis: { format: ".0%" } }), tooltip: [score, pmf] },
          },
          {
            data: values(data.intervals),
            transform: [grid],
            mark: { type: "rule", strokeWidth: 2, strokeDash: [4, 4], color: palette[1] },
            encoding: { x: { ...x, field: "mean" }, tooltip: [tooltip("mean", t("加权均值", "Posterior mean"), ".3f")] },
          },
        ],
      }),
      plotSpec({
        height: 155,
        data: values(data.posterior),
        title: t("累计后验概率", "Cumulative posterior probability"),
        layer: [
          {
            transform: [{ window: [{ op: "sum", field: "mass", as: "cumulative" }], sort: [{ field: "score" }] }],
            mark: { type: "line", interpolate: "step-after", strokeWidth: 2.5, point: { size: 22, filled: true }, clip: true, color: palette[0] },
            encoding: { x, y: quantitative("cumulative", null, [0, 1], { axis: { format: ".0%" } }), tooltip: [score, pmf, cdf] },
          },
          {
            data: values(data.intervals),
            transform: [
              grid,
              { fold: ["low", "high"], as: ["endpoint", "score"] },
              { calculate: "datum.endpoint === 'low' ? 0.05 : 0.95", as: "quantile" },
            ],
            mark: { type: "point", filled: true, color: palette[1], size: 75 },
            encoding: {
              x,
              y: quantitative("quantile", null, [0, 1], { axis: { format: ".0%" } }),
              tooltip: [score, tooltip("quantile", t("分位点", "Quantile"), ".0%")],
            },
          },
        ],
      }),
    ];
  }

  function intervals(t, data) {
    const gridLabel = t("六格网格", "Six-score grid");
    const fullLabel = t("全量复现", "Full-data replication");
    return intervalPlot(t, {
      data: values(data.intervals),
      category: "fit",
      label: t("拟合", "Fit"),
      transform: [{ calculate: "datum.method === 'grid' ? " + JSON.stringify(gridLabel) + " : " + JSON.stringify(fullLabel), as: "fit" }],
      rows: 2,
      domain: [134, 152],
      digits: 3,
    });
  }

  async function loadData(file, format) {
    const response = await fetch(dataPath + file);
    if (!response.ok) throw new Error("Chart data could not be loaded: " + file);
    return vega.read(await response.text(), format);
  }

  // Both posterior figures read the same released grid and fitted summary.
  let posteriorData;
  const loadPosterior = () => (posteriorData ??= loadData("sonnet-4-posterior.json", { type: "json" }));
  const figures = {
    leaderboard: async (t) => leaderboard(t, await loadData("leaderboard-reproduction-2026-12-08.csv", { type: "csv", parse: { eci: "number" } })),
    irt,
    beta,
    likelihood,
    "score-posterior": async (t) => posterior(t, await loadPosterior()),
    intervals: async (t) => intervals(t, await loadPosterior()),
  };
  document.querySelectorAll("[data-eci-chart]").forEach(async (figure) => {
    const root = figure.querySelector("[data-eci-view]");
    const fallback = figure.querySelector("[data-eci-fallback]");
    const translate = (zh, en) => (figure.lang === "en" ? en : zh);
    try {
      const specs = [await figures[figure.dataset.eciChart](translate)].flat();
      const hosts = specs.map(() => {
        const host = document.createElement("div");
        host.style.width = "100%";
        return root.appendChild(host);
      });
      await Promise.all(specs.map((spec, i) => vegaEmbed(hosts[i], spec, { renderer: "svg", actions: false })));
      fallback.hidden = true;
      fallback.style.display = "none";
    } catch (error) {
      root.replaceChildren();
      console.error("ECI chart:", figure.dataset.eciChart, error);
    }
  });
})();
