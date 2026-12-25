// Runs web/model.json in the browser. No libraries, no network, nothing that is typed is sent anywhere.
// NOT MEDICAL ADVICE and not for the care of patients. Show that sentence next to every result.
//
// predict(model, x, hospital) returns, as src/sepsis_warning/webmodel.py does,
//   risk:      the probability that sepsis begins within six hours or has begun
//   top_share: the share of all hours of that hospital with at least this risk
//   alarm:     whether the risk is over the alarm cut of that hospital
// x holds every name in model.inputs: a number, or null for a value that was never measured.
// hospital: "home" (where the model was trained) or "away" (another one, probabilities corrected there).

function walk(nodes, row) {
  let n = nodes[0];
  while (n.length > 1) {
    const v = row[n[0]];
    n = nodes[v === null ? n[4] : v <= n[1] ? n[2] : n[3]];
  }
  return n[0];
}

export function predict(model, x, hospital = "home") {
  const h = model.hospitals[hospital];
  const row = model.inputs.map((c) => x[c]);
  const total = model.trees.reduce((sum, nodes) => sum + walk(nodes, row), 0);
  const risk = 1 / (1 + Math.exp(-(h.slope * total + h.intercept)));
  const below = h.ranks.filter((r) => r <= risk).length;
  return { risk, top_share: 1 - below / (h.ranks.length + 1), alarm: risk >= h.cut };
}

// Names of the inputs that lie outside anything the model has seen.
export function outside(model, x) {
  return model.inputs.filter(
    (k) => x[k] !== null && (x[k] < model.limits[k][0] || x[k] > model.limits[k][2]),
  );
}
