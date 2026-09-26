/* ============================================================
   ANALYSIS MAPS
   ============================================================

   Four views, none of them a restatement of a number already
   on the analysis page:

     1  the whole design space, as a ternary map
     2  where two properties trade against each other
     3  how the shortlisted blends differ in shape
     4  how much headroom each one has against the IEC limits
============================================================ */

const ROOT = 3 / 2;
const SQRT3_2 = Math.sqrt(3) / 2;


/* A composition (mineral, olive, rice) as a point in the
   triangle: mineral at the left corner, olive at the right,
   rice bran at the top. */
function ternaryPoint(m, o, r) {

    const total = m + o + r;

    const b = o / total;
    const c = r / total;

    return { x: b + c / 2, y: c * SQRT3_2 };
}


/* Draws the triangle, its corner labels and its gridlines
   underneath the points. */
const ternaryFrame = {

    id: "ternaryFrame",

    beforeDatasetsDraw(chart) {

        const { ctx, scales: { x, y } } = chart;

        const at = (a, b, c) => {
            const p = ternaryPoint(a, b, c);
            return { X: x.getPixelForValue(p.x), Y: y.getPixelForValue(p.y) };
        };

        ctx.save();

        // gridlines every 20 %
        ctx.strokeStyle = CSS.getPropertyValue("--grid").trim();
        ctx.lineWidth = 1;

        for (let k = 20; k < 100; k += 20) {

            const f = k / 100;

            const lines = [
                [at(f, 1 - f, 0), at(f, 0, 1 - f)],
                [at(1 - f, f, 0), at(0, f, 1 - f)],
                [at(1 - f, 0, f), at(0, 1 - f, f)]
            ];

            lines.forEach(([p, q]) => {
                ctx.beginPath();
                ctx.moveTo(p.X, p.Y);
                ctx.lineTo(q.X, q.Y);
                ctx.stroke();
            });
        }

        // outline
        const A = at(1, 0, 0), B = at(0, 1, 0), C = at(0, 0, 1);

        ctx.strokeStyle = CSS.getPropertyValue("--axis").trim();
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(A.X, A.Y);
        ctx.lineTo(B.X, B.Y);
        ctx.lineTo(C.X, C.Y);
        ctx.closePath();
        ctx.stroke();

        // corner labels
        ctx.fillStyle = CSS.getPropertyValue("--ink").trim();
        ctx.font = "600 13px " + Chart.defaults.font.family;

        // Below each base corner and running inward. Placed
        // beside the corners they ran past the canvas edge and
        // were cut to "l% Mineral" and "100% Oliv".
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("100% Mineral", A.X, A.Y + 8);

        ctx.textAlign = "right";
        ctx.fillText("100% Olive", B.X, B.Y + 8);

        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText("100% Rice Bran", C.X, C.Y - 10);

        ctx.restore();
    }
};


/* ------------------------------------------------------------
   1. TERNARY MAP OF THE DESIGN SPACE
------------------------------------------------------------ */

function drawTernary(space, best) {

    const lo = Math.min(...space.score);
    const hi = Math.max(...space.score);

    const points = space.m.map((m, i) => {

        const p = ternaryPoint(m, space.o[i], space.r[i]);

        return {
            x: p.x, y: p.y,
            m: m, o: space.o[i], r: space.r[i],
            score: space.score[i]
        };
    });

    const bestPoint = ternaryPoint(best.m, best.o, best.r);

    new Chart(document.getElementById("ternary"), {

        type: "scatter",

        data: {
            datasets: [
                {
                    label: "Compositions",
                    data: points,
                    parsing: false,
                    pointRadius: 4.2,
                    pointHoverRadius: 7,
                    borderWidth: 0,
                    backgroundColor: ctx =>
                        rampColour(
                            (ctx.raw.score - lo) / (hi - lo || 1)
                        )
                },
                {
                    label: "Best composition",
                    data: [{
                        x: bestPoint.x, y: bestPoint.y,
                        m: best.m, o: best.o, r: best.r,
                        score: best.score
                    }],
                    parsing: false,
                    pointRadius: 9,
                    pointHoverRadius: 11,
                    pointStyle: "circle",
                    backgroundColor: token("--seq-700"),
                    borderColor: token("--surface"),
                    borderWidth: 3
                }
            ]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            layout: { padding: { top: 26, bottom: 30, left: 14, right: 14 } },
            scales: {
                x: { min: -0.06, max: 1.06, display: false },
                y: { min: -0.08, max: SQRT3_2 + 0.1, display: false }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    displayColors: false,
                    callbacks: {
                        title: items =>
                            items[0].raw.m + " : " +
                            items[0].raw.o + " : " + items[0].raw.r,
                        label: item => [
                            "Mineral " + item.raw.m + "%",
                            "Olive " + item.raw.o + "%",
                            "Rice bran " + item.raw.r + "%",
                            "Performance " + item.raw.score.toFixed(2)
                        ]
                    }
                }
            }
        },

        plugins: [ternaryFrame]
    });
}


/* ------------------------------------------------------------
   2. WHERE TWO PROPERTIES TRADE AGAINST EACH OTHER
------------------------------------------------------------ */

function paretoFront(points, xKey, yKey) {

    /*
        A composition is on the frontier when nothing else beats
        it on one property without losing on the other. Those are
        the only blends worth arguing about; everything behind
        the frontier is beaten outright.
    */

    const sorted = points
        .map((p, i) => ({ i, x: p[xKey], y: p[yKey] }))
        .sort((a, b) => b.x - a.x || b.y - a.y);

    const front = [];
    let ceiling = -Infinity;

    sorted.forEach(p => {
        if (p.y > ceiling) {
            front.push(p.i);
            ceiling = p.y;
        }
    });

    return new Set(front);
}


function drawTradeoff(space, best) {

    const xKey = "Breakdown_Voltage_kV";
    const yKey = "Fire_Point_C";

    const rows = space.m.map((m, i) => ({
        m: m, o: space.o[i], r: space.r[i],
        score: space.score[i],
        [xKey]: space.values[xKey][i],
        [yKey]: space.values[yKey][i]
    }));

    const front = paretoFront(rows, xKey, yKey);

    const behind = [], frontier = [];

    rows.forEach((row, i) => {
        const point = { x: row[xKey], y: row[yKey], row: row };
        (front.has(i) ? frontier : behind).push(point);
    });

    new Chart(document.getElementById("tradeoff"), {

        type: "scatter",

        data: {
            datasets: [
                {
                    label: "Beaten by another blend",
                    data: behind,
                    parsing: false,
                    pointRadius: 3.4,
                    pointHoverRadius: 6,
                    borderWidth: 0,
                    backgroundColor: "rgba(137,135,129,0.34)"
                },
                {
                    label: "On the frontier",
                    data: frontier,
                    parsing: false,
                    pointRadius: 5.4,
                    pointHoverRadius: 8,
                    borderWidth: 2,
                    borderColor: token("--surface"),
                    backgroundColor: token("--series-2")
                },
                {
                    label: "Best overall",
                    data: [{
                        x: best[xKey], y: best[yKey],
                        row: { m: best.m, o: best.o, r: best.r, score: best.score,
                               [xKey]: best[xKey], [yKey]: best[yKey] }
                    }],
                    parsing: false,
                    pointRadius: 9,
                    pointHoverRadius: 11,
                    backgroundColor: token("--series-1"),
                    borderColor: token("--surface"),
                    borderWidth: 3
                }
            ]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    title: { display: true, text: "Breakdown voltage (kV)  → better" },
                    grid: { color: token("--grid") },
                    border: { color: token("--axis") }
                },
                y: {
                    title: { display: true, text: "Fire point (°C)  → better" },
                    grid: { color: token("--grid") },
                    border: { color: token("--axis") }
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    displayColors: false,
                    callbacks: {
                        title: items =>
                            items[0].raw.row.m + " : " +
                            items[0].raw.row.o + " : " + items[0].raw.row.r,
                        label: item => [
                            "Breakdown voltage " + fmt(item.raw.row[xKey]) + " kV",
                            "Fire point " + fmt(item.raw.row[yKey]) + " °C",
                            "Performance " + item.raw.row.score.toFixed(2)
                        ]
                    }
                }
            }
        }
    });
}


/* ------------------------------------------------------------
   3. HOW THE SHORTLISTED BLENDS DIFFER IN SHAPE
------------------------------------------------------------ */

function drawProfiles(candidates, space) {

    /*
        Each property is shown as its position within the range
        the whole design space can reach, so nine quantities in
        different units share one axis honestly. A value at the
        rim is the best any blend achieves; at the centre, the
        worst.
    */

    const keys = Object.keys(PROPERTY_LABELS);

    const bounds = {};

    keys.forEach(key => {
        const all = space.values[key];
        bounds[key] = { lo: Math.min(...all), hi: Math.max(...all) };
    });

    const normalise = (key, value) => {

        /*
            Clamped because the two sides are rounded
            differently: the design space arrives at four
            significant figures while a candidate's properties
            come back at five decimals, so a candidate can sit a
            fraction outside the range it was measured against.
        */

        const { lo, hi } = bounds[key];
        const t = (value - lo) / ((hi - lo) || 1);
        const scaled = 100 * (HIGHER_IS_BETTER.has(key) ? t : 1 - t);

        return Math.max(0, Math.min(100, scaled));
    };

    const colours = [token("--series-1"), token("--series-2"), token("--series-3")];

    const shown = candidates.slice(0, 3);

    new Chart(document.getElementById("profiles"), {

        type: "radar",

        data: {
            labels: keys.map(k => PROPERTY_LABELS[k]),
            datasets: shown.map((candidate, i) => ({
                label: candidate.ratio,
                data: keys.map(k => normalise(k, candidate.properties[k])),
                borderColor: colours[i],
                backgroundColor: colours[i] + "24",
                borderWidth: 2,
                pointBackgroundColor: colours[i],
                pointBorderColor: token("--surface"),
                pointBorderWidth: 2,
                pointRadius: 4,
                pointHoverRadius: 7
            }))
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    min: 0, max: 100,
                    angleLines: { color: token("--grid") },
                    grid: { color: token("--grid") },
                    pointLabels: { font: { size: 12 }, color: token("--ink-2") },
                    ticks: { display: false }
                }
            },
            plugins: {
                legend: {
                    position: "bottom",
                    labels: { usePointStyle: true, pointStyle: "circle", padding: 18 }
                },
                tooltip: {
                    callbacks: {
                        label: item => {
                            const key = keys[item.dataIndex];
                            const raw = shown[item.datasetIndex].properties[key];
                            return item.dataset.label + ": " + fmt(raw) +
                                "  (" + item.raw.toFixed(0) + " of 100)";
                        }
                    }
                }
            }
        }
    });
}


/* ------------------------------------------------------------
   4. HEADROOM AGAINST THE IEC LIMITS
------------------------------------------------------------ */

function drawCompliance(candidates, requirements) {

    /*
        Margin as a percentage of the limit, signed: positive is
        headroom, negative is a shortfall. A matrix rather than a
        chart, because the question is "which cell is short", and
        a cell answers that directly.
    */

    const keys = Object.keys(PROPERTY_LABELS)
        .filter(k => requirements[k] !== undefined);

    const shown = candidates.slice(0, 6);

    const margin = (key, value) => {

        const limit = requirements[key];

        if (!limit) { return 0; }

        return HIGHER_IS_BETTER.has(key)
            ? (value - limit) / Math.abs(limit)
            : (limit - value) / Math.abs(limit);
    };

    let html =
        '<div class="matrix-wrap"><table class="matrix"><thead><tr>' +
        '<th>Composition</th>' +
        keys.map(k => '<th class="rot">' + PROPERTY_LABELS[k] + '</th>').join("") +
        "</tr></thead><tbody>";

    shown.forEach(candidate => {

        html += '<tr><td class="name">' + candidate.ratio + "</td>";

        keys.forEach(key => {

            const value = candidate.properties[key];
            const m = margin(key, value);
            const pct = Math.round(m * 100);

            html +=
                '<td style="background:' + divergingColour(m / 0.6) +
                '; color:' + (Math.abs(m) > 0.42 ? "#ffffff" : "#172033") + '"' +
                ' title="' + PROPERTY_LABELS[key] + ": " + fmt(value) +
                "  |  limit " + fmt(requirements[key]) + '">' +
                (pct >= 0 ? "+" : "") + pct + "%</td>";
        });

        html += "</tr>";
    });

    html += "</tbody></table></div>";

    document.getElementById("compliance").innerHTML = html;
}



/* ------------------------------------------------------------
   5. EVERY RATIO ACROSS EVERY PROPERTY
------------------------------------------------------------ */

function drawParallel(candidates, space) {

    /*
        Parallel coordinates: one line per composition, crossing
        all nine properties and ending at its score. Each axis is
        scaled to what the design space can reach, so quantities
        in volts, degrees and ohm-metres share one axis without
        lying about their relative size.

        Ten lines is past the point where colour can tell series
        apart - the palette's separation gates fail well before
        that - so the lines are coloured by score on the single
        sequential hue instead. That carries meaning rather than
        merely distinguishing, and the ranked table underneath
        supplies identity.
    */

    const keys = Object.keys(PROPERTY_LABELS);

    const bounds = {};

    keys.forEach(key => {
        const all = space.values[key];
        bounds[key] = { lo: Math.min(...all), hi: Math.max(...all) };
    });

    const normalise = (key, value) => {

        /*
            Clamped because the two sides are rounded
            differently: the design space arrives at four
            significant figures while a candidate's properties
            come back at five decimals, so a candidate can sit a
            fraction outside the range it was measured against.
        */

        const { lo, hi } = bounds[key];
        const t = (value - lo) / ((hi - lo) || 1);
        const scaled = 100 * (HIGHER_IS_BETTER.has(key) ? t : 1 - t);

        return Math.max(0, Math.min(100, scaled));
    };

    const shown = candidates.slice(0, 10);

    const lo = Math.min(...shown.map(c => c.score));
    const hi = Math.max(...shown.map(c => c.score));

    const labels =
        keys.map(k => PROPERTY_LABELS[k]).concat(["Performance"]);

    new Chart(document.getElementById("parallel"), {

        type: "line",

        data: {
            labels: labels,
            datasets: shown.map((candidate, index) => {

                const shade =
                    rampColour((candidate.score - lo) / ((hi - lo) || 1));

                const best = index === 0;

                return {
                    label: candidate.ratio,
                    data: keys
                        .map(k => normalise(k, candidate.properties[k]))
                        .concat([
                            Math.max(0, Math.min(100,
                                100 * (candidate.score - lo) / ((hi - lo) || 1)
                            ))
                        ]),
                    borderColor: shade,
                    backgroundColor: shade,
                    borderWidth: best ? 3 : 2,
                    pointRadius: best ? 5 : 3.5,
                    pointHoverRadius: 8,
                    pointBorderColor: token("--surface"),
                    pointBorderWidth: 2,
                    fill: false,
                    tension: 0
                };
            })
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "nearest", intersect: false },
            scales: {
                x: {
                    grid: { color: token("--grid") },
                    border: { color: token("--axis") },
                    ticks: {
                        maxRotation: 50,
                        minRotation: 30,
                        font: { size: 11.5 }
                    }
                },
                y: {
                    min: 0, max: 100,
                    title: {
                        display: true,
                        text: "position within what the design space reaches"
                    },
                    grid: { color: token("--grid") },
                    border: { color: token("--axis") },
                    ticks: { callback: v => v === 0 ? "worst" : (v === 100 ? "best" : "") }
                }
            },
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        usePointStyle: true,
                        pointStyle: "line",
                        boxWidth: 26,
                        padding: 14,
                        font: { size: 12 }
                    }
                },
                tooltip: {
                    callbacks: {
                        title: items => items[0].label,
                        label: item => {
                            const i = item.dataIndex;
                            if (i === keys.length) {
                                return item.dataset.label +
                                    ": score " +
                                    shown[item.datasetIndex].score.toFixed(2);
                            }
                            const raw =
                                shown[item.datasetIndex].properties[keys[i]];
                            return item.dataset.label + ": " + fmt(raw);
                        }
                    }
                }
            }
        }
    });
}


/* ------------------------------------------------------------
   TABLE VIEW  (the relief rule: identity never colour-alone)
------------------------------------------------------------ */

function buildTable(candidates) {

    const keys = Object.keys(PROPERTY_LABELS);

    return '<div class="data-table"><table><thead><tr>' +
        "<th>Rank</th><th>Composition</th><th>Performance</th>" +
        keys.map(k => "<th>" + PROPERTY_LABELS[k] + "</th>").join("") +
        "</tr></thead><tbody>" +
        candidates.map((c, i) =>
            "<tr><td>" + (i + 1) + "</td><td><b>" + c.ratio + "</b></td>" +
            "<td>" + c.score.toFixed(2) + "</td>" +
            keys.map(k => "<td>" + fmt(c.properties[k]) + "</td>").join("") +
            "</tr>").join("") +
        "</tbody></table></div>";
}


function toggleTable(id, button) {

    const box = document.getElementById(id);

    const open = box.style.display !== "none";

    box.style.display = open ? "none" : "block";

    button.textContent = open ? "Show the numbers" : "Hide the numbers";
}


/* ------------------------------------------------------------
   PAGE
------------------------------------------------------------ */

function emptyState(reason) {

    document.getElementById("content").innerHTML =
        '<div class="card"><div class="empty">' + reason +
        '<br><br><a href="/dashboard.html">Go to the analysis page</a>' +
        "</div></div>";
}


async function build() {

    if (!storedToken()) { goToLogin(); return; }

    let saved = null;

    try {
        saved = JSON.parse(
            localStorage.getItem("oilblendAnalysis") || "null"
        );
    } catch (error) { saved = null; }

    if (!saved || !saved.candidates || !saved.candidates.length) {
        emptyState(
            "Nothing has been analysed in this browser yet. " +
            "Run a comparison and the maps will be drawn from it."
        );
        return;
    }

    let payload;

    try {
        const response = await apiFetch("/design-space");
        payload = await response.json();
    } catch (error) {
        emptyState("Could not load the design space. " + error.message);
        return;
    }

    const space = payload.space;
    const requirements = payload.requirements;
    const candidates = saved.candidates;

    // the best of the run, positioned in the design space
    const top = candidates[0];
    const parts = top.ratio.split(":").map(Number);

    const best = {
        m: parts[0], o: parts[1], r: parts[2],
        score: top.score,
        Breakdown_Voltage_kV: top.properties["Breakdown_Voltage_kV"],
        Fire_Point_C: top.properties["Fire_Point_C"]
    };

    document.getElementById("content").innerHTML = `

        <div class="card">
            <h2>Every composition, mapped</h2>
            <p class="lede">
                All ${payload.count} valid blends at once. Each point is one
                composition: its distance from a corner is how much of that
                oil it contains. Colour is the predicted performance score.
            </p>
            <div class="reads">
                Read it as a landscape. The dark region is where good blends
                live, and the ringed point is the best of your run sitting
                inside it.
            </div>
            <div class="plot tall"><canvas id="ternary"></canvas></div>
            <div class="scale">
                <span>lower score</span>
                <span class="ramp"></span>
                <span>higher</span>
            </div>
            <div class="legend">
                <span class="key">
                    <span class="swatch ring" style="background:${token("--seq-700")}"></span>
                    Best of your run &mdash; ${top.ratio}
                </span>
            </div>
        </div>

        <div class="card">
            <h2>What one property costs the other</h2>
            <p class="lede">
                Breakdown voltage against fire point, for every composition.
                Blends on the frontier cannot be improved on one without
                giving up the other; everything grey behind them is beaten
                outright on both.
            </p>
            <div class="reads">
                This is where the argument actually is. A choice is only
                meaningful along the orange edge.
            </div>
            <div class="plot"><canvas id="tradeoff"></canvas></div>
            <div class="legend">
                <span class="key">
                    <span class="swatch" style="background:rgba(137,135,129,0.5)"></span>
                    Beaten on both
                </span>
                <span class="key">
                    <span class="swatch" style="background:${token("--series-2")}"></span>
                    On the frontier
                </span>
                <span class="key">
                    <span class="swatch ring" style="background:${token("--series-1")}"></span>
                    Best overall
                </span>
            </div>
        </div>

        <div class="card">
            <h2>How your shortlist differs</h2>
            <p class="lede">
                The top ${Math.min(3, candidates.length)} of your run across all nine
                properties. Each axis is scaled to what the whole design space
                can reach, so the rim is the best any blend achieves and the
                centre the worst.
            </p>
            <div class="reads">
                A blend that wins overall is rarely furthest out on every
                axis. Where one shape dips is what it gave up.
            </div>
            <div class="plot tall"><canvas id="profiles"></canvas></div>
        </div>

        <div class="card">
            <h2>Every ratio across every property</h2>
            <p class="lede">
                One line per composition you entered, crossing all nine
                properties and ending at its performance score. Each axis is
                scaled to what the whole design space can reach, so volts,
                degrees and ohm-metres sit on one scale without misleading.
            </p>
            <div class="reads">
                Lines are shaded by score, dark for the strongest. Where
                lines cross is a property on which the ranking reverses.
            </div>
            <div class="plot tall"><canvas id="parallel"></canvas></div>
        </div>

        <div class="card">
            <h2>Headroom against the IEC limits</h2>
            <p class="lede">
                How far each blend sits from the limit for each property,
                as a percentage of that limit. Blue is margin in hand, red
                is a shortfall, and the paler a cell the closer it runs.
            </p>
            <div class="reads">
                Passing is not the same as passing comfortably. A pale cell
                is a property that would fail on a bad day.
            </div>
            <div id="compliance"></div>
            <button class="table-toggle"
                    onclick="toggleTable('numbers', this)">
                Show the numbers
            </button>
            <div id="numbers" style="display:none">
                ${buildTable(candidates)}
            </div>
        </div>
    `;

    drawTernary(space, best);
    drawTradeoff(space, best);
    drawProfiles(candidates, space);
    drawParallel(candidates, space);
    drawCompliance(candidates, requirements);

    try {
        const me = await apiFetch("/me");
        const data = await me.json();
        const label = document.getElementById("signedInAs");
        if (label && data.user) {
            label.textContent = "Sign out (" + data.user.username + ")";
        }
    } catch (error) { /* the guard above already handles 401 */ }
}


build();
