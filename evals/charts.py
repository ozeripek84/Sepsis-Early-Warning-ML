"""The charts of the README, as plain SVG."""

BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def text(x, y, words, size=13, color=INK, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1.0, dash="") -> str:
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash}/>'
    )


def svg(width: int, height: int, label: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{label}" {FONT}>'
    )
    return "\n".join(
        [head, f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *parts, "</svg>\n"]
    )


def calibration(m: dict) -> str:
    """Two charts side by side: each hospital's test patients, seen by both models."""
    size, gap, top = 250, 110, 104
    parts = [
        text(20, 30, "Are the probabilities still right in the other hospital?", 17, weight=600),
        text(20, 50, "LightGBM. Hours in ten groups of equal size by predicted risk. On the "
             "line: exactly right.", 12, SOFT),
    ]  # fmt: skip
    curves = m["calibration"]
    most = max(max(b["said"], b["seen"]) for c in curves.values() for b in c["curve"]) * 1.05
    step = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2) if most / s <= 6)
    ticks = [step * i for i in range(int(most / step) + 1)]
    for i, where in enumerate("AB"):
        left = 70 + i * (size + gap)

        def x(v: float, left=left) -> float:
            return left + v / most * size

        def y(v: float) -> float:
            return top + size - v / most * size

        parts.append(text(left, top - 14, f"Patients of hospital {where}", 13, weight=600))
        for t in ticks:
            parts += [
                line(left, y(t), left + size, y(t)),
                text(left - 8, y(t) + 4, f"{100 * t:.0f}%", 12, SOFT, "end"),
                text(x(t), top + size + 18, f"{100 * t:.0f}%", 12, SOFT, "middle"),
            ]
        parts.append(line(x(0), y(0), x(most), y(most), SOFT, 1.5, "6 4"))
        for home, color in (("A", BLUE), ("B", ORANGE)):
            points = [(x(b["said"]), y(b["seen"])) for b in curves[f"{home} on {where}"]["curve"]]
            path = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
            parts.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                f'stroke-linejoin="round" stroke-linecap="round"/>'
            )
            parts += [
                f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{color}" stroke="#ffffff" '
                f'stroke-width="2"/>'
                for a, b in points
            ]
        parts.append(
            text(left + size / 2, top + size + 38, "said by the model", 12, SOFT, "middle")
        )
    parts.append(
        f'<text transform="translate(22 {top + size / 2:.0f}) rotate(-90)" font-size="12" '
        f'fill="{SOFT}" text-anchor="middle">seen in the hospital</text>'
    )
    low = top + size + 64
    for i, (name, color) in enumerate((("A", BLUE), ("B", ORANGE))):
        parts += [
            f'<circle cx="{76 + i * 190}" cy="{low - 4}" r="4" fill="{color}"/>',
            text(88 + i * 190, low, f"model trained in {name}", 13),
        ]
    return svg(720, low + 16, "Calibration of both models in both hospitals", parts)


def moving(m: dict) -> str:
    """The cost of moving, for every model, with its 95% interval."""
    names = {"logistic": "Logistic regression", "boosting": "LightGBM", "network": "GRU network",
             "foundation": "TabICLv2"}  # fmt: skip
    found = m["moving"]["cost of moving"]
    gaps = [found[n][w]["auc"] for n in names for w in "AB"]
    low, high = min(0, *(g["low"] for g in gaps)), max(0, *(g["high"] for g in gaps))
    left, wide, top, step = 190, 400, 96, 52

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * wide

    bottom = top + step * len(names)
    parts = [
        text(20, 30, "What a model loses in the other hospital", 17, weight=600),
        text(20, 50, "AUROC of the local model minus that of the guest, on the same patients, with "
             "95% interval.", 12, SOFT),
    ]  # fmt: skip
    ticks = [t / 100 for t in range(-20, 41, 5) if low <= t / 100 <= high]
    for t in ticks:
        parts += [
            line(x(t), top - 10, x(t), bottom, SOFT if t == 0 else GRID),
            text(x(t), bottom + 18, f"{t:.2f}", 12, SOFT, "middle"),
        ]
    for i, (key, name) in enumerate(names.items()):
        y = top + step * i + 14
        parts.append(text(left - 24, y + 10, name, 13, anchor="end"))
        for k, (where, color) in enumerate((("B", BLUE), ("A", ORANGE))):
            g, at = found[key][where]["auc"], y + k * 14
            parts += [
                line(x(g["low"]), at, x(g["high"]), at, color, 2),
                f'<circle cx="{x(g["difference"]):.1f}" cy="{at}" r="5" fill="{color}" '
                f'stroke="#ffffff" stroke-width="2"/>',
            ]
    for i, (words, color) in enumerate((("from A to B", BLUE), ("from B to A", ORANGE))):
        parts += [
            f'<circle cx="{left + 6 + i * 130}" cy="{bottom + 42}" r="5" fill="{color}"/>',
            text(left + 18 + i * 130, bottom + 46, words, 13),
        ]
    return svg(left + wide + 50, bottom + 62, "What each model loses in the other hospital", parts)


def draw(m: dict) -> dict[str, str]:
    return {"calibration.svg": calibration(m), "moving.svg": moving(m)}
