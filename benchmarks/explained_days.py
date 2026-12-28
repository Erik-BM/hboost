"""Why the forecasts of a normal day and of a price spike came out as they did.

  python benchmarks/explained_days.py [DE.csv]

Trains the "step-linear" setup of variants.jsonl with the L1 loss on the German days before the test year and explains
two test days, picked from the actual prices alone: the one with the highest hour, and the weekday closest to the median
profile of the year. Prints the numbers in docs/explain.md and draws its figures.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hboost import HBoost, make_windows

here = Path(__file__).parent
IMAGES = here.parent / "docs" / "images"
TEST = 364
INK, SOFT, GRID, AXIS = "#121212", "#4d5b62", "#e4eaed", "#c2ccd1"
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
FEATURES = {"Past prices": "#0b6fb5", "Load": "#d98e04", "Wind and solar": "#00a88f", "Weekday": "#b0589e"}
BASE, FORECAST = "#8a9ba3", "#e3120b"
DAYS = {"Normal day": "#758d99", "Spike day": "#0b6fb5"}


def text(x, y, s, size=12.5, fill=SOFT, anchor="start", weight=400):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{s}</text>'
    )


def rect(x, y, width, height, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" fill="{fill}"/>'


def rule(x1, y1, x2, y2, stroke=GRID):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}"/>'


def save(name, height, title, body):
    (IMAGES / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" width="860" height="{height}" role="img" '
        f'font-family="{FONT}"><title>{title}</title>{rect(0, 0, 860, height, "#fff")}{"".join(body)}</svg>\n'
    )


def feature_of(item):
    """The row of the figures that an input belongs to. Past load, wind and solar count as those."""
    if item["kind"].startswith("future"):
        return ["Load", "Wind and solar", "Weekday"][item["feature"]]
    return ["Past prices", "Load", "Wind and solar"][item["feature"]]


def lag_of(item):
    name = feature_of(item)
    if item["kind"].startswith("future"):
        return name if name == "Weekday" else f"{name}, forecast for the hour"
    if name != "Past prices":
        return "Load, wind and solar of the past week"
    if item["kind"] == "seasonal":
        days = item["season"] // 24
        return {1: "Price, same hour the day before", 7: "Price, same hour a week before"}.get(
            days, "Price, same hour 2 to 6 days before"
        )
    return "Price, last 24 hours" if item["lag"] < 24 else "Price, other older hours"


def grouped(values, inputs, name_of):
    """Contributions of one day, added up by name: {name: (24,)}."""
    names = [name_of(i) for i in inputs]
    return {n: values[:, [i for i, m in enumerate(names) if m == n]].sum(axis=1) for n in dict.fromkeys(names)}


def draw_features(days):
    body = []
    x = 14
    for name, fill in FEATURES.items():
        body += [rect(x, 14, 11, 11, fill), text(x + 16, 24, name)]
        x += 36 + 6.6 * len(name)
    for name, stroke in {"Base": BASE, "Forecast": FORECAST, "Actual": INK}.items():
        body += [f'<path d="M{x} 20h16" stroke="{stroke}" stroke-width="2.5"/>', text(x + 21, 24, name)]
        x += 40 + 7 * len(name)
    top, bottom = 72, 312
    for panel, (name, day) in enumerate(days.items()):
        # Each day has a scale of its own, or little could be seen of the normal one.
        tick = 10 if day["actual"].max() < 60 else 30
        high = 6 * tick
        at = lambda v: bottom - v / high * (bottom - top)  # noqa: B023, E731
        left = 44 + panel * 420
        body.append(text(left, 54, f"{name}, {day['date'].day} {day['date']:%B %Y}, euros per MWh", 14, INK, weight=600))
        for v in range(0, high + 1, tick):
            body += [rule(left, at(v), left + 384, at(v), AXIS if v == 0 else GRID)]
            body.append(text(left - 7, at(v) + 4.5, v, anchor="end"))
        for hour in range(24):
            up = down = day["base"][hour]  # What raises the forecast goes up from the base, the rest goes down.
            for n, fill in FEATURES.items():
                v = day["features"][n][hour]
                start = up if v >= 0 else down
                size = abs(at(v) - at(0))
                if size > 0.4:  # A white gap keeps neighbours apart.
                    body.append(rect(left + hour * 16 + 1, at(max(start, start + v)), 14, max(size - 1, 0.4), fill))
                up, down = (up + v, down) if v >= 0 else (up, down + v)
            if hour % 6 == 0:
                body.append(text(left + hour * 16 + 8, bottom + 18, f"{hour}:00", anchor="middle"))
        for values, stroke in ((day["base"], BASE), (day["actual"], INK), (day["forecast"], FORECAST)):
            path = "M" + "L".join(f"{left + h * 16 + 8:.1f} {at(v):.1f}" for h, v in enumerate(values))
            body += [
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>'
                for color, width in (("#fff", 4), (stroke, 2.5))
            ]
    title = "Hourly German price forecasts of a normal day and a spike day, split into what each input contributed."
    save("explain_features.svg", 344, title, body)


def draw_lags(days):
    names = list(next(iter(days.values()))["lags"])
    body, left, row = [text(14, 26, "At the hour with the highest price, euros per MWh", 15, INK, weight=600)], 290, 38
    x = 14
    for (name, day), fill in zip(days.items(), DAYS.values()):
        label = f"{name}, {day['peak']}:00"
        body += [rect(x, 40, 11, 11, fill), text(x + 16, 50, label)]
        x += 40 + 7 * len(label)
    values = [day["lags"][n][day["peak"]] for day in days.values() for n in names]
    low, high = min(0, *values), max(values)
    at = lambda v: left + (v - low) / (high - low) * 510  # noqa: E731
    bottom = 68 + row * len(names)
    for i, name in enumerate(names):
        y = 72 + i * row
        body.append(text(left - 34, y + 19, name, fill=INK, anchor="end"))
        for j, (day, fill) in enumerate(zip(days.values(), DAYS.values())):
            v = day["lags"][name][day["peak"]]
            body.append(rect(min(at(0), at(v)), y + j * 15, max(abs(at(v) - at(0)), 0.5), 13, fill))
            end = at(v) + (5 if v >= 0 else -5)
            body.append(text(end, y + j * 15 + 11, f"{v:+.1f}".replace("-", "\u2212"), 12, anchor="start" if v >= 0 else "end"))
    body.append(rule(at(0), 66, at(0), bottom, AXIS))
    title = "What prices, load, wind and solar at different lags added to the forecast for the hour with the highest price."
    save("explain_lags.svg", bottom + 12, title, body)


df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else here / "data" / "DE.csv", index_col=0, parse_dates=True)
known = np.column_stack([df.iloc[:, 1:], df.index.day_of_week]).astype(np.float32)
w = make_windows(df.to_numpy(np.float32), 168, 24, stride=24, targets=[0], future=known)
dates = df.index[w.origins]
first = len(w.X) - TEST
model = HBoost(
    objective="l1",
    strategy="step",
    seasonal_lags=[24 * d for d in range(1, 8)],
    learning_rate=0.1,
    n_estimators=127,
    max_leaves=32,
    colsample=0.3,
    min_samples_leaf=20,
    lambda_l2=1.0,
    max_bins=64,
)
model.fit(w.X[:first], w.y[:first], X_future=w.X_future[:first])

actual = w.y[first:, :, 0]
off = np.abs(actual - np.median(actual, axis=0)).mean(axis=1)
off[dates[first:].day_of_week >= 5] = np.inf
days = {}
for name, i in (("Normal day", first + off.argmin()), ("Spike day", first + actual.max(axis=1).argmax())):
    X, F = w.X[i : i + 1], w.X_future[i : i + 1]
    forecast = model.predict(X, X_future=F)
    parts = {by: model.explain(X, X_future=F, by=by) for by in ("feature", "lag")}
    for e in parts.values():
        assert np.allclose(e.base + e.values.sum(axis=-1), forecast, atol=1e-3)
    feature, lag = parts["feature"], parts["lag"]
    order = ["Price, last 24 hours", "Price, same hour the day before", "Price, same hour 2 to 6 days before"]
    order += ["Price, same hour a week before", "Price, other older hours", "Load, forecast for the hour"]
    order += ["Wind and solar, forecast for the hour", "Load, wind and solar of the past week", "Weekday"]
    lags = grouped(lag.values[0, :, 0], lag.inputs, lag_of)
    assert set(lags) <= set(order)
    day = days[name] = dict(
        date=dates[i],
        actual=w.y[i, :, 0],
        forecast=forecast[0, :, 0],
        base=feature.base[0, :, 0],
        features=grouped(feature.values[0, :, 0], feature.inputs, feature_of),
        lags={n: lags.get(n, np.zeros(24)) for n in order},
        peak=int(w.y[i, :, 0].argmax()),
    )
    hour = day["peak"]
    print(f"{name}, {day['date']:%a %Y-%m-%d}, {hour}:00: load and wind+solar {F[0, hour, :2]}")
    print(f"  base {day['base'][hour]:.1f}")
    for part in ("features", "lags"):
        for n, v in day[part].items():
            print(f"  {part:8} {v[hour]:+6.1f}  {n}")
    error = np.abs(day["forecast"] - day["actual"]).mean()
    print(f"  forecast {day['forecast'][hour]:.1f}, actual {day['actual'][hour]:.1f}, error of the day {error:.1f}")
earlier = df.iloc[: first * 24 + 168, 0]
print("earlier hours above the spike day's forecast peak:", (earlier > days["Spike day"]["forecast"].max()).sum())
print("test year MAE", np.abs(model.predict(w.X[first:], X_future=w.X_future[first:])[..., 0] - actual).mean())
draw_features(days)
draw_lags(days)
