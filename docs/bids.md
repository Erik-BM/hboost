# Bids

`objective="bid"` is for offers that are paid what they ask. You name a price `b`, and you are paid `b` if the
highest price that would have been accepted, the threshold `y`, turns out to be at least `b`. Otherwise you are
paid nothing. Give `fit` the thresholds as `y`, and `predict` returns bids:

```python
model = HBoost(objective="bid", strategy="step").fit(X, y, X_future=X_future)
bids = model.predict(X_new, X_future=X_future_new)
```

A script is in [the examples](examples.md#bids).

## The loss

The aim is the most revenue, so the exact loss is minus what the bid earns: `-b` if `b <= y`, and 0 otherwise.
Its slope says nothing about the threshold, so training smooths the step from accepted to refused with a sigmoid
σ in the logarithm of the price:

```
loss = -b · σ((log y - log b) / s)
```

The loss that training and early stopping report is the mean of this, in units of the price, so it is negative.

The bid that earns the most on average is the `b` with the largest `b · P(y ≥ b)`. That is not a forecast of `y`:
a forecast lies in the middle of what may come, so a bid at it is often refused and then earns nothing. The best bid
usually lies below it.

## The smoothing

`bid_smoothing` is `s`, the width of the sigmoid relative to the price, 0.15 by default. It must be between 0 and 1,
both excluded, as from 1 on a higher bid always looks better. 0.1 to 0.2 is a good range.

The smoothing also lowers the bid. For a threshold that is certain, the smoothed loss is lowest at
`y · (s / (1 - s)) ** s`: 23% below `y` with 0.15, and 14% below with 0.05. So if the thresholds can be forecast much
more closely than that, try a smaller `bid_smoothing`.

## A reference price

The trees learn the logarithm of `b / r`, a multiple of a reference price `r`. Without one `r` is 1, and the trees
learn the price itself. A reference lets the bids follow a level that moves. There are two ways to give one.

`init_score` takes any price for every target, in the shape of `y`, and `predict` needs it too. This bids relative
to the mean of the last 7 days of hourly windows, where feature 0 of `X` holds the past thresholds:

```python
level = X[:, -168:, 0].mean(axis=1)  # of the 7 days before each window
r = np.broadcast_to(level[:, None, None], y.shape)  # y is (N, T_out, 1)
model = HBoost(objective="bid", strategy="step").fit(X, y, init_score=r)
bids = model.predict(X_new, init_score=r_new)
```

`baseline="last"`, `"mean"` or `("seasonal", s)` takes `r` from the past of the target in `X`. As training works in
logarithms, `"mean"` is the geometric mean there, and a window without any past has `r = 1`. An `init_score` takes
the place of a `baseline`, and `fit` refuses the two together.

By default, training starts from the multiple of `r` that earns the most, also with an `init_score`. So a reference far from the
thresholds does not have to be made up for by the trees.

Prices below 0.01 have no logarithm to speak of: thresholds and reference prices below that count as 0.01.

## A bid curve

Several bids at once, such as one per level of a curve, are several targets: `y` is `(N, T_out, K)`, with a column of
thresholds for each, and every level gets a bid of its own against its own column. Each level counts by what it
earns. The bids of the levels are in no particular order unless you set [`target_order`](data.md#targets-in-order).

## How much they earn

[`revenue_share(y, bids)`](api.md) is the share of the revenue of an oracle, which bids every threshold, that the
bids earn: `sum(b * (b <= y)) / sum(y)`. It is exact, without the smoothing. `tune` minimises what is missing from it
with `scoring="lost_revenue"`, which it needs to compare values of `bid_smoothing`.

## Limits

A bid far above the threshold earns nothing, and neither does one just above it. The loss is therefore nearly flat
there, and training gets little push to bring such a bid down. A point forecast times a factor below 1, fitted on
recent windows, is hard to beat. Always compare the two on windows that neither has seen, as
[the example](examples.md#bids) does.

`objective="bid"` does not go with `transform`, as it takes the logarithm itself, nor with `normalize`,
`balance_targets=True`, `eval_metric`, `strategy="recursive"` or `fit(..., calibrate=n)`. `Thief` and `Ensembler` refuse it, as the
bids of their levels do not add up.
