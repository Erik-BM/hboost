# Strategies

--8<-- "README.md:strategy"

## Dependence between steps

- **One-way:** `strategy="causal"` starts the forecast of step `t+1` from that of step `t` and boosts
  the remaining error, so corrections add up along the horizon.
- **Two-way:** `strategy="step", neighbors=(n, m)` lets step `t` split on the forecasts of steps
  `t-n` to `t+m` from the previous boosting round. Every step reads forecasts that already exist, so
  nothing is circular. `neighbors=(n, 0)` only looks back. This suits horizons that are settled
  together, such as the 24 prices of a day-ahead auction. Training takes several times as long: a
  forecast that was fitted to a window knows too much about its other steps, so every round grows five
  more trees, each without a fifth of the windows, whose forecasts the neighbours read instead.
