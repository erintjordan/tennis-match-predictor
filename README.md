# Tennis Match Predictor — ATP (2019–2026)

A machine learning project that predicts the winner of professional ATP tennis matches using historical match data, with the goal of generating live predictions for the 2026 US Open and comparing them against real results as the tournament unfolds.

## Question

Can pre-match information — ranking, age, height, and recent performance — meaningfully predict the outcome of a professional tennis match, beyond just picking whoever is ranked higher?

## Data Source

**[TennisMyLife](https://stats.tennismylife.org/tennis-match-database)** — a live-updated, MIT-licensed ATP/WTA match database covering 1967–2026. Used here as a replacement for Jeff Sackmann's original `tennis_atp` repository, which was no longer publicly available at the time of this project.

Eight years of match data (2019–2026) were combined, covering roughly 20,000 completed matches with rankings, age, height, tournament context, and surface for both players.

## Approach

1. **Load and combine** 8 years of yearly match CSVs
2. **Reshape** the data from "winner vs. loser" into a neutral "Player A vs. Player B" format — every match is duplicated once with the winner as Player A (target = 1) and once with the loser as Player A (target = 0), so the model learns genuine patterns rather than memorizing which column contains the winner
3. **Engineer features** as differences between Player A and Player B: ranking, ranking points, age, height, and two rolling performance metrics — surface-specific win rate and recent form (last 10 matches) — both calculated using only *prior* match history to avoid leaking future information into the prediction
4. **Train a logistic regression model** and compare it against a naive baseline ("always pick the higher-ranked player")
5. **Save the trained model** for live predictions during the 2026 US Open

**Tools:** Python, pandas, scikit-learn

## Key Findings

| Feature set | Accuracy | Improvement over naive baseline |
|---|---|---|
| Rank, age, height only | 64.4% | +0.7 pts |
| + Surface-specific win rate | 65.9% | +2.2 pts |
| + Recent form (last 10 matches) | 64.9% | +2.1 pts |

**Surface-specific win rate was the strongest engineered feature**, more than tripling the improvement over the naive baseline compared to rank/age/height alone. Adding recent form on top of surface win rate did **not** improve results further — likely because the two features capture overlapping information (a player's recent form is partly a function of which surfaces they've recently played), and it required dropping more rows due to a minimum match-history requirement. The final model uses rank, age, height, and surface-specific win rate.

A naive strategy of always picking the higher-ranked player already gets ~63-64% of matches right — a useful reminder that ranking alone captures most of the predictive signal in professional tennis, and any added feature needs to earn its place.

## Bugs Found & Fixed Along the Way

- **Merge explosion:** an early version of the surface win rate merge used date + surface as the join key, which wasn't actually unique (a player can have multiple matches recorded on the same date). This silently inflated the dataset from ~40,900 rows to over 270,000. Fixed by merging on a unique `match_id` instead.
- **Train/test leakage:** since every match appears twice in the reshaped data (once from each player's perspective), a standard random split could put both versions of the same match on opposite sides of the split — letting the model effectively see a match, mirrored, before being tested on it. Fixed using `GroupShuffleSplit`, grouped by `match_id`, so both versions of any match always land on the same side.
- **Solver convergence:** logistic regression failed to converge due to features on very different numeric scales (ranking points in the thousands vs. win rates between -1 and 1). Fixed with `StandardScaler`.

## Limitations

- Only pre-match information is used; no in-match statistics (aces, break points, etc.), since those wouldn't be available before a match starts
- Surface win rate requires at least 1 prior match on that surface; recent form requires at least 3 prior matches overall — players without enough history are excluded from training
- A simple logistic regression was used for interpretability; more complex models (e.g. gradient boosting) might capture non-linear patterns better, but at the cost of interpretability
- All rolling metrics are calculated only from the training window (2019–2026); live predictions will need each player's most current surface win rate, recalculated with matches since this data was pulled

## Next Steps

The trained model, scaler, and feature list are saved (`tennis_model.pkl`, `tennis_scaler.pkl`, `tennis_feature_cols.pkl`) for use during the 2026 US Open. Predictions will be generated before each match using each player's up-to-date surface-specific win rate, then compared against actual results as the tournament progresses — a live test of whether this model's ~66% accuracy holds up outside the training data.

## Running This Notebook

```bash
pip install pandas numpy scikit-learn jupyter joblib --break-system-packages
jupyter notebook tennis_predictor.ipynb
```

CSV files for each year (2019.csv–2026.csv) should be placed in the same directory as the notebook.
