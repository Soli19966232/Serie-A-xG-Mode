# Serie A xG Model (2015/16)

An expected-goals (xG) model built from scratch on free [StatsBomb open data](https://github.com/statsbomb/open-data),
with team-level and player-level analysis of the 2015/16 Serie A season (380 matches, ~10,000 shots).

## What it does
1. **Downloads** all Serie A 2015/16 event data and keeps the shots, including freeze-frame positions (`src/download_shots.py`).
2. **Engineers features**: distance, shooting angle, goalkeeper distance, number of defenders in the shot triangle, nearest defender, body part, shot type, technique, play pattern, pressure, first-time shot.
3. **Trains and compares** a logistic regression and a gradient boosting model with 5-fold cross-validation **grouped by match**, so shots from the same game never appear in both train and test (`src/xg_model.py`).
4. **Analyses** the out-of-fold xG: team attack and defence, and non-penalty finishing over/under-performance by player.

## Results

| Model | Log loss | Brier | ROC AUC |
|---|---|---|---|
| Logistic regression | 0.2371 | 0.0668 | 0.8354 |
| Gradient boosting | 0.2381 | 0.0667 | 0.8296 |
| StatsBomb xG (benchmark) | 0.2337 | 0.0656 | 0.8411 |

- The simple logistic regression matches the more complex model, so it is the one used for the analysis. With ~950 goals, extra model complexity does not pay off.
- Both models come close to StatsBomb's own xG, which uses richer data.
- Teams like Napoli and Juventus lead the xG difference table, consistent with their league positions. Roma scored far more than their xG suggests.
- Among players with at least 40 non-penalty shots, Higuain (+9.8 goals over xG) and Salah (+5.8) stand out above expectation; Dzeko (-6.7) is the biggest underperformer.

| | |
|---|---|
| ![Calibration](results/calibration.png) | ![Team goals vs xG](results/team_goals_vs_xg.png) |

![Player over and under performance](results/player_over_under_performance.png)

Full tables are in `results/` (`team_xg_serie_a_2015_16.csv`, `player_finishing_npxg.csv`, `model_comparison.csv`).

## Run it
```bash
pip install -r requirements.txt
python src/download_shots.py   # about 40 seconds, creates data/shots.csv
python src/xg_model.py         # trains models, writes tables and figures to results/
```

## Limitations and next steps
- xG here is shot-based and uses a single season, so player over/under-performance is noisy (small samples, finishing luck).
- No tracking data or shot placement (post-shot xG) is used.
- Next: add post-shot xG, expected threat (xT) from passes and carries, and a player-comparison tool for recruitment.

## Data and licence
Event data is provided by StatsBomb under their [open data licence](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf)
(free for non-commercial use, attribution required). The data itself is not included in this repository.
