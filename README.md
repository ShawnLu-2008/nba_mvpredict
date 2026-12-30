# nba_mvpredict
Predicts NBA MVP voting results with a PyTorch neural network. 
Trained on advanced stats (VORP, BPM, WS, PER, usage) and team strength from Basketball Reference data, evaluated by holding out one season at a time, with a Tkinter viewer comparing predicted and actual vote shares.

## How it works
- **Data:** the [NBA/ABA/BAA stats dataset](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats) on Kaggle, loaded with `kagglehub`. Player advanced stats, per-game stats, team summaries, and MVP award shares are merged on season, player, and team.
- **Features:** VORP, BPM, win shares, usage %, PER, team win %, SRS, and league win rank, each normalized within its season so different eras are comparable.
- **Target:** MVP vote share (0 for players who received no votes).
- **Model:** a feedforward network in PyTorch (ReLU, dropout), trained with Adam and MSE loss.
- **Evaluation:** leave-one-season-out. The model trains on every season except one, then predicts the held-out season.
- **Viewer:** a Tkinter window with one tab per season, showing predicted vs. actual vote shares as bar charts. It also includes a forecast for the current season.

## Demo

Each bar on the top graph represents the predicted MVP vote share, whereas the bottom graph represents the actual MVP vote share

**2024:** 

<img width="987" height="727" alt="image" src="https://github.com/user-attachments/assets/5a715bc1-bb46-4fae-b761-af991d04a957" />




## Run it
pip install kagglehub pandas torch matplotlib seaborn
python nba_mvp_predict.py
