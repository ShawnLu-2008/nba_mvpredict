# NBA MVP predictor
# Trains a neural network to predict each player's MVP vote share in a season,
# using advanced stats and team strength. Each season is predicted by a model that
# was trained on all the OTHER seasons (leave-one-season-out), and the results are
# shown in a Tkinter window with one tab per season.
#
# Note: "season" in this dataset is the year the season ENDS (2025 = 2024-25).

import os
import tkinter as tk
from tkinter import ttk

import kagglehub
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # lets matplotlib figures live inside a Tk window

# Download the Kaggle dataset (cached locally after the first run); returns the folder path
path = kagglehub.dataset_download("sumitrodatta/nba-aba-baa-stats")


# ---------------------------------------------------------------------------
# Load the four CSVs we need, keeping only useful columns and seasons after 2000
# ---------------------------------------------------------------------------

# Advanced stats: one row per player per team per season
adv = pd.read_csv(os.path.join(path, "Advanced.csv"),
                  usecols=['season','player','player_id','team','g','mp','bpm','vorp','usg_percent','ws','per']).query('season>2000')

# MVP voting: keep only the MVP award (the file also has other awards)
mvp = pd.read_csv(os.path.join(path, "Player Award Shares.csv"),
                     usecols=['season','award','player','player_id','share']).query("season>2000 and award == 'nba mvp'")

# Team records and SRS (a team-strength rating based on point differential)
team_summaries = pd.read_csv(os.path.join(path, "Team Summaries.csv"),
                             usecols=['season','abbreviation','w','l','srs']).query('season>2000')

# Per-game stats (only points per game is used, for filtering below)
per_game = pd.read_csv(os.path.join(path, "Player Per Game.csv"),usecols=['pts_per_game','season','player_id','team']).query('season>2000')




# Merge helper: left-joins each (table, key columns) pair onto the base table in turn.
# "left" keeps every row of the base table even when the other table has no match.
def chain_merge(base, merges):
    merged = base
    for right, keys in merges:
        merged = pd.merge(merged, right, on=keys, how='left')
    return merged

# Rename so the team column matches the player tables' "team" column (the merge key)
team_summaries = team_summaries.rename(columns={'abbreviation': 'team'})

# Rank each team by win percentage within its season (1 = best record).
# Done here, on the team table, so the rank is among teams (one row per team per season).
team_summaries["win_pct_t"] = team_summaries["w"] / (team_summaries["w"] + team_summaries["l"])
team_summaries["win_rank"] = (team_summaries.groupby("season")["win_pct_t"]
                              .rank(ascending=False, method="min"))

# The dataset's award file stops at 2025, so the 2026 MVP voting points are entered by hand,
# keyed by player_id. Only the players who received votes are listed.
pts_2026 = {"gilgesh01": 939, "jokicni01": 634,
            "wembavi01": 569, "doncilu01": 250, "cunnica01": 117,
            "brownja02": 89, "leonaka01": 1, "mitchdo01": 1}

# Turn the points into vote shares (share = points won / max possible points of 1000)
new = pd.DataFrame({
    "season": 2026,
    "player_id": list(pts_2026),
    "share": [p / 1000 for p in pts_2026.values()],
})

# Keep only the columns needed for merging, then append the hand-entered 2026 rows
mvp = mvp[['season', 'player_id', 'share']]
mvp = pd.concat([mvp, new], ignore_index=True)

# --- Traded players ---
# A player traded mid-season has one row per team plus a combined row labeled 2TM, 3TM, etc.
# Find every player-season that has a combined row...
is_total = adv["team"].str.fullmatch(r"\dTM", na=False)
traded = (adv.loc[is_total, ["season", "player_id"]]
             .drop_duplicates().assign(traded=True))
adv = adv.merge(traded, on=["season", "player_id"], how="left")
# ...and keep only that combined row for them (everyone else keeps their normal row),
# so each player appears once per season
adv = adv[adv["team"].str.fullmatch(r"\dTM", na=False) | adv["traded"].isna()].drop(columns="traded")

# Combine everything into one table with a row per player-season:
#   per-game stats (keyed on season + player + team),
#   team record/rating (season + team), and MVP vote share (season + player)
df = chain_merge(adv, [
    (per_game,       ['season', 'player_id', 'team']),
    (team_summaries, ['season', 'team']),
    (mvp,            ['season', 'player_id']),
])



# Games the team has played so far, and the fraction of those the player appeared in.
# Using a fraction (not a fixed game count) also works for the unfinished current season.
df["team_g"] = df["w"] + df["l"]
df["g_frac"] = df["g"] / df["team_g"]

# Players who got no MVP votes have no row in the award table (NaN) -> share of 0
df["share"] = df["share"].fillna(0)
df["win_pct"] = df["w"] / df["team_g"]

# Keep only realistic MVP candidates: played over half of their team's games,
# scored over 10 points per game, and played for a team with a winning-ish record.
# (Players traded mid-season have no team record, so they drop out here.)
df = df.query("g_frac > 0.5 and pts_per_game>10 and win_pct>0.4")

predict_df = df[df.season == 2027].copy()       # current season, no labels
labeled = df[df.season <= 2026].copy()    # the only rows you train/test on

# Input features for the model
params = ['vorp', 'bpm', 'ws', 'usg_percent', 'per', 'win_pct', 'srs','win_rank']


#--------------------------------------------------------------------------------------------


# Standardize each feature WITHIN each season (subtract that season's mean, divide by its
# standard deviation). This makes values comparable across eras and puts features on a similar scale.
for d in (labeled, predict_df):
    d[params] = d.groupby("season")[params].transform(lambda x: (x - x.mean()) / x.std())


# Convert a DataFrame into PyTorch tensors: X = the features, y = the MVP share (as a column)
def to_tensors(d):
    X = torch.tensor(d[params].values, dtype=torch.float32)
    y = torch.tensor(d["share"].values, dtype=torch.float32).unsqueeze(1)
    return X, y



#---------------------------------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        # Input: one value per feature in params (8)
        # Output: a single number, the predicted MVP vote share
        # Two hidden layers (64 and 32 units) with ReLU; dropout randomly zeroes 20% of
        # units during training to reduce overfitting
        self.fc1 = nn.Sequential(
            nn.Linear(len(params), 64),
            nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32,1)
        )

    # Runs the input through the layers above
    def forward(self, x):
        return self.fc1(x)

#----------------------------------------------------------------------------------------------------


# Train a fresh model on every labeled season EXCEPT `year`, then predict `year`.
# For 2027 (no real MVP results yet) the prediction set is the current-season table instead.
# Returns the held-out season's rows with a new "pred" column.
def predict_n_year(year):
    train = labeled[labeled.season != year]
    test = labeled[labeled.season == year] if year <= 2026 else predict_df

    X_train, y_train = to_tensors(train)
    X_test, y_test = to_tensors(test)


    model = Net()
    loss_fn = nn.MSELoss()  # mean squared error between predicted and actual share
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)


    # Full-batch training: every epoch uses all training rows in a single update
    for epoch in range(450):
        model.train()              # training mode (dropout active)
        optimizer.zero_grad()      # clear gradients from the previous step
        loss = loss_fn(model(X_train), y_train)
        loss.backward()            # compute gradients
        optimizer.step()           # update the weights
        # (optional) print train/test loss every 10 epochs to watch training
        # if epoch % 10 == 0:
        #     model.eval()
        #     with torch.no_grad():
        #         print(epoch, loss.item(), loss_fn(model(X_test), y_test).item())

    # Predict the held-out season: eval mode turns dropout off, no_grad skips gradient tracking
    model.eval()
    with torch.no_grad():
        test = test.assign(pred=model(X_test).squeeze(1).numpy())


    return test


# ---------------------------------------------------------------------------
# GUI: a window with one tab per season
# ---------------------------------------------------------------------------
root = tk.Tk()
root.title("Graphs")
root.geometry("1000x700")

# Create tab container
notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True)


# Function to create graph in a tab
# Draws two bar charts (predicted shares on top, actual shares below) and embeds them in a new tab
def create_tab(pred, actual,title):
    frame = ttk.Frame(notebook)
    notebook.add(frame, text=title)

    fig, axes = plt.subplots(2,1,figsize=(10,5))

    sns.barplot(x="pred", y="player", data=pred,ax=axes[0])
    sns.barplot(x="share", y="player", data=actual,ax=axes[1])
    axes[0].set_title('Predicted MVP Voter Share:')
    axes[1].set_title('Actual MVP Voter Share:')
    # Same x-axis range (0 to 1) on both charts so the bars can be compared directly
    axes[0].set_xlim(0,1)
    axes[1].set_xlim(0,1)

    fig.tight_layout()

    # Put the matplotlib figure inside the Tk tab
    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

    # Remove the figure from pyplot's registry (the canvas above still holds it)
    plt.close(fig)


#----------------------------------------------------------------------------------------------------------------------------

# Every season in the data, once each, in order of appearance (2001 to 2027)
seasons_list = list(dict.fromkeys(df.season))
for season in seasons_list:
    # Train on all other seasons and predict this one
    tot_output = predict_n_year(season)

    print("|---------------------------------",season,"----------------------------------------|")
    # Model's top 12 players by predicted share, and the players who really received votes
    # (for 2027 there are no real votes yet, so the "actual" list is empty)
    pred_output = tot_output.nlargest(12, "pred")
    act_output = tot_output[tot_output.share>0].sort_values(by="share", ascending=False)

    print("Player(Predicted Share):")
    for p, s in zip(pred_output.player, pred_output.pred):
        print(f"{p}({s:.3f})", end='\n')

    print("\n\nPlayer(Actual Share):")
    for p, s in zip(act_output.player, act_output.share):
        print(f"{p}({s:.3f})", end='\n')

    create_tab(pred_output,act_output,season)


# Open the window and wait for the user to browse the tabs
root.mainloop()