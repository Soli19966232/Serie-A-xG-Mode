"""Download StatsBomb open-data events for Serie A 2015/16 and keep only shots.

Data: https://github.com/statsbomb/open-data (free for non-commercial use, attribution required).
Output: data/shots.csv (not committed to the repo, regenerate with this script).
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID, SEASON_ID = 12, 27  # Serie A 2015/16
OUT = Path(__file__).resolve().parents[1] / "data" / "shots.csv"


def get_json(url: str):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            continue
    raise RuntimeError(f"Could not download {url}")


def shots_from_match(match: dict) -> list[dict]:
    events = get_json(f"{BASE}/events/{match['match_id']}.json")
    rows = []
    for e in events:
        if e["type"]["name"] != "Shot":
            continue
        s = e["shot"]
        ff = s.get("freeze_frame", [])
        opponents = [p for p in ff if not p["teammate"]]
        gk = next((p["location"] for p in opponents if p["position"]["name"] == "Goalkeeper"), None)
        rows.append({
            "match_id": match["match_id"],
            "team": e["team"]["name"],
            "opponent": match["away_team"]["away_team_name"] if e["team"]["name"] == match["home_team"]["home_team_name"] else match["home_team"]["home_team_name"],
            "player": e["player"]["name"],
            "minute": e["minute"],
            "x": e["location"][0],
            "y": e["location"][1],
            "body_part": s["body_part"]["name"],
            "shot_type": s["type"]["name"],
            "technique": s["technique"]["name"],
            "play_pattern": e["play_pattern"]["name"],
            "under_pressure": bool(e.get("under_pressure", False)),
            "first_time": bool(s.get("first_time", False)),
            "gk_x": gk[0] if gk else None,
            "gk_y": gk[1] if gk else None,
            "opponents_in_frame": [p["location"] for p in opponents],
            "outcome": s["outcome"]["name"],
            "sb_xg": s.get("statsbomb_xg"),
        })
    return rows


def main():
    matches = get_json(f"{BASE}/matches/{COMPETITION_ID}/{SEASON_ID}.json")
    print(f"{len(matches)} matches")
    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(shots_from_match, matches))
    df = pd.DataFrame([r for rows in results for r in rows])
    df["opponents_in_frame"] = df["opponents_in_frame"].apply(json.dumps)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} shots to {OUT}")


if __name__ == "__main__":
    main()
