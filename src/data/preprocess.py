"""Tiền xử lý dữ liệu thô Steam. NGƯỜI A — ngày 3-5.

Đầu vào : data/raw/recommendations.csv, games.csv, games_metadata.json
Đầu ra  : data/interim/items.parquet, data/interim/maps.json
          data/interim/interactions.parquet  (chưa chia split)

Chạy:
    python -m src.data.preprocess --config config/default.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAW_COLUMNS = ["user_id", "app_id", "is_recommended", "hours", "date"]
RAW_DTYPES = {
    "user_id": "int64",
    "app_id": "int64",
    "is_recommended": "bool",
    "hours": "float32",
}
ITEM_COLUMNS = [
    "i_idx", "app_id", "title", "date_release", "price_final",
    "win", "mac", "linux", "tags", "description",
]


def load_raw(raw_dir: Path, dtypes: dict | None = None) -> pd.DataFrame:
    """Đọc đúng các cột cần thiết với dtype tường minh để giảm bộ nhớ."""
    path = Path(raw_dir) / "recommendations.csv"
    return pd.read_csv(
        path,
        usecols=RAW_COLUMNS,
        dtype={**RAW_DTYPES, **(dtypes or {})},
        parse_dates=["date"],
        low_memory=False,
    )


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {missing}")


def _review_dates(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values, errors="raise", utc=True)
    if dates.isna().any():
        raise ValueError(f"Có {int(dates.isna().sum())} review không có ngày hợp lệ")
    return dates


def filter_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ review được đề xuất và mỗi cặp user-game chỉ còn review mới nhất."""
    _require_columns(df, ["user_id", "app_id", "is_recommended", "date"])
    positive = df.loc[df["is_recommended"].eq(True)].copy()
    positive["date"] = _review_dates(positive["date"])
    return (
        positive.sort_values("date", kind="stable")
        .drop_duplicates(["user_id", "app_id"], keep="last")
        .reset_index(drop=True)
    )


def cut_time_window(df: pd.DataFrame, start: str) -> pd.DataFrame:
    """Chỉ giữ review từ mốc `start` trở đi."""
    _require_columns(df, ["date"])
    dates = _review_dates(df["date"])
    cutoff = pd.to_datetime(start, errors="raise", utc=True)
    keep = dates >= cutoff
    result = df.loc[keep].copy()
    result["date"] = dates.loc[keep].to_numpy()
    return result.reset_index(drop=True)


def k_core(df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Lọc k-core lặp đến khi mọi user và game đều có ít nhất k tương tác."""
    _require_columns(df, ["user_id", "app_id"])
    if k < 1:
        raise ValueError("k phải là số nguyên dương")

    current = df.copy()
    while not current.empty:
        user_counts = current["user_id"].value_counts()
        item_counts = current["app_id"].value_counts()
        keep_users = user_counts.index[user_counts >= k]
        keep_items = item_counts.index[item_counts >= k]
        filtered = current.loc[
            current["user_id"].isin(keep_users)
            & current["app_id"].isin(keep_items)
        ]
        if len(filtered) == len(current):
            return filtered.reset_index(drop=True)
        current = filtered
    return current.reset_index(drop=True)


def build_index_maps(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ánh xạ user_id và app_id thành chỉ số int32 liên tục bắt đầu từ 0."""
    _require_columns(df, ["user_id", "app_id"])
    if df.empty:
        raise ValueError("Không còn tương tác sau khi lọc; không thể lập chỉ số")

    user_ids = np.sort(df["user_id"].unique())
    app_ids = np.sort(df["app_id"].unique())
    if max(len(user_ids), len(app_ids)) > np.iinfo(np.int32).max:
        raise ValueError("Số user hoặc game vượt quá giới hạn chỉ số int32")

    indexed = df.copy()
    indexed["u_idx"] = np.searchsorted(user_ids, indexed["user_id"]).astype(np.int32)
    indexed["i_idx"] = np.searchsorted(app_ids, indexed["app_id"]).astype(np.int32)
    maps = {"n_users": len(user_ids), "n_items": len(app_ids)}
    return indexed, maps


def build_items(raw_dir: Path, keep_app_ids: np.ndarray) -> pd.DataFrame:
    """Ghép games.csv và metadata thành items.parquet theo ITEM_SCHEMA."""
    raw = Path(raw_dir)
    app_ids = np.sort(np.asarray(keep_app_ids, dtype=np.int64))
    if len(app_ids) > np.iinfo(np.int32).max:
        raise ValueError("Số game vượt quá giới hạn chỉ số int32")
    game_path = raw / "games.csv"
    games = pd.read_csv(
        game_path,
        usecols=[
            "app_id", "title", "date_release", "win", "mac", "linux",
            "price_final",
        ],
        dtype={
            "app_id": "int64",
            "title": "string",
            "win": "bool",
            "mac": "bool",
            "linux": "bool",
            "price_final": "float32",
        },
        low_memory=False,
    )
    games = games.loc[games["app_id"].isin(keep_app_ids)].copy()
    if games["app_id"].duplicated().any():
        raise ValueError("games.csv có app_id trùng lặp")

    found_ids = set(games["app_id"].tolist())
    missing_ids = set(np.asarray(keep_app_ids, dtype=np.int64).tolist()) - found_ids
    if missing_ids:
        sample = sorted(missing_ids)[:10]
        raise ValueError(
            f"games.csv thiếu {len(missing_ids)} game còn tương tác; ví dụ app_id: {sample}"
        )

    metadata_by_id: dict[int, tuple[str, str]] = {}
    with (raw / "games_metadata.json").open(encoding="utf-8") as file:
        for line in file:
            metadata = json.loads(line)
            app_id = int(metadata["app_id"])
            if app_id in found_ids:
                tags = metadata.get("tags") or []
                if isinstance(tags, str):
                    tags_text = tags
                else:
                    tags_text = "|".join(str(tag) for tag in tags)
                metadata_by_id[app_id] = (
                    tags_text,
                    str(metadata.get("description") or ""),
                )

    games["date_release"] = (
        pd.to_datetime(games["date_release"], errors="raise", utc=True)
        .astype("int64")
        // 1_000_000_000
    )
    games["price_final"] = games["price_final"].astype(np.float32)
    for column in ("win", "mac", "linux"):
        games[column] = games[column].astype(bool)
    games["tags"] = games["app_id"].map(
        lambda app_id: metadata_by_id.get(int(app_id), ("", ""))[0]
    ).astype("string")
    games["description"] = games["app_id"].map(
        lambda app_id: metadata_by_id.get(int(app_id), ("", ""))[1]
    ).astype("string")
    games["title"] = games["title"].astype("string")
    games["i_idx"] = np.searchsorted(app_ids, games["app_id"]).astype(np.int32)

    return games[ITEM_COLUMNS].sort_values("i_idx").reset_index(drop=True)


def report_stats(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng số user/game/tương tác, độ thưa và median tương tác mỗi user."""
    def summarize(name: str, df: pd.DataFrame) -> dict:
        n_users = int(df["user_id"].nunique())
        n_items = int(df["app_id"].nunique())
        n_interactions = len(df)
        sparsity = (
            1.0 - n_interactions / (n_users * n_items)
            if n_users and n_items else 0.0
        )
        median_per_user = (
            float(df["user_id"].value_counts().median()) if n_users else 0.0
        )
        return {
            "stage": name,
            "users": n_users,
            "games": n_items,
            "interactions": n_interactions,
            "sparsity": sparsity,
            "median_interactions_per_user": median_per_user,
        }

    return pd.DataFrame([
        summarize("before_k_core", before),
        summarize("after_k_core", after),
    ]).set_index("stage")


def main(config_path: str) -> None:
    with Path(config_path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    raw_dir = Path(config["paths"]["raw"])
    interim_dir = Path(config["paths"]["interim"])
    preprocess_config = config["preprocess"]
    k = int(preprocess_config["k_core"])

    reviews = load_raw(raw_dir)
    positive = filter_positive(reviews)
    in_window = cut_time_window(
        positive, preprocess_config["time_window_start"]
    )
    filtered = k_core(in_window, k=k)
    if filtered.empty:
        raise ValueError(
            "Không còn tương tác sau lọc; kiểm tra time_window_start và k_core"
        )

    print("Statistics before and after k-core:")
    print(report_stats(in_window, filtered).to_string())

    indexed, maps = build_index_maps(filtered)
    indexed["ts"] = (
        _review_dates(indexed["date"]).astype("int64") // 1_000_000_000
    ).astype(np.int64)
    interactions = indexed[["u_idx", "i_idx", "hours", "ts"]].astype({
        "u_idx": "int32",
        "i_idx": "int32",
        "hours": "float32",
        "ts": "int64",
    })
    items = build_items(raw_dir, indexed["app_id"].unique())

    interim_dir.mkdir(parents=True, exist_ok=True)
    interactions.to_parquet(interim_dir / "interactions.parquet", index=False)
    items.to_parquet(interim_dir / "items.parquet", index=False)
    maps["seed"] = int(config.get("seed", 42))
    with (interim_dir / "maps.json").open("w", encoding="utf-8") as file:
        json.dump(maps, file, ensure_ascii=False, indent=2)

    print(f"\nWrote {len(interactions):,} interactions and {len(items):,} games to {interim_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/default.yaml")
    main(p.parse_args().config)
