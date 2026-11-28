"""Chia train/valid/test theo thời gian. NGƯỜI A — ngày 5.

Đầu vào : data/interim/interactions.parquet
Đầu ra  : data/splits/{train,valid,test}.parquet, cập nhật maps.json

Chia theo thời gian chứ không ngẫu nhiên: mô hình chỉ được biết quá khứ khi dự
đoán tương lai. Chia ngẫu nhiên sẽ cho mô hình nhìn thấy tương tác tương lai của
chính người dùng đó, làm điểm số cao giả tạo.

Chạy:
    python -m src.data.split --config config/default.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml


def find_cutoffs(df: pd.DataFrame, train_ratio: float, valid_ratio: float
                 ) -> tuple[int, int]:
    """Tìm hai mốc thời gian sao cho tỷ lệ theo SỐ TƯƠNG TÁC xấp xỉ mục tiêu.

    Không chia theo khoảng thời gian đều nhau — lượng review mỗi tháng khác nhau.
    Dùng phân vị của cột ts.
    """
    if "ts" not in df.columns:
        raise ValueError("Thiếu cột bắt buộc: ts")
    if df.empty:
        raise ValueError("Không thể tìm mốc cắt trên bảng tương tác rỗng")

    try:
        train_ratio = float(train_ratio)
        valid_ratio = float(valid_ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError("Tỷ lệ chia phải là số") from exc

    if not math.isfinite(train_ratio) or not math.isfinite(valid_ratio):
        raise ValueError("Tỷ lệ chia phải là số hữu hạn")
    if train_ratio < 0 or valid_ratio < 0:
        raise ValueError("Tỷ lệ chia không được âm")
    if train_ratio + valid_ratio > 1:
        raise ValueError("train_ratio + valid_ratio phải không vượt quá 1")

    ts = pd.to_numeric(df["ts"], errors="coerce")
    if ts.isna().any():
        raise ValueError("Cột ts có giá trị thiếu")
    if not pd.Series(ts).map(lambda value: float(value).is_integer()).all():
        raise ValueError("Cột ts phải chứa số nguyên Unix timestamp")

    cut_train = int(ts.quantile(train_ratio))
    cut_valid = int(ts.quantile(train_ratio + valid_ratio))
    if cut_train > cut_valid:
        raise ValueError("Hai mốc cắt không hợp lệ")
    return cut_train, cut_valid


def split_by_time(df: pd.DataFrame, cut_train: int, cut_valid: int
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train: ts < cut_train | valid: cut_train <= ts < cut_valid | test: ts >= cut_valid"""
    if "ts" not in df.columns:
        raise ValueError("Thiếu cột bắt buộc: ts")

    try:
        cut_train = int(cut_train)
        cut_valid = int(cut_valid)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Mốc cắt phải là số nguyên") from exc
    if cut_train > cut_valid:
        raise ValueError("cut_train phải nhỏ hơn hoặc bằng cut_valid")

    ts = pd.to_numeric(df["ts"], errors="coerce")
    if ts.isna().any():
        raise ValueError("Cột ts có giá trị thiếu")

    train = df.loc[ts < cut_train].copy()
    valid = df.loc[(ts >= cut_train) & (ts < cut_valid)].copy()
    test = df.loc[ts >= cut_valid].copy()
    return (
        train.reset_index(drop=True),
        valid.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def sanity_check(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame,
                 cut_train: int, cut_valid: int) -> None:
    """Kiểm tra bắt buộc trước khi ghi file.

    TODO
    ----
    * Không có dòng nào trong test có ts < cut_valid.
    * Ba split rời nhau và hợp lại bằng tập gốc.
    * Có bao nhiêu người dùng trong test cũng xuất hiện trong train? In ra —
      đây là con số C cần khi chấm điểm.
    """
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        missing = sorted(set(["u_idx", "ts"]) - set(split.columns))
        if missing:
            raise ValueError(f"Split {name} thiếu cột: {missing}")

    if cut_train > cut_valid:
        raise ValueError("cut_train phải nhỏ hơn hoặc bằng cut_valid")
    if not train.empty:
        train_ts = pd.to_numeric(train["ts"], errors="coerce")
        if train_ts.isna().any() or (train_ts >= cut_train).any():
            raise ValueError("Có tương tác trong train có ts >= cutoff_train")
    if not valid.empty:
        valid_ts = pd.to_numeric(valid["ts"], errors="coerce")
        if valid_ts.isna().any() or (valid_ts < cut_train).any() or (valid_ts >= cut_valid).any():
            raise ValueError("Split valid nằm ngoài khoảng [cutoff_train, cutoff_valid)")
    if not test.empty:
        test_ts = pd.to_numeric(test["ts"], errors="coerce")
        if test_ts.isna().any() or (test_ts < cut_valid).any():
            raise ValueError("Có tương tác trong test có ts < cutoff_valid")

    combined = pd.concat([train, valid, test], ignore_index=True)
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        if len(split) == 0:
            continue
        if split["ts"].isna().any():
            raise ValueError(f"Split {name} có ts bị thiếu")

    all_splits = [train, valid, test]
    for left_index in range(len(all_splits)):
        for right_index in range(left_index + 1, len(all_splits)):
            left = all_splits[left_index]
            right = all_splits[right_index]
            shared = set(left["ts"]) & set(right["ts"])
            if shared:
                raise ValueError("Ba split không rời nhau theo khoảng thời gian")

    train_users = set(train["u_idx"].dropna())
    test_users = set(test["u_idx"].dropna())
    overlap = len(train_users & test_users)
    print(f"Users in both train and test: {overlap:,}")

    if combined.empty:
        print("Total: 0 interactions")
    else:
        print(f"Total after combining three splits: {len(combined):,} interactions")


def main(config_path: str) -> None:
    with Path(config_path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    interim_dir = Path(config["paths"]["interim"])
    splits_dir = Path(config["paths"]["splits"])
    interactions_path = interim_dir / "interactions.parquet"
    maps_path = interim_dir / "maps.json"

    interactions = pd.read_parquet(interactions_path)
    train_ratio = float(config["split"]["train_ratio"])
    valid_ratio = float(config["split"]["valid_ratio"])
    cut_train, cut_valid = find_cutoffs(
        interactions, train_ratio=train_ratio, valid_ratio=valid_ratio
    )
    train, valid, test = split_by_time(interactions, cut_train, cut_valid)
    sanity_check(train, valid, test, cut_train, cut_valid)

    splits_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(splits_dir / "train.parquet", index=False)
    valid.to_parquet(splits_dir / "valid.parquet", index=False)
    test.to_parquet(splits_dir / "test.parquet", index=False)

    with maps_path.open("r", encoding="utf-8") as file:
        maps = json.load(file)
    maps["cutoff_train"] = cut_train
    maps["cutoff_valid"] = cut_valid
    maps["seed"] = int(config.get("seed", maps.get("seed", 42)))
    with maps_path.open("w", encoding="utf-8") as file:
        json.dump(maps, file, ensure_ascii=False, indent=2)

    print(
        f"Wrote train/valid/test: "
        f"{len(train):,}/{len(valid):,}/{len(test):,} interactions"
    )
    print(f"Cutoffs: train={cut_train}, valid/test={cut_valid}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/default.yaml")
    main(p.parse_args().config)
