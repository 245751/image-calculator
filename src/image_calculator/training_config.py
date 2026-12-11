"""SSD学習のハイパーパラメータ。"""

import math
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    num_epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    momentum: float
    weight_decay: float
    warmup_epochs: int
    warmup_start_factor: float
    min_learning_rate: float
    early_stopping_patience: int
    early_stopping_min_delta: float
    train_shear_degrees: float
    train_shear_probability: float
    digit_seven_extra_weight: float

    seeds: tuple[int, ...] = (42, 43, 44)

    @classmethod
    def load(cls, path: Path):
        return cls.from_yaml(path.read_bytes())

    @classmethod
    def from_yaml(cls, content: bytes):
        try:
            values = yaml.safe_load(content.decode("utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"YAMLの構文を確認してください: {exc}") from exc
        if not isinstance(values, dict):
            raise ValueError("設定はYAMLのマッピングで指定してください")
        seeds = values.pop("seeds", list(cls.seeds))
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("seeds には1個以上の整数をリストで指定してください")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("seeds の各値は0以上2**32未満の整数にしてください")
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds に同じ値を複数指定することはできません")
        for field in fields(cls):
            if field.name == "seeds":
                continue
            value = values.get(field.name)
            if field.type is int:
                if type(value) is not int:
                    raise ValueError(f"{field.name} には整数を指定してください")
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{field.name} には有限の数値を指定してください")
            if value < 0:
                raise ValueError(f"{field.name} は0以上にしてください")

        config = cls(**values, seeds=tuple(seeds))
        for key in ("num_epochs", "batch_size", "learning_rate", "early_stopping_patience"):
            if values[key] == 0:
                raise ValueError(f"{key} は0より大きくしてください")
        if config.min_learning_rate > config.learning_rate:
            raise ValueError("min_learning_rate は learning_rate 以下にしてください")
        if config.train_shear_degrees >= 90:
            raise ValueError("train_shear_degrees は90未満にしてください")
        for key in ("warmup_start_factor", "train_shear_probability"):
            if values[key] > 1:
                raise ValueError(f"{key} は1以下にしてください")
        return config
