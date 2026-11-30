"""과제별 데이터 분할·입력 구성·지표. 표준화 통계는 fold마다 학습 구간에서만 계산한다.

어선 (vessel): 선박-일 하나 = 24시간 × (시간대 특징 41 + 기록 여부 1). 4종 분류.
  분할: ①과 같은 선박 단위 5-fold. 학습 fold 선박의 10%를 조기 종료용 검증으로 뗀다(fold마다 고정).
녹조 (algae): (지점, 기준일) 하나 = 특징 75 + 지점 원-핫 5. 같은 입력을 8단계 넣는다. log10 세포수 변화량 회귀.
  분할: 평가 연도 Y는 ①과 같은 Y년 5~10월 기준일. 학습은 정답일 < (Y−1)년 1월 1일, 검증은 Y−1년 5~10월.
  fold 2026은 대회 분할(split 열)을 그대로 쓴다. 결과는 setting "y2026"에 따로 저장한다(train.setting_of).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from fblib import BUNDLE

CLIP = 5.0


def _standardize(X, rows):
    mu = np.nanmean(X[rows], axis=0)
    sd = np.nanstd(X[rows], axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    Z = (X - mu) / sd
    Z[~np.isfinite(Z)] = 0.0
    return np.clip(Z, -CLIP, CLIP)


class VesselTask:
    name, n_out, T, batch = "vessel", 4, 24, 128
    folds = [0, 1, 2, 3, 4]

    def __init__(self, max_days: int | None = None, max_days_test: int | None = None):
        z = np.load(BUNDLE / "vessel.npz")
        self.X, self.rec_day, self.rec_hour = z["X"], z["rec_day"], z["rec_hour"].astype(np.int64)
        self.y, self.fold, self.vessel = z["day_y"].astype(np.int64), z["day_fold"], z["day_vessel"]
        self.p_catboost, self.classes = z["p_catboost"], list(z["classes"])
        self.d_in = self.X.shape[1] + 1
        self.max_days, self.max_days_test = max_days, max_days_test
        self._fold = None

    def _cap(self, idx, maxd, seed):
        """선박마다 최대 maxd개 선박-일만 무작위로 남긴다(시드 고정, 모든 모델에 같은 표본)."""
        if not maxd:
            return idx
        key = np.random.default_rng(seed).random(len(idx))
        order = np.lexsort((key, self.vessel[idx]))
        v = self.vessel[idx][order]
        start = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
        rank = np.arange(len(v)) - np.repeat(start, np.diff(np.r_[start, len(v)]))
        return np.sort(idx[order][rank < maxd])

    def split(self, k):
        test = np.where(self.fold == k)[0]
        other = self.fold != k
        vs = np.unique(self.vessel[other])
        rng = np.random.default_rng(1000 + k)
        val_v = rng.choice(vs, int(round(0.1 * len(vs))), replace=False)
        is_val = other & np.isin(self.vessel, val_v)
        train = self._cap(np.where(other & ~is_val)[0], self.max_days, 2000 + k)
        val = self._cap(np.where(is_val)[0], self.max_days, 2500 + k)
        return train, val, self._cap(test, self.max_days_test, 3000 + k)

    def prepare(self, k, train):
        if self._fold == (k, len(train)):
            return
        day_mask = np.zeros(len(self.y), dtype=bool)
        day_mask[train] = True
        Z = _standardize(self.X, day_mask[self.rec_day])
        D = np.zeros((len(self.y), self.T, self.d_in), dtype=np.float16)
        D[self.rec_day, self.rec_hour, :-1] = Z
        D[self.rec_day, self.rec_hour, -1] = 1.0
        self._D = torch.from_numpy(D)
        self._fold = (k, len(train))

    def batch_xy(self, idx, device):
        u = self._D[idx].to(device=device, dtype=torch.float32)
        return u, torch.from_numpy(self.y[idx]).to(device)

    def loss(self, out, y):
        return F.cross_entropy(out, y)

    def to_pred(self, out, idx):
        return torch.softmax(out, 1).cpu().numpy()

    def metrics(self, idx, P):
        y, pred = self.y[idx], P.argmax(1)
        f1c = f1_score(y, pred, average=None, labels=range(4))
        return {"n": len(idx), "acc": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
                **{f"f1_{c}": float(f) for c, f in zip(self.classes, f1c)}}

    def baseline(self, idx):
        return self.p_catboost[idx]


def algae_metrics(y_log, p_log):
    """녹조 대회 지표 (PROB_4602 src/common.py와 같은 정의)."""
    t, p = 10 ** y_log - 1, 10 ** p_log - 1
    nse = 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
    r2 = np.corrcoef(t, p)[0, 1] ** 2 if p.std() > 0 else float("nan")
    tp = np.sum((t > 10000) & (p > 10000))
    f1 = 2 * tp / max(np.sum(t > 10000) + np.sum(p > 10000), 1)
    return {"n": len(y_log), "lRMSE": float(np.sqrt(np.mean((y_log - p_log) ** 2))),
            "lMAE": float(np.mean(np.abs(y_log - p_log))), "NSE": float(nse), "R2corr": float(r2), "F1": float(f1)}


class AlgaeTask:
    name, n_out, T, batch = "algae", 1, 8, 64
    folds = list(range(2019, 2026))

    def __init__(self, max_days=None, max_days_test=None):
        z = np.load(BUNDLE / "algae.npz")
        self.X, self.y, self.ly_k0, self.p_catboost = z["X"], z["y"], z["ly_k0"], z["p_catboost"]
        self.base = z["base_date"].astype("datetime64[D]")
        self.target = z["target_date"].astype("datetime64[D]")
        self.year = self.base.astype("datetime64[Y]").astype(int) + 1970
        self.month = self.base.astype("datetime64[M]").astype(int) % 12 + 1
        self.split_col = z["split"]
        st = z["station"]
        self.stations = sorted(set(st))
        self.onehot = (st[:, None] == np.array(self.stations)[None, :]).astype(np.float32)
        self.d_in = self.X.shape[1] + len(self.stations)
        self._fold = None

    def split(self, Y):
        if Y == 2026:
            # 대회 분할 그대로(공지 721): 학습 split=train 2,310건, 조기 종료·학습률 선택 split=valid 256건, 시험 split=test 124건.
            # 2026 정답은 마지막 한 번의 시험 채점에만 쓴다(선택·튜닝에 쓰지 않음).
            s = self.split_col
            return np.where(s == "train")[0], np.where(s == "valid")[0], np.where(s == "test")[0]
        summer = (self.month >= 5) & (self.month <= 10)
        train = np.where(self.target < np.datetime64(f"{Y - 1}-01-01"))[0]
        val = np.where((self.year == Y - 1) & summer & (self.target < np.datetime64(f"{Y}-01-01")))[0]
        test = np.where((self.year == Y) & summer)[0]
        assert not np.isnan(self.y[np.concatenate([train, val, test])]).any()
        return train, val, test

    def prepare(self, Y, train):
        if self._fold == Y:
            return
        Z = np.concatenate([_standardize(self.X, train), self.onehot], axis=1).astype(np.float32)
        self._Z = torch.from_numpy(Z)
        self._fold = Y

    def batch_xy(self, idx, device):
        u = self._Z[idx].to(device).unsqueeze(1).expand(-1, self.T, -1).contiguous()
        return u, torch.from_numpy(self.y[idx] - self.ly_k0[idx]).to(device)

    def loss(self, out, y):
        return F.mse_loss(out.squeeze(-1), y)

    def to_pred(self, out, idx):
        return np.clip(self.ly_k0[idx] + out.squeeze(-1).cpu().numpy(), 0, None)

    def metrics(self, idx, p):
        return algae_metrics(self.y[idx].astype(np.float64), np.asarray(p, dtype=np.float64))

    def baseline(self, idx):
        return self.p_catboost[idx]


TASKS = {"vessel": VesselTask, "algae": AlgaeTask}
