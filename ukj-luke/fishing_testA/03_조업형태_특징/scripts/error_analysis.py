#!/usr/bin/env python3
"""기준선 모델 오류 분석: 어디서 틀리는가

실행: python3 error_analysis.py  (약 1분)
출력: reports/oof_predictions.csv, reports/error_analysis.json
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, roc_auc_score
from baseline_check import model, CLASSES, NON_FEAT, LOC, DATA, REP


def acc_by(df, col, bins=None, labels=None):
    s = pd.cut(df[col], bins=bins, labels=labels) if bins is not None else df[col]
    g = df.groupby(s, observed=True)
    return pd.DataFrame({"n": g.size(), "accuracy": g.ok.mean().round(3),
                         "macro_f1": g.apply(lambda x: f1_score(x.y, x.pred, average="macro", labels=CLASSES, zero_division=0)).round(3)})


def main():
    tr = pd.read_parquet(os.path.join(DATA, "vessel_features_train.parquet"))
    feats = [c for c in tr.columns if c not in NON_FEAT]
    X, y = tr[feats], tr.fishing_code
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    proba = cross_val_predict(model(), X, y, cv=skf, method="predict_proba")
    df = tr[["rfid_id", "fishing_code", "n_rows", "moving_hours", "moving_ratio", "op_extent_km", "home_lat", "home_lon", "low_data"]].copy()
    df["y"] = y
    order = np.unique(y)            # sklearn predict_proba 열 순서 = 정렬된 클래스 (연안복합, 자망, 채낚기연승낚시, 통발)
    df["pred"] = order[proba.argmax(1)]
    df["conf"] = proba.max(1)
    for i, c in enumerate(order):
        df[f"p_{c}"] = proba[:, i]
    df["ok"] = df.y == df.pred
    df.to_csv(os.path.join(REP, "oof_predictions.csv"), index=False, encoding="utf-8-sig")
    out = {"overall": {"accuracy": round(df.ok.mean(), 4), "macro_f1": round(f1_score(df.y, df.pred, average="macro"), 4)}}

    # 1. 클래스별 정밀도/재현율
    p, r, f, s = precision_recall_fscore_support(df.y, df.pred, labels=CLASSES, zero_division=0)
    out["per_class"] = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=CLASSES).round(3).to_dict("index")

    # 2. 오류 유형 (실제 -> 예측) 상위
    err = df[~df.ok].groupby(["y", "pred"]).size().sort_values(ascending=False)
    out["error_pairs"] = [{"실제": a, "예측": b, "건수": int(n), "전체 오류 중 비율": round(n / (~df.ok).sum(), 3)} for (a, b), n in err.items()]

    # 3. 두 클래스씩 떼어 놓고 이진 분류: 본질적으로 얼마나 구분되는가
    pair = {}
    for a, b in [("연안복합", "자망"), ("연안복합", "통발"), ("자망", "통발"), ("연안복합", "채낚기연승낚시"), ("자망", "채낚기연승낚시")]:
        m = tr.fishing_code.isin([a, b])
        yy = (tr.fishing_code[m] == b).astype(int)
        pp = cross_val_predict(model(), X[m], yy, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        pair[f"{a} vs {b}"] = {"AUC": round(roc_auc_score(yy, pp), 3), "n": int(m.sum())}
    out["pairwise_auc"] = pair

    # 4. 데이터 양 / 활동량별 정확도
    out["by_n_rows"] = acc_by(df, "n_rows", [0, 24, 72, 300, 1000, 1e9], ["<24", "24-71", "72-299", "300-999", "1000+"]).to_dict("index")
    out["by_moving_hours"] = acc_by(df.fillna({"moving_hours": 0}), "moving_hours", [-1, 0, 10, 50, 200, 1e9], ["0", "1-10", "11-50", "51-200", "200+"]).to_dict("index")
    # 5. 활동 범위(좁을수록 형태 정보 적음)
    out["by_op_extent_km"] = acc_by(df.dropna(subset=["op_extent_km"]), "op_extent_km", [-1, 2, 5, 10, 30, 1e9], ["<2", "2-5", "5-10", "10-30", "30+"]).to_dict("index")
    # 6. 지역 (모항 위경도 기준 대략 구분)
    reg = np.select([df.home_lon >= 128.9, df.home_lat >= 35.6, df.home_lat < 33.8, df.home_lon < 126.9],
                    ["동해", "서해 중·북부", "제주", "서남해"], "남해")
    df["region"] = np.where(df.home_lat.isna(), "모항 불명", reg)
    out["by_region"] = acc_by(df, "region").to_dict("index")
    out["label_mix_by_region"] = pd.crosstab(df.region, df.y, normalize="index").round(3).to_dict("index")
    # 7. 확신도: 틀린 예측 중 높은 확신(>=0.7)으로 틀린 비율 -> 라벨과 행동이 어긋난 선박
    wrong = df[~df.ok]
    out["confident_errors"] = {"오류 중 확신도>=0.7 비율": round((wrong.conf >= 0.7).mean(), 3),
                               "확신도>=0.7 오류 건수": int((wrong.conf >= 0.7).sum()),
                               "그중 유형": {f"{a}→{b}": int(n) for (a, b), n in
                                          wrong[wrong.conf >= 0.7].groupby(["y", "pred"]).size().sort_values(ascending=False).head(5).items()}}
    out["accuracy_by_confidence"] = acc_by(df, "conf", [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01], ["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8+"]).to_dict("index")
    # 8. 이웃 일관성: 같은 모항(1km 격자) 선박 중 라벨이 섞인 정도
    hp = df.dropna(subset=["home_lat"]).assign(hcell=lambda d: (d.home_lon / 0.01).round().astype(int).astype(str) + "_" + (d.home_lat / 0.01).round().astype(int).astype(str))
    port = hp.groupby("hcell").y.agg(["size", lambda s: s.value_counts(normalize=True).iat[0]])
    port.columns = ["n", "major_share"]
    big = port[port.n >= 10]
    out["home_port_label_purity"] = {"선박 10척 이상 모항 격자 수": int(len(big)),
                                     "모항 내 최다 라벨 비율 (중앙값)": round(big.major_share.median(), 3)}

    with open(os.path.join(REP, "error_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
