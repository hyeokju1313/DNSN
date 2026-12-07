#!/usr/bin/env python3
"""특징 품질 점검 + 기준선 모델 (최종 모델 아님)

1. 결측/클래스별 분포            -> reports/missing_by_feature.csv, class_medians.csv
2. 선박 단위 5-fold 교차검증      -> reports/baseline_cv.json, confusion_matrix.png
   (선박 1척 = 1행이라 StratifiedKFold = rfid GroupKFold, 즉 '처음 보는 선박' 조건)
3. 연도 이전 점검: 2025 테스트 항적 중 2026 학습셋에도 있는 선박을,
   그 선박을 학습에서 뺀 fold 모델로 예측 -> 2026 라벨과 비교 (ID 암기 없음, 2026->2025 drift 확인용)
4. 위치 특징(모항·조업해역 좌표) 제외 버전 비교, 순열 중요도
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA, REP, FIG = (os.path.join(ROOT, d) for d in ("data", "reports", "figures"))
CLASSES = ["연안복합", "자망", "통발", "채낚기연승낚시"]
LOC = ["home_lon", "home_lat", "op_lon_med", "op_lat_med"]
NON_FEAT = ["rfid_id", "fishing_code", "also_in_train", "low_data", "in_testA_sample", "in_testB_sample"]


def model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def cv(tr, feats, te=None, seed=0):
    X, y = tr[feats], tr.fishing_code
    oof = pd.Series(index=tr.index, dtype=object)
    oof_p = np.zeros((len(tr), len(CLASSES)))
    te_pred = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for k, (a, b) in enumerate(skf.split(X, y)):
        m = model().fit(X.iloc[a], y.iloc[a])
        oof.iloc[b] = m.predict(X.iloc[b])
        oof_p[b] = m.predict_proba(X.iloc[b])   # 주의: 열 순서는 m.classes_ (정렬순: 연안복합, 자망, 채낚기연승낚시, 통발), CLASSES 순서 아님
        if te is not None:   # 이 fold에서 학습에 안 쓴 선박만 2025 항적으로 예측
            held = set(tr.rfid_id.iloc[b])
            t = te[te.rfid_id.isin(held)]
            if len(t):
                for rid, p in zip(t.rfid_id, m.predict(t[feats])):
                    te_pred[rid] = p
    return oof, oof_p, te_pred


def main():
    tr = pd.read_parquet(os.path.join(DATA, "vessel_features_train.parquet"))
    te = pd.read_parquet(os.path.join(DATA, "vessel_features_test.parquet"))
    feats = [c for c in tr.columns if c not in NON_FEAT]

    # 1. 결측 / 클래스별 분포
    miss = pd.DataFrame({"train_missing": tr[feats].isna().mean(), "test_missing": te[feats].isna().mean()}).round(3)
    miss.to_csv(os.path.join(REP, "missing_by_feature.csv"), encoding="utf-8-sig")
    med = tr.groupby("fishing_code")[feats].median().T[CLASSES]
    med.round(3).to_csv(os.path.join(REP, "class_medians.csv"), encoding="utf-8-sig")

    res = {"n_train": len(tr), "n_features": len(feats)}
    # 2. 교차검증 (전체 특징)
    oof, oof_p, te_pred = cv(tr, feats, te)
    y = tr.fishing_code
    res["cv_all_features"] = {"accuracy": round(accuracy_score(y, oof), 4), "macro_f1": round(f1_score(y, oof, average="macro"), 4),
                              "per_class_f1": dict(zip(CLASSES, np.round(f1_score(y, oof, average=None, labels=CLASSES), 4)))}
    ok = ~tr.low_data
    res["cv_all_features_n_rows>=24"] = {"n": int(ok.sum()), "accuracy": round(accuracy_score(y[ok], oof[ok]), 4),
                                         "macro_f1": round(f1_score(y[ok], oof[ok], average="macro"), 4)}
    res["cv_all_features_low_data"] = {"n": int((~ok).sum()), "accuracy": round(accuracy_score(y[~ok], oof[~ok]), 4)}
    res["classification_report"] = classification_report(y, oof, labels=CLASSES, output_dict=True, zero_division=0)

    # 3. 연도 이전 (2026 학습 -> 2025 항적)
    lab = tr.set_index("rfid_id").fishing_code
    tp = pd.Series(te_pred)
    yt = lab.reindex(tp.index)
    res["year_transfer_2026_to_2025"] = {"n_vessels": int(len(tp)), "accuracy": round(accuracy_score(yt, tp), 4),
                                         "macro_f1": round(f1_score(yt, tp, average="macro"), 4),
                                         "per_class_f1": dict(zip(CLASSES, np.round(f1_score(yt, tp, average=None, labels=CLASSES), 4)))}
    a_ids = set(te.loc[te.in_testA_sample, "rfid_id"])
    ta = tp[tp.index.isin(a_ids)]
    if len(ta):
        res["year_transfer_testA_sample_vessels"] = {"n": int(len(ta)), "accuracy": round(accuracy_score(lab.reindex(ta.index), ta), 4)}

    # 4. 위치 특징 제외
    nf = [f for f in feats if f not in LOC]
    oof2, _, te2 = cv(tr, nf, te)
    tp2 = pd.Series(te2)
    res["cv_without_location"] = {"accuracy": round(accuracy_score(y, oof2), 4), "macro_f1": round(f1_score(y, oof2, average="macro"), 4),
                                  "year_transfer_accuracy": round(accuracy_score(lab.reindex(tp2.index), tp2), 4),
                                  "year_transfer_macro_f1": round(f1_score(lab.reindex(tp2.index), tp2, average="macro"), 4)}

    # 순열 중요도 (한 fold 홀드아웃)
    skf = StratifiedKFold(5, shuffle=True, random_state=1)
    a, b = next(skf.split(tr[feats], y))
    m = model().fit(tr[feats].iloc[a], y.iloc[a])
    pi = permutation_importance(m, tr[feats].iloc[b], y.iloc[b], scoring="f1_macro", n_repeats=5, random_state=0, n_jobs=4)
    imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(REP, "permutation_importance.csv"), index=False, encoding="utf-8-sig")
    res["top15_features"] = imp.head(15).round(4).values.tolist()

    # 혼동행렬 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "AppleGothic"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (yy, pp, title) in zip(axes, [(y, oof, "교차검증 (2026, 처음 보는 선박)"), (yt, tp, "연도 이전 (2026 학습 → 2025 항적)")]):
        cm = confusion_matrix(yy, pp, labels=CLASSES, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black", fontsize=10)
        ax.set_xticks(range(4), CLASSES, fontsize=9)
        ax.set_yticks(range(4), CLASSES, fontsize=9)
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")
        ax.set_title(f"{title}\nacc={accuracy_score(yy, pp):.3f}, macro-F1={f1_score(yy, pp, average='macro'):.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "confusion_matrix.png"), dpi=110)

    with open(os.path.join(REP, "baseline_cv.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "classification_report"}, ensure_ascii=False, indent=1, default=float))
    print("\n결측 상위:\n", miss.sort_values("train_missing", ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
