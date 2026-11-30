"""어선 조업형태 분류 시연(Prototype)

선박 하나를 고르면 세 모델의 업종 예측을 나란히 보여준다. 시연 선박은 fold 0(시연 모델이 학습에 쓰지 않은 선박)이다.
  - ① 대회 제출 모델: 미리 계산한 fold 밖 예측(refs/vessel_refs.npz)
  - ② 같은 크기 GRU, ③ 커넥톰(k1500): demo/models의 가중치로 요청마다 CPU에서 바로 추론
선박 단위 확률은 일별 확률의 log 평균으로 합친다(comp_report.py와 같은 방식). 입력은 본 실험과 같은 시험 표본(선박당 최대 20일)이다.
항적(시간대별 평균 경위도)과 날짜·시간대별 기록 유무도 함께 보여준다.

실행(flybench 폴더에서, 먼저 demo/train_demo.py로 가중치를 만든다):
  ../../.venv/bin/python demo/app.py                 # 브라우저에서 http://127.0.0.1:8765
  ../../.venv/bin/python demo/app.py --cli 사례       # 사례 목록
  ../../.venv/bin/python demo/app.py --cli <선박 ID>  # 터미널에 결과 출력
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FB = HERE.parent
sys.path.insert(0, str(FB))
from fblib import build_model  # noqa: E402
from tasks import VesselTask  # noqa: E402

FOLD, SEED, SIZE = 0, 0, "k1500"
NETS = [("gru_match", "② 같은 크기 GRU"), ("conn", "③ 커넥톰 (k1500)")]


class Demo:
    def __init__(self):
        t0 = time.time()
        print("데이터 준비 중 (30초 안팎)...", flush=True)
        self.task = VesselTask(max_days=5, max_days_test=20)
        train, _, test = self.task.split(FOLD)
        self.task.prepare(FOLD, train)
        z = np.load(FB / "bundle" / "vessel.npz")
        self.day_date = z["day_date"]
        feats = [str(f) for f in z["feats"]]
        self.f_lon, self.f_lat = feats.index("lon_mean"), feats.index("lat_mean")
        self.classes = [str(c) for c in self.task.classes]
        ref = np.load(FB / "refs" / "vessel_refs.npz")
        rv = ref["vessel"]
        dv = self.task.vessel[test]
        order = np.argsort(dv, kind="stable")
        test, dv = test[order], dv[order]
        self.ves, start = np.unique(dv, return_index=True)
        bounds = np.r_[start, len(dv)]
        self.days = {int(v): test[bounds[i]:bounds[i + 1]] for i, v in enumerate(self.ves)}
        pos = np.searchsorted(rv, self.ves)
        assert np.array_equal(rv[pos], self.ves)
        self.y = {int(v): int(ref["y"][p]) for v, p in zip(self.ves, pos)}
        self.nrec = {int(v): int(ref["n_rec"][p]) for v, p in zip(self.ves, pos)}
        self.p_final = {int(v): ref["p_final"][p] for v, p in zip(self.ves, pos)}
        self.nets = {}
        for m, _ in NETS:
            ck = torch.load(HERE / "models" / f"{m}_{SIZE}_fold{FOLD}_seed{SEED}.pt", map_location="cpu", weights_only=False)
            net, _ = build_model(m, SIZE, self.task.d_in, self.task.n_out, SEED)
            net.load_state_dict(ck["state"], strict=False)
            self.nets[m] = net.eval()
        self.rec_order = np.argsort(self.task.rec_day, kind="stable")
        self.rec_sorted = self.task.rec_day[self.rec_order]
        self.pred = {m: {} for m in ["final"] + [m for m, _ in NETS]}
        for v in self.ves:
            v = int(v)
            self.pred["final"][v] = int(self.p_final[v].argmax())
        for m, _ in NETS:
            day_p = self._day_probs(m, test)
            for v in self.ves:
                v = int(v)
                sel = np.searchsorted(test, self.days[v])
                self.pred[m][v] = int(self._agg(day_p[sel]).argmax())
        self._make_presets()
        print(f"준비 끝 ({time.time() - t0:.0f}초). 시연 선박 {len(self.ves):,}척", flush=True)

    def _day_probs(self, m, idx, bs=2048):
        out = []
        with torch.no_grad():  # 서버 요청 스레드마다 기울기 계산을 꺼야 한다(설정이 스레드별이다)
            for s in range(0, len(idx), bs):
                u, _ = self.task.batch_xy(idx[s:s + bs], "cpu")
                out.append(torch.softmax(self.nets[m](u), 1).numpy())
        return np.concatenate(out)

    @staticmethod
    def _agg(day_p, eps=1e-9):
        lp = np.log(day_p.astype(float) + eps).mean(0)
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def _make_presets(self):
        V = [int(v) for v in self.ves]
        y, f, g, c = self.y, self.pred["final"], self.pred["gru_match"], self.pred["conn"]
        k_trap, k_squid = self.classes.index("통발"), self.classes.index("채낚기연승낚시")
        groups = [
            ("all_right", "세 모델 모두 맞힘", [v for v in V if f[v] == g[v] == c[v] == y[v] and self.nrec[v] > 20]),
            ("conn_only_wrong", "② GRU는 맞히고 ③ 커넥톰은 틀림", [v for v in V if g[v] == y[v] and c[v] != y[v]]),
            ("conn_only_right", "③ 커넥톰은 맞히고 ② GRU는 틀림", [v for v in V if c[v] == y[v] and g[v] != y[v]]),
            ("trap_all_wrong", "통발: 세 모델 모두 틀림", [v for v in V if y[v] == k_trap and f[v] != y[v] and g[v] != y[v] and c[v] != y[v]]),
            ("squid", "채낚기연승낚시 선박", [v for v in V if y[v] == k_squid]),
            ("short", "기록 1~2건인 짧은 항적", [v for v in V if self.nrec[v] <= 2]),
        ]
        rng = np.random.default_rng(0)
        self.presets = []
        for key, label, vs in groups:
            pick = sorted(rng.choice(vs, min(6, len(vs)), replace=False).tolist()) if vs else []
            self.presets.append({"key": key, "label": label, "count": len(vs),
                                 "vessels": [{"id": v, "truth": self.classes[y[v]]} for v in pick]})
        self.acc = {k: float(np.mean([self.pred[k][v] == y[v] for v in V])) for k in self.pred}

    def meta(self):
        return {"classes": self.classes, "presets": self.presets, "n_vessels": len(self.ves), "ids": [int(v) for v in self.ves],
                "acc": {"①": self.acc["final"], "②": self.acc["gru_match"], "③": self.acc["conn"]}}

    def predict(self, v):
        if v not in self.days:
            raise KeyError(v)
        idx, y = self.days[v], self.y[v]
        models = [{"key": "①", "label": "① 대회 제출 모델", "probs": self.p_final[v].round(4).tolist(),
                   "pred": int(self.p_final[v].argmax()), "ms": None}]
        for m, label in NETS:
            t = time.perf_counter()
            p = self._agg(self._day_probs(m, idx))
            models.append({"key": label[0], "label": label, "probs": p.round(4).tolist(), "pred": int(p.argmax()),
                           "ms": round(1000 * (time.perf_counter() - t), 1)})
        for mm in models:
            mm["correct"] = mm["pred"] == y
        a, b = np.searchsorted(self.rec_sorted, idx), np.searchsorted(self.rec_sorted, idx, side="right")
        recs = np.concatenate([self.rec_order[i:j] for i, j in zip(a, b)]) if len(idx) else np.array([], int)
        day_pos = {int(d): i for i, d in enumerate(idx)}
        X = self.task.X
        pts = [[round(float(X[r, self.f_lon]), 5), round(float(X[r, self.f_lat]), 5), day_pos[int(self.task.rec_day[r])],
                int(self.task.rec_hour[r])] for r in recs if np.isfinite(X[r, self.f_lon]) and np.isfinite(X[r, self.f_lat])]
        grid = np.zeros((len(idx), 24), int)
        for r in recs:
            grid[day_pos[int(self.task.rec_day[r])], int(self.task.rec_hour[r])] = 1
        notes = []
        k_coast = self.classes.index("연안복합")
        c, g = models[2], models[1]
        if not c["correct"] and c["pred"] == k_coast and y != k_coast:
            notes.append("③ 커넥톰이 소수 업종 선박을 연안복합으로 예측했습니다. 오류 분석에서 찾은 '다수 업종 쏠림' 사례입니다.")
        if not any(mm["correct"] for mm in models):
            notes.append("세 모델이 모두 틀린 선박입니다.")
        if c["correct"] and not g["correct"]:
            notes.append(f"③ 커넥톰은 맞히고 ② GRU는 틀린 선박입니다. 시연 선박 중 이런 선박은 {self.presets[2]['count']}척, 반대는 {self.presets[1]['count']}척입니다.")
        if self.nrec[v] <= 2:
            notes.append(f"전체 기록이 {self.nrec[v]}건뿐인 짧은 항적입니다. 이런 선박에서는 모델 사이 정확도 차이가 작습니다.")
        return {"id": v, "truth": y, "truth_name": self.classes[y], "n_rec_total": self.nrec[v], "n_days": len(idx),
                "dates": [str(self.day_date[d]) for d in idx], "models": models, "points": pts, "grid": grid.tolist(), "notes": notes}


PAGE = (HERE / "page.html")


def make_handler(demo):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/api/meta":
                    self._send(200, json.dumps(demo.meta(), ensure_ascii=False), "application/json; charset=utf-8")
                elif u.path == "/api/predict":
                    v = int(parse_qs(u.query).get("v", ["-1"])[0])
                    self._send(200, json.dumps(demo.predict(v), ensure_ascii=False), "application/json; charset=utf-8")
                else:
                    self._send(404, "not found", "text/plain; charset=utf-8")
            except (KeyError, ValueError):
                self._send(404, json.dumps({"error": "fold 0 시연 선박 목록에 없는 ID입니다."}, ensure_ascii=False), "application/json; charset=utf-8")

        def log_message(self, *a):
            pass
    return H


def cli(demo, arg):
    if arg == "사례":
        for p in demo.presets:
            print(f"{p['label']} ({p['count']}척): " + ", ".join(f"{x['id']}({x['truth']})" for x in p["vessels"]))
        return
    r = demo.predict(int(arg))
    print(f"선박 {r['id']}  정답 {r['truth_name']}  전체 기록 {r['n_rec_total']}건, 시연 입력 {r['n_days']}일")
    for m in r["models"]:
        probs = "  ".join(f"{c} {p:.2f}" for c, p in zip(demo.classes, m["probs"]))
        t = f"{m['ms']:.0f}ms" if m["ms"] is not None else "미리 계산"
        print(f"  {m['label']:<18} → {demo.classes[m['pred']]:<8} {'맞음' if m['correct'] else '틀림'}  [{probs}]  {t}")
    for n in r["notes"]:
        print("  * " + n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--cli", default=None, help="'사례' 또는 선박 ID. 주면 서버를 띄우지 않고 터미널에 출력")
    a = ap.parse_args()
    demo = Demo()
    if a.cli:
        cli(demo, a.cli)
        return
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(demo))
    print(f"시연 화면: http://{a.host}:{a.port}  (끝내려면 Ctrl+C)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
