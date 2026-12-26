"""판정 기준 확정용 재계산(이슈 #31, WBS 6.2). 연구 전용: 엔진과 ledger는 읽지도 바꾸지도 않는 사본으로 돈다.

결과를 보기 전에 정한 것(2026-12-26):
- 유니버스는 상장폐지 포함, 2016-01-04~2026-12-21, 엔진은 main의 지금 엔진. compare.py bt와 같은 절차.
- 비용 = 세금 0.20% + 수수료 0.03% + 편도 슬리피지 x 2. 슬리피지는 0.11, 0.2, 0.3, 0.5%. A와 C 모두.
- '백테스트와 크게 어긋남' = 모의 3개월의 거래당 평균이 과거 3개월 창(63거래일, 겹치지 않음, 포트폴리오가 산 거래의 청산분)의
  5~95% 밖. 창 안의 청산이 10건 미만이면 그 창은 뺀다.
- (첫 결과를 본 뒤 더함) 위 창은 이긴 거래가 아직 안 끝나 늘 손실로 보인다. 그래서 모의와 똑같이 빈 계좌로 시작해, 창 안에 산 거래를
  모두(청산은 실현, 보유는 창 끝 종가로 평가) 넣은 평균과 평가액 변화도 잰다. 창은 21거래일마다 시작해 서로 겹친다(fresh).
- 표준오차는 진입 월로 묶어서도 잰다(같은 달 거래는 함께 움직인다).
"""
import json
import sys
from pathlib import Path

engine, cache, out = sys.argv[1:4]
sys.path.insert(0, engine)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from minervini import config as K  # noqa: E402
from minervini.daily import build_panel  # noqa: E402
from minervini.indicators import compute  # noqa: E402
from minervini.portfolio import max_drawdown, nav_series, replay  # noqa: E402
from minervini.trades import arrays, candidates_a, candidates_c  # noqa: E402
from minervini.universe import common_stocks  # noqa: E402

END = "2026-12-21"
PER = {"2016~2026": ("2016-01-01", END), "2016~2021": ("2016-01-01", "2021-12-31"), "2022~2026": ("2022-01-01", END)}
SLIP = [0.0011, 0.002, 0.003, 0.005]
D = pd.read_pickle(Path(cache) / "bt.pkl")
delisted = set(common_stocks(D["delisted"])["Code"])
uni = set(common_stocks(D["listed"])["Code"]) | delisted
p = build_panel(D["long"][D["long"]["code"].isin(uni)])
f = compute(p)
a = arrays(p, f)
dates, codes = list(p.dates), list(p.codes)
ix = {c: k for k, c in enumerate(codes)}
close = f.close.values
s0 = next(i for i, d in enumerate(dates) if d >= "2016-01-01")
cands = {"A": candidates_a(p, f, a, s0), "C": candidates_c(p, f, a)}
traded = (p.volume.values > 0) & ~np.isnan(close)
for cl in cands.values():
    for t in cl:
        if t.status == "open" and t.code in delisted:
            q = int(np.where(traded[:, ix[t.code]])[0][-1])
            if q < len(dates) - 1:
                q = max(q, t.entry_idx)
                t.status, t.exit_idx, t.exit_px, t.reason = "closed", q, float(close[q, ix[t.code]]), "delist"


def stat(ts):
    r = np.array([t.ret for t in ts])
    m = pd.Series([dates[t.entry_idx][:7] for t in ts])
    e = pd.Series(r - r.mean()).groupby(m).sum()
    g = len(e)
    return {"n": len(r), "mean": r.mean(), "sd": r.std(ddof=1), "se": r.std(ddof=1) / len(r) ** .5, "months": g,
            "se_month": float((e ** 2).sum() ** .5 / len(r) * (g / (g - 1)) ** .5), "win": float((r > 0).mean())}


res = {"n_codes": len(codes), "window": [dates[s0], dates[-1]], "days": len(dates) - s0,
       "gate_open_days": int(f.gate_open.iloc[s0:].sum()), "acc": {}}
for acc, cl in cands.items():
    cl = [t for t in cl if t.entry_idx >= s0]
    o = res["acc"][acc] = {}
    for sl in SLIP:
        K.COST = round(0.0023 + 2 * sl, 6)
        for name, (lo, hi) in PER.items():
            s = next(i for i, d in enumerate(dates) if d >= lo)
            e = max(i for i, d in enumerate(dates) if d <= hi)
            ts = [t for t in cl if s <= t.entry_idx <= e and t.status == "closed"]
            rp = replay([t for t in cl if t.entry_idx <= e], s)
            nav = [x["nav"] for x in nav_series(rp, close, ix, s, e + 1)]
            o[f"{sl * 100:g}|{name}"] = {"all": stat(ts), "gate": stat([t for t in ts if t.gate]), "entries": len(rp.positions),
                                        "cagr": float((nav[-1] / K.CAPITAL) ** (252 / (e + 1 - s)) - 1), "mdd": float(max_drawdown(nav))}
    K.COST = 0.0045
    rp = replay(cl, s0)
    done = [x.trade for x in rp.positions if x.trade.status == "closed"]
    w = []
    for b in range(s0, len(dates) - 62, 63):
        # 모의와 같은 눈: 창 안에 들어가서 창 안에 끝난 거래만
        r = [t.ret for t in done if b <= t.entry_idx and t.exit_idx < b + 63]
        w.append([dates[b], len(r), float(np.mean(r)) if r else None, sum(b <= x.trade.entry_idx < b + 63 for x in rp.positions)])
    big = [x[2] for x in w if x[1] >= 10]
    o["windows"] = w
    o["band"] = {"windows": len(w), "used": len(big), "q": [float(x) for x in np.quantile(big, [.05, .25, .5, .75, .95])] if big else None,
                 "closed_n_q": [float(x) for x in np.quantile([x[1] for x in w], [.05, .25, .5, .75, .95])],
                 "zero_entry_windows": sum(x[3] == 0 for x in w)}
    fr = []
    for b in range(s0, len(dates) - 62, 21):
        e = b + 62
        rq = replay([t for t in cl if b <= t.entry_idx <= e], b)
        v, c = [], []
        for x in rq.positions:
            t = x.trade
            if t.status == "closed" and t.exit_idx <= e:
                c.append(t.ret)
                v.append(t.ret)
            else:
                px = close[: e + 1, ix[t.code]]
                px = px[~np.isnan(px)][-1]
                v.append(t.mark(px, e))
        nav = [x["nav"] for x in nav_series(rq, close, ix, b, e + 1)]
        fr.append([dates[b], len(v), len(c), float(np.mean(v)) if v else None, float(np.mean(c)) if c else None,
                   nav[-1] / K.CAPITAL - 1, float(max_drawdown(nav))])
    Q = [.05, .25, .5, .75, .95]
    g = [x for x in fr if x[1] >= 10]
    gc = [x for x in fr if x[2] >= 10]
    qt = lambda v: [float(x) for x in np.quantile(v, Q)]
    o["fresh"] = {"windows": len(fr), "entries10": len(g), "closed10": len(gc), "entries_q": qt([x[1] for x in fr]), "closed_q": qt([x[2] for x in fr]),
                  "all_mean_q": qt([x[3] for x in g]), "closed_mean_q": qt([x[4] for x in gc]), "closed_mean_positive": sum(x[4] > 0 for x in gc),
                  "nav_q": qt([x[5] for x in g]), "mdd_q": qt([x[6] for x in g]), "closed_under30": sum(x[2] < 30 for x in fr), "no_entry": sum(x[1] == 0 for x in fr)}
    o["fresh_windows"] = fr
    hold = lambda ts: float(np.median([t.exit_idx - t.entry_idx for t in ts]))
    o["hold_median"] = {"win": hold([t for t in done if t.ret > 0]), "loss": hold([t for t in done if t.ret <= 0])}
    st = [t.ret for t in done if t.reason in ("stop", "entry_day_stop")]
    o["stop"] = {"n": len(st), "mean": float(np.mean(st)), "q": [float(x) for x in np.quantile(st, [.01, .05, .5, .95])]}
    o["taken_sd"] = float(np.std([t.ret for t in done], ddof=1))
    o["taken_mean"] = float(np.mean([t.ret for t in done]))
    o["taken_n"] = len(done)
    old = json.loads((Path(__file__).parent / "results.json").read_text())["bt"]
    o["same_as_pr33"] = {n: {k: [old[f"with_delisted|all|{acc}|{n}"][k], v] for k, v in
                             {"n": o[f"0.11|{n}"]["all"]["n"], "mean": o[f"0.11|{n}"]["all"]["mean"], "gate_mean": o[f"0.11|{n}"]["gate"]["mean"],
                              "entries": o[f"0.11|{n}"]["entries"], "cagr": o[f"0.11|{n}"]["cagr"], "mdd": o[f"0.11|{n}"]["mdd"]}.items()} for n in PER}
# A와 C 차이: 진입 월별 평균의 짝 비교(게이트 열린 날)
mm = {}
for acc, cl in cands.items():
    x = [(dates[t.entry_idx][:7], t.ret) for t in cl if t.entry_idx >= s0 and t.status == "closed" and t.gate]
    mm[acc] = pd.DataFrame(x, columns=["m", "r"]).groupby("m").r.mean()
d = (mm["A"] - mm["C"]).dropna()
res["a_minus_c_month"] = {"months": len(d), "mean": float(d.mean()), "se": float(d.std(ddof=1) / len(d) ** .5)}
Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
