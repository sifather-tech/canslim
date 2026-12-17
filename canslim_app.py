"""
KRX CAN SLIM 검색기 v2
(Pine 지표 'KRX CAN SLIM & 성장주 듀얼 판별기 v7' 채점 로직 이식)

실행:  run_canslim.bat 더블클릭  (또는 python -m streamlit run canslim_app.py)
설치:  python -m pip install streamlit pandas numpy requests finance-datareader

흐름
  1) 왼쪽 '채점 실행' → 조건에 맞는 종목의 일봉을 받아 채점 (첫 실행 수 분, 같은 날은 캐시)
  2) 이후 스타일·등급·타점·체급·시장·검색을 바꾸면 다시 받지 않고 바로 반영
"""
import datetime as dt
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

TV_URL = "https://scanner.tradingview.com/korea/scan"
NAVER_URL = "https://fchart.stock.naver.com/sise.nhn"
HEADERS = {"User-Agent": "Mozilla/5.0"}
ITEM_RE = re.compile(r'data="([^"]+)"')
BARS = 600
TIMEOUT = 5
CACHE_DIR = Path(__file__).resolve().parent / "cache"

BASE_COLS = ["name", "description", "close", "market_cap_basic", "typespecs",
             "average_volume_30d_calc", "return_on_equity", "return_on_equity_fq"]
CANDS = {
    "eps_q":      ["earnings_per_share_diluted_fq", "earnings_per_share_basic_fq", "earnings_per_share_fq"],
    "eps_q_yoy":  ["earnings_per_share_diluted_yoy_growth_fq", "earnings_per_share_basic_yoy_growth_fq"],
    "eps_y":      ["earnings_per_share_diluted_fy", "earnings_per_share_basic_fy", "earnings_per_share_fy"],
    "eps_y_yoy":  ["earnings_per_share_diluted_yoy_growth_fy", "earnings_per_share_diluted_yoy_growth_ttm"],
    "rev_q_yoy":  ["total_revenue_yoy_growth_fq", "revenue_yoy_growth_fq"],
    "rev_y_yoy":  ["total_revenue_yoy_growth_fy", "total_revenue_yoy_growth_ttm"],
    "opm_q":      ["operating_margin_fq", "oper_margin_fq"],
    "opm_y":      ["operating_margin_fy", "operating_margin", "operating_margin_ttm"],
    "roe_y":      ["return_on_equity_fy", "return_on_equity"],
}
CAND_LABEL = {
    "eps_q": "분기 EPS", "eps_q_yoy": "분기 EPS 전년동기 증가율", "eps_y": "연간 EPS",
    "eps_y_yoy": "연간 EPS 증가율", "rev_q_yoy": "분기 매출 증가율", "rev_y_yoy": "연간 매출 증가율",
    "opm_q": "분기 영업이익률", "opm_y": "연간 영업이익률", "roe_y": "연간 ROE",
}
GRADES = ["S", "A", "B", "C", "D"]
GRADE_INFO = {  # 하한, 상한표시, 설명, 색
    "S": (85, "85점 이상", "주도주", "#7b1fa2"),
    "A": (70, "70 ~ 84점", "강력 매수 후보", "#1e88e5"),
    "B": (55, "55 ~ 69점", "관심 및 돌파 대기", "#43a047"),
    "C": (40, "40 ~ 54점", "중립 / 관망", "#fb8c00"),
    "D": (0, "40점 미만", "매수 보류 (약세)", "#e53935"),
}
TIMINGS = ["★ 정밀 돌파 타점!", "VCP 응축 (돌파임박)", "눌림목 지지 확인중", "관망 / 대기", "단기 과열 (추격주의)"]
TIERS = ["라지캡", "미들캡", "스몰캡"]
TIER_RULE = {"KOSPI": (10_000, 3_000), "KOSDAQ": (5_000, 1_500)}   # 억원: 라지 이상, 미들 이상

st.set_page_config(page_title="KRX CAN SLIM 검색기", page_icon="🏆", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.gcard {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:12px 16px; height:100%;}
.gcard .top {display:flex; justify-content:space-between; font-size:.85rem; opacity:.75;}
.gcard .g {font-weight:700; font-size:1rem;}
.gcard .n {font-size:1.9rem; font-weight:700; margin:2px 0;}
.gcard .p {font-size:.85rem; opacity:.6; margin-left:4px;}
.gcard .bot {display:flex; justify-content:space-between; font-size:.8rem; opacity:.75;}
.gcard.off {opacity:.45;}
.info {font-size:.9rem; opacity:.85;}
</style>
""", unsafe_allow_html=True)


# ───────────────────────── 위젯 호환 (구버전 Streamlit 대비) ─────────────────────────
def seg(label, options, default, key, fmt=str, container=st, label_visibility="visible"):
    """한 개 선택 버튼 묶음."""
    if hasattr(container, "segmented_control"):
        v = container.segmented_control(label, options, default=default, key=key,
                                        format_func=fmt, label_visibility=label_visibility)
        return v if v is not None else default
    return container.radio(label, options, index=options.index(default), key=key,
                           format_func=fmt, horizontal=True, label_visibility=label_visibility)


def pills(label, options, default, key, fmt=str, container=st, label_visibility="visible"):
    """여러 개 선택 버튼 묶음."""
    if hasattr(container, "pills"):
        v = container.pills(label, options, selection_mode="multi", default=default, key=key,
                            format_func=fmt, label_visibility=label_visibility)
        return list(v or [])
    return container.multiselect(label, options, default=default, key=key, format_func=fmt,
                                 label_visibility=label_visibility)


# ───────────────────────── TradingView ─────────────────────────
def tv_post(cols, n=6000):
    body = {
        "markets": ["korea"],
        "symbols": {"query": {"types": []}, "tickers": []},
        "options": {"lang": "ko"},
        "filter": [{"left": "type", "operation": "equal", "right": "stock"}],
        "columns": cols,
        "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
        "range": [0, n],
    }
    return requests.post(TV_URL, json=body, headers=HEADERS, timeout=20)


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_fields() -> dict:
    out = {}
    for key, names in CANDS.items():
        out[key] = None
        for f in names:
            try:
                r = tv_post(["name", f], n=1)
                if r.status_code == 200 and r.json().get("data"):
                    out[key] = f
                    break
            except Exception:
                pass
    return out


@st.cache_data(ttl=600, show_spinner=False)
def load_tv(fields: dict) -> pd.DataFrame:
    extra = sorted({f for f in fields.values() if f})
    cols = BASE_COLS + [f for f in extra if f not in BASE_COLS]
    r = tv_post(cols)
    r.raise_for_status()
    df = pd.DataFrame([row["d"] for row in r.json().get("data", [])], columns=cols)
    out = pd.DataFrame({
        "코드": df["name"].astype(str).str.zfill(6),
        "종목명": df["description"].astype(str).str.replace("보통주", "").str.strip(),
        "시총_억": pd.to_numeric(df["market_cap_basic"], errors="coerce") / 1e8,
        "평균거래량": pd.to_numeric(df["average_volume_30d_calc"], errors="coerce"),
        "우선주": df["typespecs"].apply(lambda t: isinstance(t, list) and "preferred" in t)
                  | df["description"].astype(str).str.contains("우선주"),
    })
    for key, f in fields.items():
        out[key] = pd.to_numeric(df[f], errors="coerce") if f else np.nan
    if fields.get("roe_y") is None:
        out["roe_y"] = pd.to_numeric(df["return_on_equity"], errors="coerce")
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def load_kosdaq_codes():
    try:
        import FinanceDataReader as fdr
        return set(fdr.StockListing("KOSDAQ")["Code"].astype(str).str.zfill(6))
    except Exception:
        return None


# ───────────────────────── 네이버 일봉 ─────────────────────────
def fetch_ohlcv(symbol: str):
    cache_file = CACHE_DIR / dt.date.today().strftime("%Y%m%d") / f"{symbol}_{BARS}.pkl"
    if cache_file.exists():
        try:
            return pd.read_pickle(cache_file)
        except Exception:
            pass
    params = {"symbol": symbol, "timeframe": "day", "count": BARS, "requestType": 0}
    for _ in range(2):
        try:
            r = requests.get(NAVER_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            rows = [x.split("|") for x in ITEM_RE.findall(r.text)]
            if not rows:
                return None
            df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date").apply(pd.to_numeric, errors="coerce").dropna()
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                df.to_pickle(cache_file)
            except Exception:
                pass
            return df
        except Exception:
            continue
    return None


def rma(x: np.ndarray, n: int) -> float:
    """Pine ta.rma: 첫 값은 n개 단순평균, 이후 alpha=1/n."""
    if len(x) < n:
        return np.nan
    v = x[:n].mean()
    for t in x[n:]:
        v = (v * (n - 1) + t) / n
    return float(v)


def sma_at(s: pd.Series, n: int, back: int = 0) -> float:
    end = len(s) - back
    if end < n:
        return np.nan
    return float(s.iloc[end - n:end].mean())


def close_ago(s: pd.Series, k: int) -> float:
    return float(s.iloc[-1 - k]) if len(s) > k else np.nan


def corr60(a: pd.Series, b: pd.Series) -> float:
    j = pd.concat([a, b], axis=1, join="inner").dropna().tail(60)
    if len(j) < 60:
        return np.nan
    return float(j.iloc[:, 0].corr(j.iloc[:, 1]))


def price_metrics(code: str, kp_ret: pd.Series, kd_ret: pd.Series):
    try:
        df = fetch_ohlcv(code)
        if df is None:
            return None, True
        df = df[(df["Close"] > 0) & (df["High"] > 0)]
        if len(df) < 60:
            return None, False
        c, o, h, l, v = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        tr.iloc[0] = h.iloc[0] - l.iloc[0]
        last20 = df.tail(20)
        up20 = float(last20.loc[last20["Close"] > last20["Open"], "Volume"].sum())
        dn20 = float(last20.loc[last20["Close"] < last20["Open"], "Volume"].sum())
        ret = c / prev_c - 1
        return {
            "코드": code,
            "close": float(c.iloc[-1]), "open": float(o.iloc[-1]), "high": float(h.iloc[-1]),
            "prev_close": float(c.iloc[-2]),
            "vol": float(v.iloc[-1]), "vol_sma50": sma_at(v, 50), "vol_sma5_prev": sma_at(v, 5, back=1),
            "high252": float(h.tail(252).max()) if len(h) >= 252 else np.nan,
            "low252": float(l.tail(252).min()) if len(l) >= 252 else np.nan,
            "sma20": sma_at(c, 20), "sma50": sma_at(c, 50), "sma150": sma_at(c, 150),
            "sma200": sma_at(c, 200), "sma200_20": sma_at(c, 200, back=20),
            "c63": close_ago(c, 63), "c126": close_ago(c, 126), "c189": close_ago(c, 189),
            "c252": close_ago(c, 252),
            "atr10": rma(tr.to_numpy(), 10), "atr50": rma(tr.to_numpy(), 50),
            "updown": up20 / dn20 if dn20 > 0 else 1.0,
            "corr_kp": corr60(ret, kp_ret), "corr_kd": corr60(ret, kd_ret),
        }, False
    except Exception:
        return None, True


def index_info(symbol: str):
    df = fetch_ohlcv(symbol)
    if df is None or len(df) < 60:
        return None
    c = df["Close"]
    return {"close": float(c.iloc[-1]), "sma50": sma_at(c, 50), "sma200": sma_at(c, 200),
            "c63": close_ago(c, 63), "c126": close_ago(c, 126), "c189": close_ago(c, 189),
            "c252": close_ago(c, 252), "ret": c / c.shift(1) - 1}


# ───────────────────────── 채점 (Pine 로직) ─────────────────────────
def nz(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def gt(a, b):
    return nz(a) and nz(b) and a > b


def m_score(idx):
    if not idx:
        return 5.0
    if gt(idx["close"], idx["sma50"]) and gt(idx["sma50"], idx["sma200"]):
        return 10.0
    if gt(idx["close"], idx["sma200"]):
        return 7.0
    if gt(idx["close"], idx["sma50"]):
        return 4.0
    return 1.0


def score_row(p, f, idx, growth, stock_type, inst):
    cap_won = f["시총_억"] * 1e8 if nz(f["시총_억"]) else 0
    mega = stock_type.startswith("초대형") or (stock_type.startswith("자동") and cap_won >= 1e13)

    # C (20)
    if growth:
        rq = f["rev_q_yoy"]
        if not nz(rq):
            C, ctag = 8.0, "C 데이터부족"
        else:
            C = 14.0 if rq >= 40 else 11.0 if rq >= 20 else 8.0 if rq >= 10 else 5.0 if rq > 0 else 1.0
            od = f["opm_q"] - f["opm_y"] if nz(f["opm_q"]) and nz(f["opm_y"]) else np.nan
            C += 4.0 if nz(od) and od >= 3.0 else 2.0 if nz(od) and od > 0 else 0.0
            C = min(20.0, C)
            ctag = f"매출 {rq:+.1f}%" + (" ▲이익률" if nz(od) and od > 0 else "")
    else:
        eq, cg, rq = f["eps_q"], f["eps_q_yoy"], f["rev_q_yoy"]
        hi, mid = (30.0, 15.0) if mega else (50.0, 25.0)
        if not nz(eq) or not nz(cg):
            C, ctag = 6.0, "C 데이터부족"
        elif eq <= 0:
            C, ctag = (4.0, "적자축소") if cg > 0 else (0.0, "분기적자")
        else:
            C = 16.0 if cg >= hi else 13.0 if cg >= mid else 9.0 if cg >= 5 else 5.0 if cg > 0 else 0.0
            C = min(20.0, C + (2.0 if nz(rq) and rq >= 10 else 0.0))
            ctag = f"EPS {cg:+.1f}%"

    # A (20)
    roe, eyy = f["roe_y"], f["eps_y_yoy"]
    if growth:
        ry = f["rev_y_yoy"]
        if not nz(ry):
            A, atag = 8.0, "A 데이터부족"
        else:
            A = 14.0 if ry >= 30 else 11.0 if ry >= 15 else 7.0 if ry > 0 else 2.0
            A += 6.0 if nz(roe) and roe >= 10 else 4.0 if nz(eyy) and eyy > 0 else 0.0
            A = min(20.0, A)
            atag = f"연매출 {ry:+.1f}%"
    else:
        target = 12.0 if mega else 17.0
        if (not nz(f["eps_y"]) and not nz(eyy)) or not nz(roe):
            A, atag = 6.0, "A 데이터부족"
        elif roe <= 0:
            A, atag = (2.0 if nz(eyy) and eyy > 0 else 0.0), f"ROE {roe:.1f}%"
        else:
            up2 = nz(eyy) and eyy > 0
            A = (20.0 if up2 and roe >= target else 16.0 if up2 and roe >= target - 3
                 else 12.0 if up2 and roe >= 8 else 9.0 if roe >= 10 else 5.0)
            atag = f"ROE {roe:.1f}%"

    # N (15)
    cl = p["close"]
    dist = (p["high252"] - cl) / p["high252"] * 100 if gt(p["high252"], 0) else 100.0
    bounce = (cl - p["low252"]) / p["low252"] * 100 if gt(p["low252"], 0) else 0.0
    trend_t = gt(cl, p["sma50"]) and gt(p["sma50"], p["sma150"]) and gt(p["sma150"], p["sma200"]) \
        and gt(p["sma200"], p["sma200_20"])
    mid_up = gt(cl, p["sma20"]) and gt(p["sma20"], p["sma50"]) and gt(cl, p["sma150"])
    vcp = nz(p["atr10"]) and nz(p["atr50"]) and p["atr10"] < p["atr50"] * 0.85
    if growth:
        N = 7.0 if mid_up else (4.0 if gt(cl, p["sma50"]) else 1.0)
        N += 4.0 if dist <= 15 else 3.0 if bounce >= 35 else 0.0
        N += (2.0 if vcp else 0.0) + (2.0 if trend_t else 0.0)
        ntag = ("추세돌파" if mid_up else f"고점-{dist:.0f}%") + (" [VCP]" if vcp else "")
    else:
        N = 9.0 if dist <= 5 else 7.0 if dist <= 12 else 4.0 if dist <= 22 else 1.0
        N += (4.0 if trend_t else 0.0) + (2.0 if vcp else 0.0)
        ntag = f"고점-{dist:.1f}%" + (" [VCP]" if vcp else " [정배열]" if trend_t else "")
    N = min(15.0, N)

    # S (15)
    vr = p["vol"] / p["vol_sma50"] * 100 if gt(p["vol_sma50"], 0) else 100.0
    chg = (cl - p["prev_close"]) / p["prev_close"] * 100 if p["prev_close"] > 0 else 0.0
    dry = nz(p["vol_sma5_prev"]) and gt(p["vol_sma50"], 0) and p["vol_sma5_prev"] < p["vol_sma50"] * 0.75
    limit_up = chg >= 29.0 and cl == p["high"]
    above20 = not gt(p["sma20"], cl)
    if limit_up:
        S = 14.0
    elif vr >= 150 and cl > p["open"]:
        S = 15.0 if dry else 13.0
    elif growth and p["updown"] >= 1.5 and above20:
        S = 12.0
    elif vr >= 120 and cl >= p["open"]:
        S = 10.0
    elif dry and abs(chg) <= 3.5 and above20:
        S = 8.0
    elif vr >= 85:
        S = 5.0
    else:
        S = 2.0
    stag = f"{vr:.0f}%" + (" [상한]" if limit_up else " [매집]" if growth and p["updown"] >= 1.5
                           else " (건조)" if dry else "")

    # L (20)
    def r(now, past):
        return now / past - 1 if nz(past) and past > 0 else 0.0
    w = (0.5, 0.25, 0.15, 0.1) if growth else (0.4, 0.2, 0.2, 0.2)
    ks = ["c63", "c126", "c189", "c252"]
    stk = sum(wi * r(cl, p[k]) for wi, k in zip(w, ks))
    ix = sum(wi * r(idx["close"], idx[k]) for wi, k in zip(w, ks)) if idx else 0.0
    excess = (stk - ix) * 100
    rs_hi, rs_mid = (20.0, 8.0) if mega else (35.0, 15.0)
    L = 20.0 if excess >= rs_hi else 16.0 if excess >= rs_mid else 12.0 if excess >= 0 else 7.0 if excess >= -8 else 2.0

    # M (10)
    M = m_score(idx)

    total = max(0.0, min(100.0, C + A + N + S + L + M + inst))
    ext50 = (cl - p["sma50"]) / p["sma50"] * 100 if gt(p["sma50"], 0) else 0.0
    valid_trend = mid_up if growth else trend_t
    valid_dist = dist <= 20.0 if growth else dist <= 7.0
    pivot = total >= 65 and valid_trend and valid_dist and (vr >= 140 or limit_up) \
        and cl > p["open"] and ext50 <= 25.0
    if ext50 > 28.0:
        timing = TIMINGS[4]
    elif pivot:
        timing = TIMINGS[0]
    elif total >= 65 and vcp:
        timing = TIMINGS[1]
    elif total >= 60 and valid_trend:
        timing = TIMINGS[2]
    else:
        timing = TIMINGS[3]
    grade = next(g for g in GRADES if total >= GRADE_INFO[g][0])

    return {
        "등급": grade, "총점": int(round(total)), "평점": round(total / 100 * 5, 2), "타점 진단": timing,
        "C": int(C), "A": int(A), "N": int(N), "S": int(S), "L": int(L), "M": int(M),
        "RS(%p)": round(excess, 1), "50선 이격(%)": round(ext50, 1),
        "핵심 요약": f"{ctag} · {atag} · {ntag} · 거래량 {stag}",
    }


def tier_of(market, cap):
    large, mid = TIER_RULE[market]
    return "라지캡" if cap >= large else "미들캡" if cap >= mid else "스몰캡"


def is_kosdaq(code, cap, p, market_mode, kosdaq_set):
    if market_mode.startswith("KOSDAQ"):
        return True
    if market_mode.startswith("KOSPI"):
        return False
    if kosdaq_set is not None:
        return code in kosdaq_set
    if code[:2] in ("00", "01") or (nz(cap) and cap >= 30_000):
        return False
    if nz(p["corr_kd"]) and nz(p["corr_kp"]):
        return p["corr_kd"] > p["corr_kp"]
    return True


# ───────────────────────── 데이터 수집 ─────────────────────────
def fetch_prices(codes, kp_ret, kd_ret, workers, area):
    px = st.session_state["cs_px"]
    failed = []
    if not codes:
        return failed
    bar = area.progress(0.0, text=f"일봉 받는 중... 0/{len(codes)}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(price_metrics, c, kp_ret, kd_ret): c for c in codes}
        for i, fu in enumerate(as_completed(futs), 1):
            m, fail = fu.result()
            if m is not None:
                px[m["코드"]] = m
            elif fail:
                failed.append(futs[fu])
            if i % 10 == 0 or i == len(codes):
                bar.progress(i / len(codes), text=f"일봉 받는 중... {i}/{len(codes)}  (실패 {len(failed)})")
    bar.empty()
    return failed


today = dt.date.today().isoformat()
if st.session_state.get("cs_day") != today:
    st.session_state.update(cs_day=today, cs_px={}, cs_ready=False)

# ───────────────────────── 사이드바 ─────────────────────────
sb = st.sidebar
sb.markdown("### 🏆 KRX CAN SLIM 검색기")
run = sb.button("▶ 채점 실행", type="primary", use_container_width=True)

sb.markdown(f"**채점 모델 설정** <span style='float:right;opacity:.6'>캐시 {len(st.session_state['cs_px']):,}종목</span>",
            unsafe_allow_html=True)
style = seg("분석 스타일", ["성장주 / 턴어라운드", "정통 CAN SLIM"], "성장주 / 턴어라운드", "style", container=sb)
growth = style.startswith("성장주")
stock_type = sb.selectbox("종목 체급 기준", ["자동 (시총 10조 기준)", "초대형주/우량주 기준", "중소형 주도주 기준"])
market_mode = sb.selectbox("비교 시장 지수", ["자동 감지", "KOSPI 강제", "KOSDAQ 강제"],
                           help="자동: 코스닥 상장 여부(FinanceDataReader), 없으면 Pine과 같은 상관계수 판별")
inst = sb.slider("수급(I) 가산점", -5, 10, 0, help="Pine 지표의 수동 가산점. 모든 종목에 똑같이 더해짐.")

sb.divider()
sb.markdown("**조회 조건** (채점 실행 시 적용)")
min_cap = seg("시총 최소", [300, 1000, 3000, 10000], 1000, "mincap",
              fmt=lambda v: f"{v:,}억" if v < 10000 else "1조", container=sb)
min_vol = sb.number_input("30일 평균거래량 이상(주)", value=50_000, step=10_000)
exclude_misc = sb.checkbox("우선주·스팩 제외", value=True)
workers = sb.slider("동시 조회 수", 2, 12, 6, help="조회 실패가 많으면 낮추세요.")
sb.caption("체급 기준 — KOSPI: 라지 1조↑ · 미들 3천억↑ · 스몰 3천억↓  /  "
           "KOSDAQ: 라지 5천억↑ · 미들 1.5천억↑ · 스몰 1.5천억↓")

# ───────────────────────── 채점 실행 ─────────────────────────
status = st.empty()
if run:
    try:
        with st.spinner("TradingView 필드 확인 · 전 종목 · 지수 불러오는 중..."):
            fields = resolve_fields()
            tv = load_tv(fields)
            kp, kd = index_info("KOSPI"), index_info("KOSDAQ")
            kosdaq_set = load_kosdaq_codes()
        uni = tv[(tv["시총_억"] >= min_cap) & (tv["평균거래량"].isna() | (tv["평균거래량"] >= min_vol))]
        if exclude_misc:
            uni = uni[~uni["우선주"] & (uni["코드"].str[-1] == "0") & ~uni["종목명"].str.contains("스팩")]
        empty = pd.Series(dtype=float)
        todo = [c for c in uni["코드"] if c not in st.session_state["cs_px"]]
        failed = fetch_prices(todo, kp["ret"] if kp else empty, kd["ret"] if kd else empty, workers, status)
        st.session_state.update(cs_ready=True, cs_uni=uni, cs_fields=fields, cs_kp=kp, cs_kd=kd,
                                cs_kosdaq=kosdaq_set, cs_failed=failed,
                                cs_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    except requests.RequestException as e:
        st.error(f"TradingView 접속 실패: {e}")
    except Exception as e:
        st.error(f"오류가 발생했습니다: {type(e).__name__}: {e}")

ss = st.session_state
tab1, tab2, tab3 = st.tabs(["📋 종목 스크리너", "📐 채점 기준", "🩺 데이터 진단"])

# ───────────────────────── 탭1: 스크리너 ─────────────────────────
def render_screener():
    if not ss.get("cs_ready"):
        st.info("왼쪽 **▶ 채점 실행**을 누르면 조건에 맞는 종목을 채점합니다. "
                "첫 실행은 종목 수에 따라 수 분 걸리고, 같은 날 다시 누르면 받아둔 일봉을 씁니다.")
    else:
        kp, kd = ss["cs_kp"], ss["cs_kd"]
        if ss.get("cs_failed"):
            c1, c2 = st.columns([8, 2])
            c1.warning(f"일봉 조회 실패 {len(ss['cs_failed'])}건은 제외됐습니다.")
            if c2.button("실패 종목 재시도", use_container_width=True):
                empty = pd.Series(dtype=float)
                ss["cs_failed"] = fetch_prices(ss["cs_failed"], kp["ret"] if kp else empty,
                                               kd["ret"] if kd else empty, workers, status)
                st.rerun()

        # 채점 (설정을 바꾸면 여기서 바로 다시 계산)
        rows = []
        for f in ss["cs_uni"].to_dict("records"):
            p = ss["cs_px"].get(f["코드"])
            if p is None:
                continue
            kdq = is_kosdaq(f["코드"], f["시총_억"], p, market_mode, ss["cs_kosdaq"])
            mkt = "KOSDAQ" if kdq else "KOSPI"
            sc = score_row(p, f, kd if kdq else kp, growth, stock_type, inst)
            rows.append({"코드": f["코드"], "종목명": f["종목명"], "시장": mkt,
                         "체급": tier_of(mkt, f["시총_억"]), "현재가": p["close"],
                         "시총(억)": f["시총_억"], **sc})
        allrows = pd.DataFrame(rows)
        if allrows.empty:
            st.warning("채점된 종목이 없습니다. 조회 조건을 넓혀 다시 채점해 보세요.")
            return

        idx_txt = []
        for name, ix in (("KOSPI", kp), ("KOSDAQ", kd)):
            idx_txt.append(f"{name} {ix['close']:,.2f} (M {int(m_score(ix))})" if ix else f"{name} 조회 실패")
        st.markdown(f"<div class='info'><b>{'성장주' if growth else '실적주'} 모드</b> · 채점 {len(allrows):,}종목 · "
                    f"{' · '.join(idx_txt)}<span style='float:right'>기준 시각 {ss['cs_at']}</span></div>",
                    unsafe_allow_html=True)
        st.write("")

        # ── 필터 바 ──
        with st.container(border=True):
            f1, f2, f3 = st.columns([3, 3, 4])
            q = f1.text_input("검색", placeholder="🔍 종목명 또는 코드", label_visibility="collapsed")
            mk_cnt = allrows["시장"].value_counts()
            mkt_sel = seg("시장", ["전체", "KOSPI", "KOSDAQ"], "전체", "mkt",
                          fmt=lambda m: f"{m} {len(allrows) if m == '전체' else int(mk_cnt.get(m, 0))}",
                          container=f2, label_visibility="collapsed")
            base_t = allrows if mkt_sel == "전체" else allrows[allrows["시장"] == mkt_sel]
            tr_cnt = base_t["체급"].value_counts()
            tier_sel = pills("체급", TIERS, TIERS, "tier", fmt=lambda t: f"{t} {int(tr_cnt.get(t, 0))}",
                             container=f3, label_visibility="collapsed")

            g1, g2, g3 = st.columns([2, 7, 2])
            grade_sel = pills("등급", GRADES, ["S", "A"], "grade", container=g1)
            timing_sel = pills("타점", TIMINGS, TIMINGS, "timing", container=g2)
            min_score = g3.slider("최소 총점", 0, 100, 0)

        # 필터 적용 (등급 카드는 시장·체급·검색까지만 반영)
        view = base_t[base_t["체급"].isin(tier_sel)]
        if q.strip():
            qq = q.strip()
            view = view[view["종목명"].str.contains(qq, case=False, regex=False) | view["코드"].str.contains(qq)]

        # ── 등급 카드 ──
        gc = view["등급"].value_counts()
        cols = st.columns(5)
        for col, g in zip(cols, GRADES):
            lo, rng, desc, color = GRADE_INFO[g]
            n = int(gc.get(g, 0))
            pct = n / len(view) * 100 if len(view) else 0
            on = g in grade_sel
            col.markdown(
                f"<div class='gcard {'' if on else 'off'}'>"
                f"<div class='top'><span class='g' style='color:{color}'>{g} 등급</span><span>{rng}</span></div>"
                f"<div class='n'>{n}<span class='p'>{pct:.1f}%</span></div>"
                f"<div class='bot'><span>{desc}</span><span>{'표시중' if on else '제외'}</span></div></div>",
                unsafe_allow_html=True)
        st.write("")

        res = view[view["등급"].isin(grade_sel) & view["타점 진단"].isin(timing_sel) & (view["총점"] >= min_score)]
        res = res.sort_values(["총점", "RS(%p)"], ascending=False).reset_index(drop=True)
        res.insert(0, "순위", range(1, len(res) + 1))
        res["차트"] = "https://kr.tradingview.com/chart/?symbol=KRX%3A" + res["코드"]
        for col in ["현재가", "시총(억)"]:
            res[col] = res[col].round(0).astype("Int64")

        h1, h2 = st.columns([8, 2])
        h1.markdown(f"**{len(res):,}** / {len(allrows):,} 종목 표시")
        h2.download_button("⬇ CSV 저장", res.drop(columns=["차트"]).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"canslim_{dt.date.today():%Y%m%d}.csv", mime="text/csv",
                           use_container_width=True)

        order = ["순위", "등급", "총점", "평점", "타점 진단", "종목명", "코드", "시장", "체급", "현재가", "시총(억)",
                 "C", "A", "N", "S", "L", "M", "RS(%p)", "50선 이격(%)", "핵심 요약", "차트"]
        table = res[order]

        def color_sign(v):
            if not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
                return ""
            return "color:#16a34a" if v > 0 else "color:#dc2626" if v < 0 else ""

        def color_grade(v):
            return f"color:{GRADE_INFO[v][3]};font-weight:700" if v in GRADE_INFO else ""

        def color_timing(v):
            return {"★ 정밀 돌파 타점!": "color:#16a34a;font-weight:700",
                    "VCP 응축 (돌파임박)": "color:#f59e0b;font-weight:600",
                    "눌림목 지지 확인중": "color:#0ea5e9",
                    "단기 과열 (추격주의)": "color:#dc2626"}.get(v, "")

        sty = table.style
        smap = getattr(sty, "map", None) or sty.applymap
        sty = smap(color_sign, subset=["RS(%p)", "50선 이격(%)"])
        smap = getattr(sty, "map", None) or sty.applymap
        sty = smap(color_grade, subset=["등급"])
        smap = getattr(sty, "map", None) or sty.applymap
        sty = smap(color_timing, subset=["타점 진단"])

        cfg = st.column_config
        kw = dict(hide_index=True, height=min(640, 35 * (len(table) + 1) + 3), column_config={
            "순위": cfg.NumberColumn(width="small"),
            "총점": cfg.ProgressColumn("총점", min_value=0, max_value=100, format="%d"),
            "평점": cfg.NumberColumn("평점★", format="%.2f"),
            "현재가": cfg.NumberColumn(format="localized"),
            "시총(억)": cfg.NumberColumn(format="localized"),
            "C": cfg.NumberColumn("C/20"), "A": cfg.NumberColumn("A/20"), "N": cfg.NumberColumn("N/15"),
            "S": cfg.NumberColumn("S/15"), "L": cfg.NumberColumn("L/20"), "M": cfg.NumberColumn("M/10"),
            "RS(%p)": cfg.NumberColumn(format="%+.1f"),
            "50선 이격(%)": cfg.NumberColumn(format="%+.1f%%"),
            "핵심 요약": cfg.TextColumn("핵심 요약 (C·A·N·S)", width="large"),
            "차트": cfg.LinkColumn("차트", display_text="열기 ↗"),
        })
        try:
            st.dataframe(sty, width="stretch", **kw)
        except TypeError:
            st.dataframe(sty, use_container_width=True, **kw)

with tab1:
    render_screener()

# ───────────────────────── 탭2: 채점 기준 ─────────────────────────
with tab2:
    st.markdown(f"""
#### 총점 100점 = C 20 + A 20 + N 15 + S 15 + L 20 + M 10 (+ 수급 가산점 -5~+10)

| 등급 | 점수 | 의미 |
| --- | --- | --- |
| S | 85점 이상 | 주도주 |
| A | 70 ~ 84점 | 강력 매수 후보 |
| B | 55 ~ 69점 | 관심 및 돌파 대기 |
| C | 40 ~ 54점 | 중립 / 관망 |
| D | 40점 미만 | 매수 보류 (약세) |

| 항목 | 성장주 / 턴어라운드 모드 | 정통 CAN SLIM (실적주) 모드 |
| --- | --- | --- |
| **C** 분기 (20) | 분기 매출 증가율 40%↑ 14 · 20%↑ 11 · 10%↑ 8 · 플러스 5 · 그 외 1, 영업이익률 개선 +2~4 | 분기 EPS 증가율 50%↑ 16 · 25%↑ 13 · 5%↑ 9 (초대형주는 30%/15%), 매출 10%↑ +2, 적자 0~4 |
| **A** 연간 (20) | 연매출 증가율 30%↑ 14 · 15%↑ 11 · 플러스 7 · 그 외 2, ROE 10%↑ +6 또는 연간 EPS 증가 +4 | 연간 EPS 증가 + ROE 17%↑(초대형 12%↑) 20 · 기준-3%↑ 16 · 8%↑ 12 · ROE 10%↑ 9 |
| **N** 가격 (15) | 중기 추세(종가>20선>50선, 종가>150선) 7, 52주 고점 15% 이내 +4 또는 저점 대비 35%↑ +3, VCP +2, 정배열 +2 | 52주 고점 5% 이내 9 · 12% 7 · 22% 4, 정배열(50>150>200선, 200선 상승) +4, VCP +2 |
| **S** 거래량 (15) | 상한가 14 · 거래량 50일평균 150%↑ 양봉 13~15 · 매집(20일 양봉/음봉 거래량 1.5배↑) 12 · 120%↑ 10 · 거래 건조 8 · 85%↑ 5 | 같음 (매집 항목 제외) |
| **L** 상대강도 (20) | 3·6·9·12개월 수익률 가중(50/25/15/10%) − 지수: 35%p↑ 20 · 15%p↑ 16 · 0↑ 12 · -8↑ 7 (초대형주 20/8) | 가중치 40/20/20/20% |
| **M** 시장 (10) | 지수 > 50선 > 200선 10 · 지수 > 200선 7 · 지수 > 50선 4 · 그 외 1 | 같음 |

#### 타점 진단
- **★ 정밀 돌파 타점!**: 총점 65↑ + 추세 조건 + 고점 근접(성장 20%·실적 7% 이내) + 거래량 140%↑(또는 상한가) + 양봉 + 50선 이격 25% 이하
- **VCP 응축 (돌파임박)**: 총점 65↑ + 변동성 축소(ATR10 < ATR50×0.85)
- **눌림목 지지 확인중**: 총점 60↑ + 추세 조건 충족
- **단기 과열 (추격주의)**: 50선 대비 +28% 초과
- **관망 / 대기**: 그 외

#### 체급
- KOSPI: 라지캡 1조↑ · 미들캡 3천억↑ · 스몰캡 3천억 미만
- KOSDAQ: 라지캡 5천억↑ · 미들캡 1.5천억↑ · 스몰캡 1.5천억 미만
""")

# ───────────────────────── 탭3: 데이터 진단 ─────────────────────────
with tab3:
    if not ss.get("cs_ready"):
        st.info("채점을 실행하면 데이터 상태가 표시됩니다.")
    else:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("조회 대상", f"{len(ss['cs_uni']):,}")
        d2.metric("일봉 캐시", f"{len(ss['cs_px']):,}")
        d3.metric("조회 실패", f"{len(ss.get('cs_failed') or []):,}")
        d4.metric("코스닥 판별", "거래소 목록" if ss["cs_kosdaq"] is not None else "상관계수(Pine)")
        st.markdown("**TradingView 재무 필드** — '없음'이면 Pine 지표처럼 '데이터부족' 기본점수로 처리")
        st.table(pd.DataFrame([{"항목": CAND_LABEL[k], "사용 필드": v or "없음"}
                               for k, v in ss["cs_fields"].items()]))
        st.markdown("**Pine 지표와 다른 점**\n"
                    "- EPS 가속(+2)·흑자전환 보너스: 과거 분기값이 없어 반영하지 않음\n"
                    "- 영업이익률 개선폭: '분기 이익률 − 연간 이익률'로 근사\n"
                    "- 실적주 A의 'EPS 3년 연속 증가': 전년 대비 증가로 근사\n"
                    "- 가격·거래량(N·S·L·M): 네이버 일봉 600개로 Pine과 같은 방식으로 계산")
        if ss.get("cs_failed"):
            st.markdown("**조회 실패 종목**: " + ", ".join(ss["cs_failed"][:100]))
