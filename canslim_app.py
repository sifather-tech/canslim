"""
KRX CAN SLIM 검색기 v3
(Pine 지표 'KRX CAN SLIM & 성장주 듀얼 판별기 v7' 채점 로직 이식 + 수급(I)·상세 분석)

실행:  run_canslim.bat 더블클릭  (또는 python -m streamlit run canslim_app.py)
설치:  python -m pip install streamlit pandas numpy requests plotly lxml finance-datareader

데이터
  TradingView 스캐너 : 시총·재무·밸류에이션·업종 (전 종목 1회 요청)
  네이버 금융        : 일봉(600개), 외국인·기관 순매매, 기업실적분석 표
"""
import datetime as dt
import io
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

TV_URL = "https://scanner.tradingview.com/korea/scan"
NAVER_URL = "https://fchart.stock.naver.com/sise.nhn"
NAVER_FRGN = "https://finance.naver.com/item/frgn.naver"
NAVER_MAIN = "https://finance.naver.com/item/main.naver"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
ITEM_RE = re.compile(r'data="([^"]+)"')
BARS = 600
TIMEOUT = 6
HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"

BASE_COLS = ["name", "description", "close", "change", "market_cap_basic", "typespecs", "sector", "industry",
             "average_volume_30d_calc", "return_on_equity", "price_earnings_ttm", "price_book_fq"]
CANDS = {
    "eps_q":      ["earnings_per_share_diluted_fq", "earnings_per_share_basic_fq", "earnings_per_share_fq"],
    "eps_q_yoy":  ["earnings_per_share_diluted_yoy_growth_fq", "earnings_per_share_basic_yoy_growth_fq"],
    "eps_y":      ["earnings_per_share_diluted_fy", "earnings_per_share_basic_fy", "earnings_per_share_fy"],
    "eps_y_yoy":  ["earnings_per_share_diluted_yoy_growth_fy", "earnings_per_share_diluted_yoy_growth_ttm"],
    "rev_q_yoy":  ["total_revenue_yoy_growth_fq", "revenue_yoy_growth_fq"],
    "rev_y_yoy":  ["total_revenue_yoy_growth_fy", "total_revenue_yoy_growth_ttm"],
    "opm_q":      ["operating_margin_ttm", "operating_margin_fq", "operating_margin", "oper_margin_fq"],
    "opm_y":      ["operating_margin_fy", "oper_margin_fy"],
    "roe_y":      ["return_on_equity", "return_on_equity_fq", "return_on_equity_fy"],
    "float_sh":   ["float_shares_outstanding", "float_shares_outstanding_current", "total_shares_outstanding"],
    "psr":        ["price_sales_current", "price_sales_ratio", "price_revenue_ttm"],
    "ev_ebitda":  ["enterprise_value_ebitda_ttm", "enterprise_value_ebitda_current"],
    "net_margin": ["net_margin_ttm", "net_margin", "net_margin_fy"],
    "debt_eq":    ["debt_to_equity_fq", "debt_to_equity", "total_debt_to_equity_fq"],
}
CAND_LABEL = {
    "eps_q": "분기 EPS", "eps_q_yoy": "분기 EPS 전년동기 증가율", "eps_y": "연간 EPS",
    "eps_y_yoy": "연간 EPS 증가율", "rev_q_yoy": "분기 매출 증가율", "rev_y_yoy": "연간 매출 증가율",
    "opm_q": "영업이익률 (최근)", "opm_y": "영업이익률 (전년 FY)", "roe_y": "ROE (최근 4분기 TTM)",
    "float_sh": "유통주식수", "psr": "PSR", "ev_ebitda": "EV/EBITDA", "net_margin": "순이익률",
    "debt_eq": "부채비율(부채/자본)",
}
SECTOR_KO = {
    "Electronic Technology": "전자 기술", "Technology Services": "기술 서비스",
    "Producer Manufacturing": "생산자 제조", "Health Technology": "헬스 테크놀로지",
    "Finance": "금융", "Consumer Non-Durables": "비내구 소비재", "Consumer Durables": "내구 소비재",
    "Process Industries": "프로세스 산업", "Non-Energy Minerals": "비에너지 광물",
    "Energy Minerals": "에너지 광물", "Utilities": "유틸리티", "Transportation": "운송",
    "Retail Trade": "소매업", "Distribution Services": "유통 서비스", "Commercial Services": "상업 서비스",
    "Consumer Services": "소비자 서비스", "Communications": "통신", "Industrial Services": "산업 서비스",
    "Health Services": "헬스 서비스", "Miscellaneous": "기타",
}
INDUSTRY_KO = {
    "Semiconductors": "반도체", "Electronic Production Equipment": "반도체장비",
    "Electronic Components": "전자부품", "Electronic Equipment/Instruments": "전자장비",
    "Electronics/Appliances": "가전", "Electrical Products": "전기장비",
    "Computer Peripherals": "컴퓨터주변기기", "Computer Processing Hardware": "컴퓨터HW",
    "Computer Communications": "네트워크장비", "Telecommunications Equipment": "통신장비",
    "Information Technology Services": "IT서비스", "Packaged Software": "소프트웨어",
    "Internet Software/Services": "인터넷", "Data Processing Services": "데이터서비스",
    "Major Telecommunications": "통신", "Wireless Telecommunications": "무선통신",
    "Specialty Telecommunications": "통신서비스", "Electronics Distributors": "전자유통",
    "Aerospace & Defense": "방산·항공", "Engineering & Construction": "건설",
    "Homebuilding": "주택건설", "Construction Materials": "건자재", "Building Products": "건축자재",
    "Industrial Machinery": "산업기계", "Trucks/Construction/Farm Machinery": "건설·농기계",
    "Industrial Conglomerates": "복합기업", "Metal Fabrication": "금속가공",
    "Miscellaneous Manufacturing": "기타제조", "Tools & Hardware": "공구",
    "Steel": "철강", "Other Metals/Minerals": "비철금속", "Aluminum": "알루미늄",
    "Precious Metals": "귀금속", "Chemicals: Major Diversified": "화학",
    "Chemicals: Specialty": "특수화학", "Chemicals: Agricultural": "농화학",
    "Industrial Specialties": "산업소재", "Containers/Packaging": "포장재",
    "Pulp & Paper": "제지", "Forest Products": "목재", "Textiles": "섬유",
    "Pharmaceuticals: Major": "제약", "Pharmaceuticals: Other": "제약",
    "Pharmaceuticals: Generic": "제네릭", "Biotechnology": "바이오",
    "Medical Specialties": "의료기기", "Medical/Nursing Services": "의료서비스",
    "Hospital/Nursing Management": "병원", "Medical Distributors": "의약품유통",
    "Services to the Health Industry": "헬스케어서비스",
    "Major Banks": "은행", "Regional Banks": "지방은행", "Savings Banks": "저축은행",
    "Financial Conglomerates": "금융지주", "Investment Banks/Brokers": "증권",
    "Investment Managers": "자산운용", "Investment Trusts/Mutual Funds": "투자회사",
    "Life/Health Insurance": "생명보험", "Property/Casualty Insurance": "손해보험",
    "Multi-Line Insurance": "보험", "Insurance Brokers/Services": "보험중개",
    "Specialty Insurance": "보험", "Finance/Rental/Leasing": "여신·리스",
    "Real Estate Development": "부동산개발", "Real Estate Investment Trusts": "리츠",
    "Motor Vehicles": "자동차", "Auto Parts: OEM": "자동차부품",
    "Automotive Aftermarket": "자동차부품", "Marine Shipping": "해운", "Airlines": "항공",
    "Air Freight/Couriers": "물류", "Trucking": "육상운송", "Railroads": "철도",
    "Other Transportation": "운송", "Oil Refining/Marketing": "정유", "Integrated Oil": "석유",
    "Oil & Gas Production": "석유·가스", "Oilfield Services/Equipment": "유전장비",
    "Coal": "석탄", "Electric Utilities": "전력", "Gas Distributors": "가스",
    "Alternative Power Generation": "신재생에너지", "Environmental Services": "환경",
    "Food: Major Diversified": "식품", "Food: Specialty/Candy": "식품",
    "Food: Meat/Fish/Dairy": "식품", "Agricultural Commodities/Milling": "농산물",
    "Beverages: Alcoholic": "주류", "Beverages: Non-Alcoholic": "음료", "Tobacco": "담배",
    "Household/Personal Care": "화장품·생활용품", "Apparel/Footwear": "의류",
    "Apparel/Footwear Retail": "의류유통", "Department Stores": "백화점",
    "Discount Stores": "할인점", "Specialty Stores": "전문소매", "Internet Retail": "온라인쇼핑",
    "Food Retail": "식품유통", "Wholesale Distributors": "도매", "Home Furnishings": "가구",
    "Recreational Products": "레저용품", "Consumer Sundries": "생활잡화",
    "Movies/Entertainment": "엔터", "Broadcasting": "방송", "Cable/Satellite TV": "케이블TV",
    "Advertising/Marketing Services": "광고", "Publishing: Books/Magazines": "출판",
    "Publishing: Newspapers": "신문", "Casinos/Gaming": "카지노·게임",
    "Hotels/Resorts/Cruise lines": "호텔·레저", "Restaurants": "외식",
    "Other Consumer Services": "소비자서비스", "Miscellaneous Commercial Services": "상업서비스",
    "Personnel Services": "인력서비스", "Commercial Printing/Forms": "인쇄",
    "Office Equipment/Supplies": "사무용품", "Miscellaneous": "기타",
}

GRADES = ["S", "A", "B", "C", "D"]
GRADE_INFO = {
    "S": (85, "85점 이상", "주도주", "#7b1fa2"),
    "A": (70, "70 ~ 84점", "강력 매수 후보", "#1e6fe5"),
    "B": (55, "55 ~ 69점", "관심 및 돌파 대기", "#e0761b"),
    "C": (40, "40 ~ 54점", "중립 / 관망", "#6b7280"),
    "D": (0, "40점 미만", "매수 보류 (약세)", "#e53935"),
}
TIMINGS = ["★ 정밀 돌파 타점!", "VCP 응축 (돌파임박)", "눌림목 지지 확인중", "관망 / 대기", "단기 과열 (추격주의)"]
TIMING_STYLE = {"★ 정밀 돌파 타점!": "color:#16a34a;font-weight:700", "VCP 응축 (돌파임박)": "color:#1e6fe5;font-weight:600",
                "눌림목 지지 확인중": "color:#0891b2", "단기 과열 (추격주의)": "color:#dc2626;font-weight:600",
                "관망 / 대기": "color:#6b7280"}
TIERS = ["라지캡", "미들캡", "스몰캡"]
TIER_RULE = {"KOSPI": (10_000, 3_000), "KOSDAQ": (5_000, 1_500)}
TURN_GRADES = ["1등급", "2등급", "3등급", "4등급", "5등급"]
TURN_DESC = {"1등급": "폭증", "2등급": "활발", "3등급": "보통", "4등급": "한산", "5등급": "건조"}

st.set_page_config(page_title="KRX CAN SLIM 검색기", page_icon="🏆", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 100%;}
.gcard {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:12px 16px;}
.gcard .top {display:flex; justify-content:space-between; font-size:.82rem; opacity:.75;}
.gcard .g {font-weight:700; font-size:1rem;}
.gcard .n {font-size:1.9rem; font-weight:700; margin:2px 0; font-family:ui-monospace,Consolas,monospace;}
.gcard .p {font-size:.82rem; opacity:.6; margin-left:6px;}
.gcard .bot {display:flex; justify-content:space-between; font-size:.8rem; opacity:.75;}
.gcard.off {opacity:.45;}
.info {font-size:.9rem; opacity:.9; font-family:ui-monospace,Consolas,monospace;}
.kpi {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:10px 14px;}
.kpi .l {font-size:.78rem; opacity:.6;} .kpi .v {font-size:1.5rem; font-weight:700; font-family:ui-monospace,Consolas,monospace;}
.bar {display:flex; justify-content:space-between; font-size:.9rem; margin-top:8px;}
.bar .t {opacity:.6; font-size:.82rem;}
.track {height:7px; background:rgba(128,128,128,.18); border-radius:4px; margin-top:4px;}
.fill {height:7px; background:#1e6fe5; border-radius:4px;}
.mono {font-family:ui-monospace,Consolas,monospace;}
.up {color:#16a34a;} .dn {color:#dc2626;}
[data-testid="stTab"] p, .stTabs [data-baseweb="tab"] p, .stTabs [role="tab"] p {font-size:1.3rem !important; font-weight:600 !important;}
[data-testid="stTab"], .stTabs [data-baseweb="tab"], .stTabs [role="tab"] {padding: 10px 18px !important; height:auto !important;}
</style>
""", unsafe_allow_html=True)


# ───────────────────────── 위젯 호환 ─────────────────────────
def _init(key, default):
    if key not in st.session_state:
        st.session_state[key] = default


def seg(label, options, default, key, fmt=str, container=st, label_visibility="visible"):
    _init(key, default)
    if hasattr(container, "segmented_control"):
        v = container.segmented_control(label, options, key=key, format_func=fmt,
                                        label_visibility=label_visibility)
        return v if v is not None else default
    return container.radio(label, options, key=key, format_func=fmt, horizontal=True,
                           label_visibility=label_visibility)


def pills(label, options, default, key, fmt=str, container=st, label_visibility="visible"):
    _init(key, list(default))
    if hasattr(container, "pills"):
        return list(container.pills(label, options, selection_mode="multi", key=key, format_func=fmt,
                                    label_visibility=label_visibility) or [])
    return container.multiselect(label, options, key=key, format_func=fmt, label_visibility=label_visibility)


def show_df(data, **kw):
    try:
        return st.dataframe(data, width="stretch", **kw)
    except TypeError:
        return st.dataframe(data, use_container_width=True, **kw)


# ───────────────────────── TradingView ─────────────────────────
def tv_post(cols, n=6000):
    body = {"markets": ["korea"], "symbols": {"query": {"types": []}, "tickers": []},
            "options": {"lang": "ko"},
            "filter": [{"left": "type", "operation": "equal", "right": "stock"}],
            "columns": cols, "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}, "range": [0, n]}
    return requests.post(TV_URL, json=body, headers=HEADERS, timeout=20)


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_fields() -> dict:
    """항목별로 TradingView가 받아주는 후보 필드 목록 (앞쪽 우선)."""
    out = {}
    for key, names in CANDS.items():
        out[key] = []
        for f in names:
            try:
                r = tv_post(["name", f], n=1)
                if r.status_code == 200 and r.json().get("data"):
                    out[key].append(f)
            except Exception:
                pass
    return out


@st.cache_data(ttl=600, show_spinner=False)
def load_tv(fields: dict) -> pd.DataFrame:
    extra = sorted({f for fl in fields.values() for f in fl})
    cols = BASE_COLS + [f for f in extra if f not in BASE_COLS]
    r = tv_post(cols)
    if r.status_code != 200:                     # 기본 필드 중 하나가 막혔을 때 대비
        cols = [c for c in cols if c not in ("change", "price_earnings_ttm", "price_book_fq")]
        r = tv_post(cols)
    r.raise_for_status()
    df = pd.DataFrame([row["d"] for row in r.json().get("data", [])], columns=cols)

    def col(c):
        return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)

    out = pd.DataFrame({
        "코드": df["name"].astype(str).str.zfill(6),
        "종목명": df["description"].astype(str).str.replace("보통주", "").str.strip(),
        "시총_억": col("market_cap_basic") / 1e8,
        "평균거래량": col("average_volume_30d_calc"),
        "등락률": col("change"),
        "PER": col("price_earnings_ttm"), "PBR": col("price_book_fq"),
        "업종": df["sector"].map(lambda x: SECTOR_KO.get(x, x) if isinstance(x, str) else "-"),
        "세부업종": df["industry"].map(lambda x: INDUSTRY_KO.get(x, x) if isinstance(x, str) else "-"),
        "우선주": df["typespecs"].apply(lambda t: isinstance(t, list) and "preferred" in t)
                  | df["description"].astype(str).str.contains("우선주"),
    })
    for key, fl in fields.items():                 # 앞쪽 필드가 비어 있으면 다음 필드 값으로 채움
        v = pd.Series(np.nan, index=df.index)
        for f in fl:
            v = v.fillna(col(f))
        out[key] = v
    if not fields.get("roe_y"):
        out["roe_y"] = col("return_on_equity")
    out["roe_ttm"] = col("return_on_equity")
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def load_kosdaq_codes():
    try:
        import FinanceDataReader as fdr
        return set(fdr.StockListing("KOSDAQ")["Code"].astype(str).str.zfill(6))
    except Exception:
        return None


# ───────────────────────── 네이버 ─────────────────────────
def _decode(r):
    try:
        return r.content.decode("utf-8")
    except UnicodeDecodeError:
        return r.content.decode("euc-kr", errors="ignore")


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


def _flat(cols):
    out = []
    for c in cols:
        parts = c if isinstance(c, tuple) else (c,)
        seen = []
        for p in parts:
            p = str(p).strip()
            if p and not p.startswith("Unnamed") and p not in seen:
                seen.append(p)
        out.append(" ".join(seen))
    return out


def _num(x):
    try:
        return float(str(x).replace(",", "").replace("%", "").replace("+", "").strip())
    except Exception:
        return np.nan


_TAG = re.compile(r"<[^>]+>")


def _rows_regex(html):
    """lxml 없이 <tr>의 칸 텍스트를 뽑음."""
    out = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)
        cells = [re.sub(r"\s+", " ", _TAG.sub("", t)).replace("&nbsp;", "").strip() for t in tds]
        if cells and re.match(r"\d{4}\.\d{2}\.\d{2}", cells[0]):
            out.append(cells)
    return out


FLOW_ERR = {}          # 마지막 실패 사유 (진단용)


def _flow_from_mobile(code):
    """네이버 모바일 증권 JSON (투자자별 매매동향)."""
    url = f"https://m.stock.naver.com/api/stock/{code}/trend"
    r = requests.get(url, params={"pageSize": 20}, timeout=TIMEOUT,
                     headers={**HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/total"})
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    rows = []
    for d in data or []:
        if not isinstance(d, dict):
            continue
        keys = {k.lower(): k for k in d}
        kf = next((keys[k] for k in keys if "foreign" in k and "pure" in k), None)
        ki = next((keys[k] for k in keys if "organ" in k and "pure" in k), None)
        kr = next((keys[k] for k in keys if "foreign" in k and ("ratio" in k or "rate" in k)), None)
        kd = next((keys[k] for k in keys if "date" in k), None)
        if kf and ki:
            rows.append({"date": str(d.get(kd, len(rows))), "inst": _num(d[ki]), "frgn": _num(d[kf]),
                         "ratio": _num(d[kr]) if kr else np.nan})
    return rows


def fetch_flow(code: str):
    """네이버 외국인·기관 순매매 (최근 20거래일). 반환: dict or None."""
    cache_file = CACHE_DIR / dt.date.today().strftime("%Y%m%d") / f"{code}_flow.pkl"
    if cache_file.exists():
        try:
            return pd.read_pickle(cache_file)
        except Exception:
            pass
    rows = []
    try:
        rows = _flow_from_mobile(code)
    except Exception as e:
        FLOW_ERR["mobile"] = f"{type(e).__name__}: {str(e)[:120]}"
        rows = []
    try:
        for page in ((1, 2) if len(rows) < 5 else ()):
            r = requests.get(NAVER_FRGN, params={"code": code, "page": page}, timeout=TIMEOUT,
                             headers={**HEADERS, "Referer": f"https://finance.naver.com/item/main.naver?code={code}"})
            r.raise_for_status()
            html = _decode(r)
            got = 0
            try:
                tables = pd.read_html(io.StringIO(html))
            except Exception:                         # lxml 미설치 등 → 정규식 파서
                tables = []
            for t in tables:
                names = _flat(t.columns)
                if not any("기관" in n for n in names) or not any("외국인" in n for n in names):
                    continue
                t.columns = names
                c_date = next((n for n in names if "날짜" in n), None)
                c_inst = next((n for n in names if "기관" in n), None)
                c_frgn = next((n for n in names if "외국인" in n and "순매매" in n), None)
                c_ratio = next((n for n in names if "보유율" in n), None)
                if not (c_date and c_inst and c_frgn):
                    continue
                for _, row in t.iterrows():
                    if not re.match(r"\d{4}\.\d{2}\.\d{2}", str(row[c_date])):
                        continue
                    rows.append({"date": str(row[c_date]), "inst": _num(row[c_inst]), "frgn": _num(row[c_frgn]),
                                 "ratio": _num(row[c_ratio]) if c_ratio else np.nan})
                    got += 1
            if not got:                               # 표 순서: 날짜·종가·전일비·등락률·거래량·기관·외국인·보유주수·보유율
                for cells in _rows_regex(html):
                    if len(cells) >= 9:
                        rows.append({"date": cells[0], "inst": _num(cells[5]), "frgn": _num(cells[6]),
                                     "ratio": _num(cells[8])})
            if len(rows) >= 20:
                break
    except Exception as e:
        FLOW_ERR["pc"] = f"{type(e).__name__}: {str(e)[:120]}"
    if not rows:
        FLOW_ERR.setdefault("pc", "표에서 날짜·기관·외국인 행을 찾지 못함")
        return None
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date", ascending=False).head(20)
    out = {"f5": df["frgn"].head(5).sum(), "i5": df["inst"].head(5).sum(),
           "f20": df["frgn"].sum(), "i20": df["inst"].sum(), "ratio": df["ratio"].iloc[0]}
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(out, cache_file)
    except Exception:
        pass
    return out


FIN_ERR = {}           # 재무표 실패 사유 (진단용)
FIN_ROWS = ["매출액", "영업이익", "당기순이익", "영업이익률", "순이익률", "ROE", "부채비율", "당좌비율",
            "유보율", "EPS", "PER", "BPS", "PBR", "주당배당금"]


def _fmt_cell(x):
    v = _num(x)
    if not (isinstance(v, float) and not math.isnan(v)):
        return "-"
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}"


def _fin_mobile(code, kind):
    """네이버 모바일 증권 재무 JSON (kind: annual / quarter)."""
    r = requests.get(f"https://m.stock.naver.com/api/stock/{code}/finance/{kind}", timeout=TIMEOUT,
                     headers={**HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/finance/{kind}"})
    r.raise_for_status()
    info = r.json()
    info = info.get("financeInfo", info) if isinstance(info, dict) else {}
    titles = info.get("trTitleList") or []
    rows = info.get("rowList") or []
    if not titles or not rows:
        raise ValueError("빈 응답")
    keys = [t.get("key") for t in titles]
    heads = [str(t.get("title", t.get("key", ""))).rstrip(".") + ("(E)" if t.get("isConsensus") == "Y" else "")
             for t in titles]
    data = {}
    for row in rows:
        name = str(row.get("title", "")).strip()
        cols = row.get("columns") or {}
        data[name] = [_fmt_cell((cols.get(k) or {}).get("value")) for k in keys]
    df = pd.DataFrame(data, index=heads).T
    order = [r_ for r_ in FIN_ROWS if r_ in df.index] + [r_ for r_ in df.index if r_ not in FIN_ROWS]
    df = df.loc[order]
    df.index.name = "주요 항목"
    return df


def _fin_pc(code):
    """네이버 PC 종목 메인 '기업실적분석' 표."""
    r = requests.get(NAVER_MAIN, params={"code": code}, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    html = _decode(r)
    m = re.search(r'<div class="section cop_analysis">(.*?)</table>', html, flags=re.S)
    if not m:
        raise ValueError("기업실적분석 표 없음")
    block = m.group(1)
    heads = [re.sub(r"<[^>]+>|\s+", "", h) for h in re.findall(r"<th[^>]*scope=\"col\"[^>]*>(.*?)</th>", block, flags=re.S)]
    heads = [h for h in heads if re.match(r"20\d\d\.\d\d", h)]
    data = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", block, flags=re.S):
        th = re.search(r"<th[^>]*>(.*?)</th>", tr, flags=re.S)
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
        if th and tds:
            name = re.sub(r"<[^>]+>|\s+", "", th.group(1)).split("(")[0]
            data[name] = [_fmt_cell(re.sub(r"<[^>]+>|\s+", "", t)) for t in tds]
    if not data or not heads:
        raise ValueError("표 내용 없음")
    n = min(len(heads), min(len(v) for v in data.values()))
    df = pd.DataFrame({k: v[:n] for k, v in data.items()}, index=heads[:n]).T
    df.index.name = "주요 항목"
    n_ann = 4 if n >= 10 else n // 2
    return df.iloc[:, :n_ann], df.iloc[:, n_ann:]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_financials(code: str):
    """네이버 재무 요약 → (연간 DataFrame, 분기 DataFrame) 또는 (None, None)."""
    FIN_ERR.clear()
    try:
        return _fin_mobile(code, "annual"), _fin_mobile(code, "quarter")
    except Exception as e:
        FIN_ERR["mobile"] = f"{type(e).__name__}: {str(e)[:120]}"
    try:
        return _fin_pc(code)
    except Exception as e:
        FIN_ERR["pc"] = f"{type(e).__name__}: {str(e)[:120]}"
    raise RuntimeError(" / ".join(f"{k}: {v}" for k, v in FIN_ERR.items()))


def get_financials(code):
    """실패는 캐시하지 않도록 감싼 버전."""
    try:
        return fetch_financials(code)
    except Exception as e:
        st.session_state["fin_err"] = str(e)
        return None, None


# ───────────────────────── 지표 계산 ─────────────────────────
def rma(x: np.ndarray, n: int) -> float:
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
            "코드": code, "close": float(c.iloc[-1]), "open": float(o.iloc[-1]), "high": float(h.iloc[-1]),
            "prev_close": float(c.iloc[-2]),
            "vol": float(v.iloc[-1]), "vol_sma50": sma_at(v, 50), "vol_sma5_prev": sma_at(v, 5, back=1),
            "high252": float(h.tail(252).max()) if len(h) >= 252 else np.nan,
            "low252": float(l.tail(252).min()) if len(l) >= 252 else np.nan,
            "sma20": sma_at(c, 20), "sma50": sma_at(c, 50), "sma150": sma_at(c, 150),
            "sma200": sma_at(c, 200), "sma200_20": sma_at(c, 200, back=20),
            "c63": close_ago(c, 63), "c126": close_ago(c, 126), "c189": close_ago(c, 189), "c252": close_ago(c, 252),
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


# ───────────────────────── 채점 ─────────────────────────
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


def i_score(fl, float_sh=np.nan):
    """외국인·기관 수급 → (점수 -5~+10, 설명).
    5일·20일 (외국인+기관) 순매수 수량을 유통주식수 대비 %로 환산해 점수화 + 5일 쌍끌이 +3."""
    if not fl:
        return None, "-"
    f5, i5, f20, i20 = fl["f5"], fl["i5"], fl["f20"], fl["i20"]
    s5, s20 = f5 + i5, f20 + i20
    both_buy, both_sell = f5 > 0 and i5 > 0, f5 < 0 and i5 < 0
    if gt(float_sh, 0):
        r5, r20 = s5 / float_sh * 100, s20 / float_sh * 100
        p5 = (4 if r5 >= 1.0 else 3 if r5 >= 0.3 else 2 if r5 >= 0.1 else 1 if r5 > 0
              else -3 if r5 <= -1.0 else -2 if r5 <= -0.3 else -1 if r5 < 0 else 0)
        p20 = (3 if r20 >= 2.0 else 2 if r20 >= 0.5 else 1 if r20 > 0
               else -2 if r20 <= -2.0 else -1 if r20 < 0 else 0)
        score = p5 + p20 + (3 if both_buy else 0)
    else:                                         # 유통주식수를 모를 때: 방향만 반영
        score = (10 if both_buy and s20 > 0 else 7 if both_buy else 5 if s5 > 0 and s20 > 0
                 else 2 if s5 > 0 else -5 if both_sell and s20 < 0 else -2 if s5 < 0 else 0)
    score = int(max(-5, min(10, score)))
    if both_buy:
        tag = "외+기 쌍끌이"
    elif s5 > 0:
        tag = "기관 매집" if i5 >= f5 else "외인 매집"
    elif both_sell:
        tag = "외+기 동반 매도"
    elif s5 < 0:
        tag = "기관 매도" if i5 <= f5 else "외인 매도"
    else:
        tag = "중립"
    return score, tag


def turnover(vol, avgvol, float_sh):
    if not gt(float_sh, 0):
        return None, np.nan, np.nan
    t = vol / float_sh * 100
    a = avgvol / float_sh * 100 if nz(avgvol) else np.nan
    g = "1등급" if t >= 10 else "2등급" if t >= 3 else "3등급" if t >= 1 else "4등급" if t >= 0.3 else "5등급"
    return g, t, a


def score_row(p, f, idx, growth, stock_type, inst):
    cap_won = f["시총_억"] * 1e8 if nz(f["시총_억"]) else 0
    mega = stock_type.startswith("초대형") or (stock_type.startswith("자동") and cap_won >= 1e13)
    short = False                                       # 재무 데이터부족 여부

    if growth:
        rq = f["rev_q_yoy"]
        if not nz(rq):
            C, ctag, short = 8.0, "데이터부족", True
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
            C, ctag, short = 6.0, "데이터부족", True
        elif eq <= 0:
            C, ctag = (4.0, "적자축소") if cg > 0 else (0.0, "분기적자")
        else:
            C = 16.0 if cg >= hi else 13.0 if cg >= mid else 9.0 if cg >= 5 else 5.0 if cg > 0 else 0.0
            C = min(20.0, C + (2.0 if nz(rq) and rq >= 10 else 0.0))
            ctag = f"EPS {cg:+.1f}%"

    roe, eyy = f["roe_y"], f["eps_y_yoy"]
    if growth:
        ry = f["rev_y_yoy"]
        if not nz(ry):
            A, atag, short = 8.0, "데이터부족", True
        else:
            A = 14.0 if ry >= 30 else 11.0 if ry >= 15 else 7.0 if ry > 0 else 2.0
            A += 6.0 if nz(roe) and roe >= 10 else 4.0 if nz(eyy) and eyy > 0 else 0.0
            A = min(20.0, A)
            atag = f"연매출 {ry:+.1f}%"
    else:
        target = 12.0 if mega else 17.0
        if (not nz(f["eps_y"]) and not nz(eyy)) or not nz(roe):
            A, atag, short = 6.0, "데이터부족", True
        elif roe <= 0:
            A, atag = (2.0 if nz(eyy) and eyy > 0 else 0.0), f"ROE {roe:.1f}%"
        else:
            up2 = nz(eyy) and eyy > 0
            A = (20.0 if up2 and roe >= target else 16.0 if up2 and roe >= target - 3
                 else 12.0 if up2 and roe >= 8 else 9.0 if roe >= 10 else 5.0)
            atag = f"ROE {roe:.1f}%"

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

    def r(now, past):
        return now / past - 1 if nz(past) and past > 0 else 0.0
    w = (0.5, 0.25, 0.15, 0.1) if growth else (0.4, 0.2, 0.2, 0.2)
    ks = ["c63", "c126", "c189", "c252"]
    stk = sum(wi * r(cl, p[k]) for wi, k in zip(w, ks))
    ix = sum(wi * r(idx["close"], idx[k]) for wi, k in zip(w, ks)) if idx else 0.0
    excess = (stk - ix) * 100
    rs_hi, rs_mid = (20.0, 8.0) if mega else (35.0, 15.0)
    L = 20.0 if excess >= rs_hi else 16.0 if excess >= rs_mid else 12.0 if excess >= 0 else 7.0 if excess >= -8 else 2.0
    M = m_score(idx)

    total = max(0.0, min(100.0, C + A + N + S + L + M + inst))
    ext50 = (cl - p["sma50"]) / p["sma50"] * 100 if gt(p["sma50"], 0) else 0.0
    valid_trend = mid_up if growth else trend_t
    valid_dist = dist <= 20.0 if growth else dist <= 7.0
    pivot = total >= 65 and valid_trend and valid_dist and (vr >= 140 or limit_up) and cl > p["open"] and ext50 <= 25.0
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
        "C내용": ctag, "A내용": atag, "N내용": ntag, "S내용": stag,
        "재무부족": short, "VCP": vcp, "정배열": trend_t, "52주고점대비": -dist, "거래량비": vr,
        "핵심 요약": f"{ctag} · {ntag} · {stag}",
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


def build_row(f, p, ctx):
    """종목 1개 채점 결과 행."""
    kdq = is_kosdaq(f["코드"], f["시총_억"], p, ctx["market_mode"], ctx["kosdaq"])
    mkt = "KOSDAQ" if kdq else "KOSPI"
    flow = ctx["flows"].get(f["코드"])
    if ctx["i_auto"]:
        iv, itag = i_score(flow, f["float_sh"])
        inst = iv or 0
    else:
        iv, itag, inst = ctx["inst"], "수동", ctx["inst"]
    sc = score_row(p, f, ctx["kd"] if kdq else ctx["kp"], ctx["growth"], ctx["stock_type"], inst)
    tg, tpct, tavg = turnover(p["vol"], f["평균거래량"], f["float_sh"])
    chg = (p["close"] / p["prev_close"] - 1) * 100 if p["prev_close"] > 0 else np.nan
    return {"코드": f["코드"], "종목명": f["종목명"], "시장": mkt, "체급": tier_of(mkt, f["시총_억"]),
            "시장·체급": f"{mkt} · {tier_of(mkt, f['시총_억'])}", "업종": f["업종"], "세부업종": f["세부업종"],
            "현재가": p["close"], "등락률": chg, "시총(억)": f["시총_억"],
            "유통회전": f"{tg} {tpct:.2f}%" if tg else "-", "유통등급": tg or "-", "회전율": tpct, "회전30": tavg,
            "I": iv, "I내용": itag, **{**sc, "핵심 요약": sc["핵심 요약"] + (f" · {itag} ({iv:+d})" if iv is not None and ctx["i_auto"] else "")}}


# ───────────────────────── 데이터 수집 ─────────────────────────
def run_pool(fn, codes, workers, area, label):
    out, failed = {}, []
    if not codes:
        return out, failed
    bar = area.progress(0.0, text=f"{label} 0/{len(codes)}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, c): c for c in codes}
        for i, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            if res is None:
                failed.append(futs[fu])
            else:
                out[futs[fu]] = res
            if i % 10 == 0 or i == len(codes):
                bar.progress(i / len(codes), text=f"{label} {i}/{len(codes)}  (실패 {len(failed)})")
    bar.empty()
    return out, failed


def ensure_base():
    """TradingView·지수·코스닥 목록을 세션에 준비."""
    ss = st.session_state
    if ss.get("cs_tv") is None:
        ss["cs_fields"] = resolve_fields()
        ss["cs_tv"] = load_tv(ss["cs_fields"])
        ss["cs_kp"], ss["cs_kd"] = index_info("KOSPI"), index_info("KOSDAQ")
        ss["cs_kosdaq"] = load_kosdaq_codes()


def _rets():
    ss = st.session_state
    empty = pd.Series(dtype=float)
    return (ss["cs_kp"]["ret"] if ss.get("cs_kp") else empty, ss["cs_kd"]["ret"] if ss.get("cs_kd") else empty)


def fetch_prices(codes, workers, area):
    kpr, kdr = _rets()

    def fn(c):
        m, fail = price_metrics(c, kpr, kdr)
        return m if m is not None else (None if fail else {"_skip": True})
    got, failed = run_pool(fn, codes, workers, area, "일봉 받는 중...")
    for c, m in got.items():
        if not m.get("_skip"):
            st.session_state["cs_px"][c] = m
    return failed


def fetch_flows(codes, workers, area):
    got, failed = run_pool(fetch_flow, codes, workers, area, "외국인·기관 수급 받는 중...")
    st.session_state["cs_flows"].update(got)
    return failed


today = dt.date.today().isoformat()
if st.session_state.get("cs_day") != today:
    st.session_state.update(cs_day=today, cs_px={}, cs_flows={}, cs_ready=False, cs_tv=None,
                            cs_failed=[], cs_opened=None)

# ───────────────────────── 사이드바 ─────────────────────────
sb = st.sidebar
sb.markdown("### 🏆 KRX CAN SLIM 검색기")
run = sb.button("▶ 채점 실행", type="primary", use_container_width=True)
sb.markdown(f"**채점 모델 설정** <span style='float:right;opacity:.6'>캐시 {len(st.session_state['cs_px']):,}종목</span>",
            unsafe_allow_html=True)
style = seg("분석 스타일", ["성장주 / 턴어라운드", "정통 CAN SLIM"], "성장주 / 턴어라운드", "style", container=sb)
growth = style.startswith("성장주")
stock_type = sb.selectbox("종목 체급 기준", ["자동 (시총 10조 기준)", "초대형주/우량주 기준", "중소형 주도주 기준"])
market_mode = sb.selectbox("비교 시장 지수", ["자동 감지", "KOSPI 강제", "KOSDAQ 강제"])
i_mode = seg("수급(I) 채점 방식", ["외인·기관 자동", "수동 가산점"], "외인·기관 자동", "imode", container=sb)
i_auto = i_mode.startswith("외인")
if i_auto:
    sb.caption("최근 5일·20일 외국인·기관 순매수(유통물량 비중 + 쌍끌이)를 -5~+10점으로 자동 반영합니다. "
               "채점 실행 시 기본 점수 45점 이상 종목만 수급을 조회합니다.")
    inst = 0
else:
    inst = sb.slider("수급(I) 가산점", -5, 10, 0, help="모든 종목에 똑같이 더해짐")

sb.divider()
sb.markdown("**유니버스 조회 조건** (채점 실행 시 적용)")
min_cap = seg("시총 최소", [300, 1000, 3000, 10000], 1000, "mincap",
              fmt=lambda v: f"{v:,}억" if v < 10000 else "1조", container=sb)
min_vol = sb.number_input("30일 평균거래량 이상(주)", value=50_000, step=10_000)
exclude_misc = sb.checkbox("우선주·스팩 제외", value=True)
workers = sb.slider("동시 조회 수", 2, 12, 6, help="조회 실패가 많으면 낮추세요.")
sb.caption("체급 — KOSPI: 라지 1조↑ · 미들 3천억↑ · 스몰 3천억↓ / KOSDAQ: 라지 5천억↑ · 미들 1.5천억↑ · 스몰 1.5천억↓")
sb.caption("당일 받은 일봉·수급은 캐시되어, 같은 날 스타일·체급·수급 방식을 바꾸면 바로 다시 채점됩니다.")
sb.divider()
with sb.expander("🤖 Gemini AI 분석 설정"):
    st.text_input("Gemini API 키", type="password", key="gemini_key_input",
                  help="Secrets(GEMINI_API_KEY)에 넣어 두면 입력하지 않아도 됩니다. 여기 입력한 키는 이 화면을 닫으면 사라져요.")
    st.caption("키 발급: aistudio.google.com → Get API key")

ctx = {"market_mode": market_mode, "growth": growth, "stock_type": stock_type, "i_auto": i_auto, "inst": inst}
status = st.empty()

# ───────────────────────── 채점 실행 ─────────────────────────
if run:
    try:
        with st.spinner("TradingView 필드 확인 · 전 종목 · 지수 불러오는 중..."):
            st.session_state["cs_tv"] = None
            ensure_base()
        tv = st.session_state["cs_tv"]
        uni = tv[(tv["시총_억"] >= min_cap) & (tv["평균거래량"].isna() | (tv["평균거래량"] >= min_vol))]
        if exclude_misc:
            uni = uni[~uni["우선주"] & (uni["코드"].str[-1] == "0") & ~uni["종목명"].str.contains("스팩")]
        todo = [c for c in uni["코드"] if c not in st.session_state["cs_px"]]
        failed = fetch_prices(todo, workers, status)
        if i_auto:                                   # 기본 점수 45점 이상만 수급 조회
            tmp_ctx = dict(ctx, i_auto=False, inst=0, kp=st.session_state["cs_kp"], kd=st.session_state["cs_kd"],
                           kosdaq=st.session_state["cs_kosdaq"], flows={})
            need = []
            for f in uni.to_dict("records"):
                p = st.session_state["cs_px"].get(f["코드"])
                if p is not None and f["코드"] not in st.session_state["cs_flows"]:
                    if build_row(f, p, tmp_ctx)["총점"] >= 45:
                        need.append(f["코드"])
            fetch_flows(need, workers, status)
            got_n = sum(c in st.session_state["cs_flows"] for c in need)
            st.session_state["cs_flow_stat"] = (got_n, len(need))
        st.session_state.update(cs_ready=True, cs_uni=uni, cs_failed=failed,
                                cs_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    except requests.RequestException as e:
        st.error(f"TradingView 접속 실패: {e}")
    except Exception as e:
        st.error(f"오류가 발생했습니다: {type(e).__name__}: {e}")

ss = st.session_state
ctx.update(kp=ss.get("cs_kp"), kd=ss.get("cs_kd"), kosdaq=ss.get("cs_kosdaq"), flows=ss["cs_flows"])


# ───────────────────────── 종목 상세 ─────────────────────────
def fmt_num(v, d=0, suf=""):
    return f"{v:,.{d}f}{suf}" if nz(v) else "-"


def kpi(col, label, value, cls=""):
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v {cls}'>{value}</div></div>",
                 unsafe_allow_html=True)


def price_chart(code, show_log, show_hl, show_std):
    df = fetch_ohlcv(code)
    if df is None or df.empty:
        st.info("일봉을 불러오지 못했습니다.")
        return
    c = df["Close"]
    mas = {n: c.rolling(n).mean() for n in (5, 20, 50, 150, 200)}
    v = df.tail(120)
    last = v.iloc[-1]
    prev = df["Close"].iloc[-2] if len(df) > 1 else last["Close"]
    chg = (last["Close"] / prev - 1) * 100
    st.markdown(f"<div class='mono'>{v.index[-1]:%Y-%m-%d} &nbsp;시 {last['Open']:,.0f} &nbsp;고 {last['High']:,.0f}"
                f" &nbsp;저 {last['Low']:,.0f} &nbsp;종 <b class='{'up' if chg >= 0 else 'dn'}'>{last['Close']:,.0f}"
                f" ({chg:+.2f}%)</b> &nbsp;량 {last['Volume']:,.0f}</div>", unsafe_allow_html=True)
    r20 = df.tail(20)
    P = (r20["High"].max() + r20["Low"].min() + last["Close"]) / 3
    R1, S1 = 2 * P - r20["Low"].min(), 2 * P - r20["High"].max()
    # 피봇 고점·저점 (좌우 5봉 기준)
    H, Lw = v["High"].to_numpy(), v["Low"].to_numpy()
    hi_idx = [i for i in range(5, len(v) - 5) if H[i] > H[i - 5:i].max() and H[i] >= H[i + 1:i + 6].max()]
    lo_idx = [i for i in range(5, len(v) - 5) if Lw[i] < Lw[i - 5:i].min() and Lw[i] <= Lw[i + 1:i + 6].min()]
    last_hi = v["High"].iloc[hi_idx[-1]] if hi_idx else v["High"].max()
    st.caption(f"최근 피봇고점 {last_hi:,.0f} · P {P:,.0f} · R1 {R1:,.0f} · S1 {S1:,.0f}")
    if not HAS_PLOTLY:
        st.line_chart(v["Close"])
        st.caption("캔들 차트를 보려면 `python -m pip install plotly` 를 설치하세요.")
        return
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.02)
    x = v.index.strftime("%m-%d")
    fig.add_trace(go.Candlestick(x=x, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"],
                                 increasing_line_color="#16a34a", decreasing_line_color="#dc2626",
                                 increasing_fillcolor="#16a34a", decreasing_fillcolor="#dc2626",
                                 name="일봉", showlegend=False), row=1, col=1)
    try:                                               # 화면 테마에 맞춰 5일선 색 (어두운 화면: 흰색 / 밝은 화면: 검정)
        dark = st.context.theme.type == "dark"
    except Exception:
        dark = True
    c5 = "#ffffff" if dark else "#111111"
    for n, colr, wdt in ((5, c5, 1.8), (20, "#3b82f6", 1.4), (50, "#a855f7", 1.4), (150, "#f59e0b", 1.4),
                         (200, "#9ca3af", 1.4)):
        fig.add_trace(go.Scatter(x=x, y=mas[n].tail(120), mode="lines", line=dict(width=wdt, color=colr),
                                 name=f"{n}일"), row=1, col=1)
    if show_hl:
        fig.add_trace(go.Scatter(x=[x[i] for i in hi_idx], y=[v["High"].iloc[i] for i in hi_idx], mode="text",
                                 text=[f"{v['High'].iloc[i]:,.0f}▼" for i in hi_idx], textposition="top center",
                                 textfont=dict(color="#dc2626", size=10), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=[x[i] for i in lo_idx], y=[v["Low"].iloc[i] for i in lo_idx], mode="text",
                                 text=[f"▲{v['Low'].iloc[i]:,.0f}" for i in lo_idx], textposition="bottom center",
                                 textfont=dict(color="#16a34a", size=10), showlegend=False), row=1, col=1)
    if show_std:
        for val, lab, colr in ((R1, "R1", "#dc2626"), (P, "P", "#3b82f6"), (S1, "S1", "#16a34a")):
            fig.add_hline(y=val, line_dash="dash", line_width=1, line_color=colr, row=1, col=1,
                          annotation_text=lab, annotation_position="left")
    vol_colors = ["#16a34a" if cl >= op else "#dc2626" for op, cl in zip(v["Open"], v["Close"])]
    fig.add_trace(go.Bar(x=x, y=v["Volume"], marker_color=vol_colors, opacity=0.55, showlegend=False), row=2, col=1)
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04, x=0), hovermode="x unified")
    fig.update_xaxes(type="category", nticks=6)
    if show_log:
        fig.update_yaxes(type="log", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def detail_body(row, f):
    code = row["코드"]
    chg = row["등락률"]
    st.markdown(f"### {row['종목명']} <span style='opacity:.55;font-size:.9rem'>{code} · {row['시장·체급']} · "
                f"{row['업종']} ({row['세부업종']})</span>", unsafe_allow_html=True)
    st.markdown(f"<span class='mono'><b>{row['현재가']:,.0f}원</b> <span class='{'up' if chg >= 0 else 'dn'}'>"
                f"({chg:+.2f}%)</span> · 시총 {row['시총(억)']:,.0f}억</span> · "
                f"<span style='{TIMING_STYLE.get(row['타점 진단'], '')}'>{row['타점 진단']}</span>",
                unsafe_allow_html=True)
    k = st.columns(4)
    kpi(k[0], "등급", f"<span style='color:{GRADE_INFO[row['등급']][3]}'>{row['등급']}</span>")
    kpi(k[1], "총점", f"{row['총점']}<span style='font-size:.8rem;opacity:.5'>/100</span>")
    kpi(k[2], "RS 초과수익", f"{row['RS(%p)']:+.1f}%p", "up" if row["RS(%p)"] >= 0 else "dn")
    kpi(k[3], "50선 이격", f"{row['50선 이격(%)']:+.1f}%", "dn" if row["50선 이격(%)"] > 28 else "")

    st.markdown("#### 빠른 가치분석 (Valuation · 재무 건전성)")
    st.caption(f"분기 매출 {fmt_num(f['rev_q_yoy'], 1, '%')} · 연매출 {fmt_num(f['rev_y_yoy'], 1, '%')} · "
               f"연 EPS {fmt_num(f['eps_y_yoy'], 1, '%')}")
    vals = [("PER (TTM)", fmt_num(f["PER"], 2, "배")), ("PBR (FQ)", fmt_num(f["PBR"], 2, "배")),
            ("PSR", fmt_num(f["psr"], 2, "배")), ("EV/EBITDA", fmt_num(f["ev_ebitda"], 1, "배")),
            ("ROE (TTM)", fmt_num(f["roe_ttm"], 1, "%")), ("영업이익률", fmt_num(f["opm_q"], 1, "%")),
            ("순이익률", fmt_num(f["net_margin"], 1, "%")), ("부채비율", fmt_num(f["debt_eq"], 1, "%"))]
    vc = st.columns(8)
    for c_, (lab, val) in zip(vc, vals):
        neg = val.startswith("-") and val != "-"
        c_.markdown(f"<div class='kpi'><div class='l'>{lab}</div><div class='v {'dn' if neg else ''}' "
                    f"style='font-size:1.05rem'>{val}</div></div>", unsafe_allow_html=True)

    st.markdown("#### 최근 120거래일 일봉 및 이동평균선 (5·20·50·150·200일)")
    t = st.columns([2, 2, 2, 4])
    show_log = t[0].toggle("LOG", value=False, key=f"log_{code}")
    show_hl = t[1].toggle("피봇 H/L", value=True, key=f"hl_{code}")
    show_std = t[2].toggle("표준 피봇(P·R·S)", value=False, key=f"std_{code}")
    t[3].markdown(f"<div style='text-align:right'><a href='https://kr.tradingview.com/chart/?symbol=KRX%3A{code}' "
                  f"target='_blank'>트레이딩뷰 차트 열기 ↗</a> · <a href='https://finance.naver.com/item/main.naver?code={code}' "
                  f"target='_blank'>네이버 ↗</a> · <a href='https://finance.naver.com/item/news.naver?code={code}' "
                  f"target='_blank'>뉴스 ↗</a></div>", unsafe_allow_html=True)
    price_chart(code, show_log, show_hl, show_std)

    st.markdown(f"#### CAN SLIM 항목별 채점 상세 <span style='float:right;font-size:.85rem;opacity:.6' class='mono'>"
                f"총점 {row['총점']} / 100 · I 가감(-5~+10)</span>", unsafe_allow_html=True)
    items = [("C", "Current Earnings (분기 실적)", row["C"], 20, row["C내용"]),
             ("A", "Annual Earnings (연간 실적)", row["A"], 20, row["A내용"]),
             ("N", "New High / Trend (신고가·추세)", row["N"], 15, row["N내용"]),
             ("S", "Supply & Demand (거래량·수급)", row["S"], 15, row["S내용"]),
             ("L", "Leader / Laggard (상대강도 RS)", row["L"], 20, f"시장 대비 {row['RS(%p)']:+.1f}%p"),
             ("I", "Institutional Sponsorship (외국인·기관)", int(row["I"]) if nz(row["I"]) else 0, 10, row["I내용"]),
             ("M", "Market Direction (시장 지수 추세)", row["M"], 10, f"{row['시장']} 기준")]
    html = ""
    for k_, name, val, mx, tag in items:
        val = int(val)
        pct = max(0, min(100, val / mx * 100))
        color = "#dc2626" if val < 0 else "#1e6fe5"
        vtxt = f"{val:+d}" if k_ == "I" else f"{val}"
        html += (f"<div class='bar'><span><b class='mono'>{k_}</b>&nbsp; {name}</span>"
                 f"<span><span class='t'>{tag}</span> &nbsp;<b class='mono'>{vtxt} / {mx}</b></span></div>"
                 f"<div class='track'><div class='fill' style='width:{pct:.0f}%;background:{color}'></div></div>")
    st.markdown(html, unsafe_allow_html=True)

    b = st.columns(2)
    tg = row["유통등급"]
    b[0].markdown(f"<div class='kpi'><div class='l'>유통물량 대비 거래량 비중</div>"
                  f"<div class='mono'><b>{tg} ({TURN_DESC.get(tg, '-')})</b> {fmt_num(row['회전율'], 2, '%')}</div>"
                  f"<div class='l mono'>30일 평균 {fmt_num(row['회전30'], 2, '%')} · 유통 "
                  f"{fmt_num(f['float_sh'] / 1e4 if nz(f['float_sh']) else np.nan, 0, '만주')}</div></div>",
                  unsafe_allow_html=True)
    fl = ss["cs_flows"].get(code)
    if fl:
        b[1].markdown(f"<div class='kpi'><div class='l'>외국인·기관 수급 (I)</div>"
                      f"<div class='mono'><b>{row['I내용']} ({int(row['I']) if nz(row['I']) else 0:+d})</b> 외인비중 {fmt_num(fl['ratio'], 1, '%')}</div>"
                      f"<div class='l mono'>5일 외인 {fl['f5']:+,.0f} · 기관 {fl['i5']:+,.0f} / "
                      f"20일 외인 {fl['f20']:+,.0f} · 기관 {fl['i20']:+,.0f}</div></div>", unsafe_allow_html=True)
    else:
        b[1].markdown("<div class='kpi'><div class='l'>외국인·기관 수급 (I)</div><div>조회 안 됨 "
                      "(기본 점수 45점 미만이거나 수동 모드)</div></div>", unsafe_allow_html=True)
    st.caption(f"52주 고점 대비 {row['52주고점대비']:.1f}% · 50일 평균 대비 거래량 {row['거래량비']:.0f}% · "
               f"VCP 응축: {'충족' if row['VCP'] else '미충족'} · 정배열 추세: {'충족' if row['정배열'] else '미충족'}")

    st.markdown("#### 간략 재무분석 (네이버 증권 기준, 단위: 억원·%·원)")
    with st.spinner("네이버 기업실적분석 불러오는 중..."):
        ann, qtr = get_financials(code)
    if ann is None:
        st.info("네이버 재무표를 불러오지 못했습니다. 잠시 후 다시 열어 보세요.  \n"
                f"사유: {st.session_state.get('fin_err', '알 수 없음')}")
    else:
        which = seg("기간", ["연간", "분기"], "연간", f"fin_{code}", label_visibility="collapsed")
        show_df((ann if which == "연간" else qtr).fillna("-"))

    st.write("")
    ai_section(row, f)


# ───────────────────────── Gemini AI 분석 ─────────────────────────
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.5-flash-lite", "gemini-flash-lite-latest", "gemini-2.0-flash"]


KEY_DIAG = []           # 키 파일 탐색 기록 (진단용)


def _read_any(fp):
    """메모장 저장 형식(UTF-8 / UTF-8 BOM / 유니코드(UTF-16) / ANSI)에 상관없이 읽기."""
    raw = fp.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        txt = raw.decode("utf-16", errors="ignore")
    elif raw.count(b"\x00") > len(raw) // 4:
        txt = raw.decode("utf-16-le", errors="ignore")
    else:
        try:
            txt = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            txt = raw.decode("cp949", errors="ignore")
    return txt.replace("\x00", "")


def _key_from_files():
    """검색기 폴더 안의 키 파일을 직접 읽음 (.streamlit / streamlit 폴더, 확장자 상관없음)."""
    KEY_DIAG.clear()
    files = []
    for d in (HERE / ".streamlit", HERE / "streamlit", HERE):
        if d.is_dir():
            for fp in sorted(d.iterdir()):
                n = fp.name.lower()
                if fp.is_file() and (n.startswith("secrets") or "gemini" in n or n.endswith(".toml")):
                    files.append(fp)
    if not files:
        KEY_DIAG.append(f"키 파일 없음 (찾은 위치: {HERE})")
    for fp in files:
        try:
            txt = _read_any(fp)
        except Exception as e:
            KEY_DIAG.append(f"{fp.parent.name}/{fp.name}: 읽기 실패 {type(e).__name__}")
            continue
        m = re.search(r"GEMINI_API_KEY\s*=\s*[\"'“”‘’]?\s*([A-Za-z0-9_\-]{20,})", txt) or \
            re.search(r"\b(AIza[0-9A-Za-z_\-]{20,})", txt)
        if m:
            KEY_DIAG.append(f"{fp.parent.name}/{fp.name}: 키 찾음 ({m.group(1)[:6]}…)")
            return m.group(1)
        preview = re.sub(r"AIza[0-9A-Za-z_\-]+", "AIza…", txt.strip())[:40]
        KEY_DIAG.append(f"{fp.parent.name}/{fp.name}: 키 형식 아님 (내용 앞부분: '{preview}')")
    return ""


def gemini_key():
    k = (st.session_state.get("gemini_key_input") or "").strip()
    if k:
        return k
    k = _key_from_files()
    if k:
        return k
    try:
        k = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        k = ""
    import os
    return (k or os.environ.get("GEMINI_API_KEY", "")).strip()


def gemini_models():
    try:
        m = st.secrets.get("GEMINI_MODEL", "")
    except Exception:
        m = ""
    return ([m] if m else []) + GEMINI_MODELS


def call_gemini(prompt):
    """반환: (본문, 사용 모델) — 실패 시 예외.
    느린 '생각(thinking)' 단계를 줄이고, 시간 초과·모델 없음이면 다음 모델로 자동 재시도."""
    key = gemini_key()
    if not key:
        raise RuntimeError("Gemini API 키가 없습니다. 왼쪽 'Gemini AI 분석 설정'에 키를 넣거나 Secrets에 GEMINI_API_KEY를 등록하세요.")
    base_cfg = {"temperature": 0.3, "maxOutputTokens": 3000}
    errors = []
    for model in gemini_models():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        cfgs = [dict(base_cfg, thinkingConfig={"thinkingBudget": 0}),      # 생각 단계 끄기 (빠름)
                dict(base_cfg, thinkingConfig={"thinkingBudget": 512}),    # 끌 수 없는 모델은 최소로
                base_cfg]                                                  # 설정 자체를 모르는 모델
        for cfg in cfgs:
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg}
            try:
                r = requests.post(url, params={"key": key}, json=body, timeout=(10, 120))
            except requests.Timeout:
                errors.append(f"{model}: 응답 시간 초과")
                break                                  # 다음 모델로
            except requests.RequestException as e:
                errors.append(f"{model}: 접속 실패 ({type(e).__name__})")
                break
            if r.status_code == 404:
                errors.append(f"{model}: 모델 없음")
                break
            if r.status_code == 400 and "thinking" in r.text.lower():
                continue                               # 생각 설정 미지원 → 다음 설정으로
            if r.status_code != 200:
                try:
                    msg = r.json().get("error", {}).get("message", "")
                except Exception:
                    msg = r.text[:200]
                if r.status_code in (403, 429):
                    hint = "키가 잘못됐거나 권한 없음" if r.status_code == 403 else "무료 사용 한도 초과 — 잠시 후 다시 시도"
                    raise RuntimeError(f"Gemini 오류 {r.status_code} {hint}: {msg[:200]}")
                errors.append(f"{model}: 오류 {r.status_code} {msg[:80]}")
                break
            data = r.json()
            cand = (data.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])
                           if not p.get("thought")).strip()
            if text:
                return text, model
            errors.append(f"{model}: 빈 응답 ({cand.get('finishReason', '')})")
            break
    raise RuntimeError("Gemini 분석에 실패했습니다 → " + " / ".join(errors[-4:]) +
                       ". 잠시 후 '재분석'을 눌러 보세요.")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_news(code: str, n: int = 6):
    """네이버 종목 뉴스 제목·링크 (모바일 JSON → PC 페이지 순으로 시도)."""
    out = []
    try:
        r = requests.get(f"https://m.stock.naver.com/api/news/stock/{code}", params={"pageSize": n, "page": 1},
                         headers={**HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/news"},
                         timeout=TIMEOUT)
        r.raise_for_status()

        def walk(o):
            if isinstance(o, dict):
                if o.get("title") and (o.get("articleId") or o.get("aid")):
                    oid, aid = o.get("officeId") or o.get("oid"), o.get("articleId") or o.get("aid")
                    out.append({"title": re.sub(r"<[^>]+>|&[a-z]+;", "", str(o["title"])).strip(),
                                "url": f"https://n.news.naver.com/mnews/article/{oid}/{aid}"})
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(r.json())
    except Exception:
        pass
    if not out:
        try:
            r = requests.get("https://finance.naver.com/item/news_news.naver", params={"code": code, "page": 1},
                             headers={**HEADERS, "Referer": f"https://finance.naver.com/item/news.naver?code={code}"},
                             timeout=TIMEOUT)
            html = _decode(r)
            for href, title in re.findall(r'<a href="([^"]*article[^"]*)"[^>]*class="tit"[^>]*>(.*?)</a>', html, flags=re.S):
                url = href if href.startswith("http") else "https://finance.naver.com" + href
                out.append({"title": re.sub(r"<[^>]+>", "", title).strip(), "url": url.replace("&amp;", "&")})
        except Exception:
            pass
    seen, uniq = set(), []
    for it in out:
        if it["title"] and it["title"] not in seen:
            seen.add(it["title"])
            uniq.append(it)
    return uniq[:n]


def build_prompt(row, f, p, fl, ann, qtr, alt=None, news=None):
    def t(df):
        return df.to_string() if df is not None else "(없음)"
    flow_txt = (f"5일 외국인 {fl['f5']:+,.0f}주 · 기관 {fl['i5']:+,.0f}주 / 20일 외국인 {fl['f20']:+,.0f}주 · "
                f"기관 {fl['i20']:+,.0f}주 · 외국인 보유비중 {fmt_num(fl['ratio'], 1, '%')}") if fl else "(수급 데이터 없음)"
    alt_txt = (f"{'정통 실적주' if ctx['growth'] else '성장주'} 모드 기준 총점 {alt['총점']}/100 ({alt['등급']}등급, "
               f"C {alt['C']} · A {alt['A']} · N {alt['N']} · S {alt['S']} · L {alt['L']})") if alt else "(없음)"
    news_txt = "\n".join(f"- {n_['title']}" for n_ in (news or [])) or "(뉴스 없음)"
    return f"""당신은 한국 주식 데이터를 객관적으로 정리하는 애널리스트입니다.
아래 데이터를 근거로 '{row['종목명']}({row['코드']})'의 상세 분석을 한국어 마크다운으로 작성하세요.

규칙
- 매수·매도·목표가 추천은 절대 하지 말고 사실과 해석만 쓰세요. 문장은 '~임', '~됨'처럼 간결한 개조식으로 쓰세요.
- 숫자는 아래 데이터에 있는 값만 쓰고, 없는 값은 지어내지 말고 '데이터 없음'이라고 쓰세요.
- 기업 개요(주력 사업)는 널리 알려진 내용만 한두 줄로 쓰고, 확실하지 않으면 생략하세요.
- 뉴스는 제목에 나온 사실만 인용하세요.
- 각 섹션은 3~6개의 글머리표로, 전체 1,200자 안팎으로 쓰세요.

섹션 (이 순서, 제목 그대로)
### 1. 핵심 모멘텀 및 기업개요
### 2. CAN SLIM 요약 (두 모드 점수 비교 포함)
### 3. SWOT 분석 (강점(S)·약점(W)·기회(O)·위협(T) 각 한 줄)
### 4. 간략 재무분석 및 해설 (외형·이익 추이, 수익성, 재무 안정성)
### 5. 간략 기술적 분석 (이동평균선 위치, VCP·거래량, 수급, 관찰 구간)

[기본 정보]
시장·체급: {row['시장·체급']} / 업종: {row['업종']} ({row['세부업종']})
현재가 {row['현재가']:,.0f}원 ({row['등락률']:+.2f}%) · 시가총액 {row['시총(억)']:,.0f}억원

[CAN SLIM 채점 — {'성장주' if ctx['growth'] else '정통 실적주'} 모드]
등급 {row['등급']} · 총점 {row['총점']}/100 · 타점 진단: {row['타점 진단']}
C {row['C']}/20 ({row['C내용']}) · A {row['A']}/20 ({row['A내용']}) · N {row['N']}/15 ({row['N내용']})
S {row['S']}/15 ({row['S내용']}) · L {row['L']}/20 (시장 대비 RS {row['RS(%p)']:+.1f}%p) · M {row['M']}/10 ({row['시장']} 지수)
I(외국인·기관) {row['I'] if nz(row['I']) else '-'} ({row['I내용']})

[밸류에이션·수익성 (TradingView)]
PER {fmt_num(f['PER'], 2)} · PBR {fmt_num(f['PBR'], 2)} · PSR {fmt_num(f['psr'], 2)} · EV/EBITDA {fmt_num(f['ev_ebitda'], 1)}
ROE(TTM) {fmt_num(f['roe_ttm'], 1, '%')} · 영업이익률 {fmt_num(f['opm_q'], 1, '%')} (전년 FY {fmt_num(f['opm_y'], 1, '%')})
순이익률 {fmt_num(f['net_margin'], 1, '%')} · 부채비율 {fmt_num(f['debt_eq'], 1, '%')}
분기 매출 YoY {fmt_num(f['rev_q_yoy'], 1, '%')} · 연매출 YoY {fmt_num(f['rev_y_yoy'], 1, '%')} · 연 EPS YoY {fmt_num(f['eps_y_yoy'], 1, '%')}

[기술적 지표]
20일선 {fmt_num(p['sma20'])} · 50일선 {fmt_num(p['sma50'])} · 150일선 {fmt_num(p['sma150'])} · 200일선 {fmt_num(p['sma200'])}
52주 고점 {fmt_num(p['high252'])} (현재 {row['52주고점대비']:.1f}%) · 52주 저점 {fmt_num(p['low252'])}
50선 이격 {row['50선 이격(%)']:+.1f}% · 50일 평균 대비 거래량 {row['거래량비']:.0f}%
VCP 응축 {'충족' if row['VCP'] else '미충족'} · 장기 정배열 {'충족' if row['정배열'] else '미충족'}
유통회전 {row['유통회전']} (30일 평균 {fmt_num(row['회전30'], 2, '%')})

[수급 (네이버)]
{flow_txt}

[다른 모드 점수 (듀얼 비교)]
{alt_txt}

[최근 뉴스 제목 (네이버)]
{news_txt}

[네이버 기업실적분석 — 연간 (억원·%·원)]
{t(ann)}

[네이버 기업실적분석 — 분기]
{t(qtr)}
"""


def run_ai(row, f):
    code = row["코드"]
    t0 = dt.datetime.now()
    ann, qtr = get_financials(code)
    news = fetch_news(code)
    p = st.session_state["cs_px"].get(code, {})
    alt = None
    try:
        idx = ctx["kd"] if row["시장"] == "KOSDAQ" else ctx["kp"]
        inst = int(row["I"]) if nz(row["I"]) else 0
        alt = score_row(p, f, idx, not ctx["growth"], ctx["stock_type"], inst)
    except Exception:
        pass
    prompt = build_prompt(row, f, p, st.session_state["cs_flows"].get(code), ann, qtr, alt, news)
    text, model = call_gemini(prompt)
    secs = (dt.datetime.now() - t0).total_seconds()
    st.session_state.setdefault("ai_store", {})[code] = {
        "text": text, "model": model, "at": dt.datetime.now().strftime("%H:%M"), "secs": secs, "news": news}


def ai_section(row, f):
    code = row["코드"]
    store = st.session_state.setdefault("ai_store", {})
    has_key = bool(gemini_key())
    with st.container(border=True):
        h1, h2, h3 = st.columns([7, 1.5, 1.5])
        h1.markdown("#### Gemini AI 종목 상세 분석")
        info = store.get(code)
        cap = h1.empty()

        def show_cap(i):
            cap.caption("객관적 팩트 기반 · 매매 추천 배제" +
                        (f" · {i['at']} KST · {i['secs']:.1f}초 · {i['model']}" if i else ""))
        show_cap(info)
        again = h3.button("🔄 재분석" if info else "🤖 분석하기", key=f"ai_re_{code}", type="primary",
                          use_container_width=True, disabled=not has_key)
        copy_box = h2.toggle("복사", key=f"ai_cp_{code}", disabled=info is None)

        if not has_key:
            st.info("Gemini API 키를 설정하면 분석하기 버튼으로 AI 분석을 쓸 수 있습니다. "
                    "(왼쪽 'Gemini AI 분석 설정' 또는 Secrets의 GEMINI_API_KEY)  \n"
                    "키 파일 확인 결과: " + (" / ".join(KEY_DIAG) or "-"))
            return
        if not again and info is None:                # 버튼을 눌렀을 때만 분석
            st.caption("**🤖 분석하기**를 누르면 10~30초 뒤 핵심 모멘텀 · CAN SLIM · SWOT · 재무 · 기술적 분석이 나옵니다.")
            return
        if again:
            with st.spinner(f"{row['종목명']}({code}) 핵심 모멘텀 · CAN SLIM · SWOT · 네이버 재무분석 · "
                            "기술적 구조 실시간 분석 중..."):
                try:
                    run_ai(row, f)
                except Exception as e:
                    st.error(str(e))
                    return
            info = store.get(code)
            show_cap(info)
        if not info:
            return
        if copy_box:
            st.code(info["text"], language="markdown")
            st.caption("오른쪽 위 복사 아이콘을 누르면 전체가 복사됩니다.")
        else:
            st.markdown(info["text"])
        if info.get("news"):
            st.markdown("**참고 뉴스 (네이버 금융)**")
            cols = st.columns(2)
            for i, n_ in enumerate(info["news"]):
                t_ = n_["title"] if len(n_["title"]) <= 38 else n_["title"][:38] + "…"
                cols[i % 2].markdown(f"[{t_} ↗]({n_['url']})")


if hasattr(st, "dialog"):
    @st.dialog("종목 상세", width="large")
    def open_detail(row, f):
        detail_body(row, f)
else:
    def open_detail(row, f):
        with st.expander(f"종목 상세 — {row['종목명']}", expanded=True):
            detail_body(row, f)


def single_lookup(q):
    """종목명·코드로 즉시 채점 → 상세 창."""
    ensure_base()
    tv = ss["cs_tv"]
    q = q.strip()
    hit = tv[tv["코드"] == q.zfill(6)] if q.isdigit() else tv[tv["종목명"] == q]
    if hit.empty:
        hit = tv[tv["종목명"].str.contains(q, case=False, regex=False)]
    if hit.empty:
        st.warning(f"'{q}' 종목을 찾지 못했습니다.")
        return
    f = hit.iloc[0].to_dict()
    code = f["코드"]
    if code not in ss["cs_px"]:
        kpr, kdr = _rets()
        m, _ = price_metrics(code, kpr, kdr)
        if m is None:
            st.warning("일봉을 불러오지 못했습니다.")
            return
        ss["cs_px"][code] = m
    if ctx["i_auto"] and code not in ss["cs_flows"]:
        fl = fetch_flow(code)
        if fl:
            ss["cs_flows"][code] = fl
    c2 = dict(ctx, kp=ss["cs_kp"], kd=ss["cs_kd"], kosdaq=ss["cs_kosdaq"], flows=ss["cs_flows"])
    open_detail(build_row(f, ss["cs_px"][code], c2), f)


# ───────────────────────── 프리셋 ─────────────────────────
PRESETS = {
    "미너비니 VCP 돌파 임박": dict(grade=["S", "A", "B"], timing=[TIMINGS[1], TIMINGS[0]],
                               turn=["3등급", "4등급"], imin=-5, noshort=False, nohot=True),
    "외인·기관 쌍끌이 매집": dict(grade=["S", "A"], timing=TIMINGS[:4], turn=TURN_GRADES, imin=7,
                              noshort=True, nohot=True),
    "오늘의 돌파 타점": dict(grade=["S", "A", "B"], timing=[TIMINGS[0]], turn=["1등급", "2등급"], imin=-5,
                          noshort=False, nohot=True),
    "초기화": dict(grade=["S", "A"], timing=list(TIMINGS), turn=TURN_GRADES + ["-"], imin=-5,
                 noshort=False, nohot=False),
}


def apply_preset(name):
    p = PRESETS[name]
    st.session_state.update(grade=p["grade"], timing=p["timing"], turn=p["turn"], imin=p["imin"],
                            noshort=p["noshort"], nohot=p["nohot"])


# ───────────────────────── 화면 ─────────────────────────
st.markdown("## KRX CAN SLIM 검색기")
tab1, tab2, tab3, tab4 = st.tabs(["📋 종목 스크리너", "📐 채점 기준", "🩺 데이터 진단", "📖 사용 가이드"])


def render_screener():
    if ss.get("cs_failed"):
        c1, c2 = st.columns([8, 2])
        c1.warning(f"일봉 조회 실패 {len(ss['cs_failed'])}건은 제외됐습니다.")
        if c2.button("실패 종목 재시도", use_container_width=True):
            ss["cs_failed"] = fetch_prices(ss["cs_failed"], workers, status)
            st.rerun()

    with st.container(border=True):
        q1, q2 = st.columns([8, 2])
        q = q1.text_input("개별 조회", placeholder="🔍 종목명 또는 6자리 코드로 CAN SLIM 즉시 조회 (예: 삼성전자, 000660)",
                          label_visibility="collapsed", key="lookup")
        if q2.button("CAN SLIM 조회", use_container_width=True) and q.strip():
            try:
                single_lookup(q)
            except Exception as e:
                st.error(f"조회 실패: {type(e).__name__}: {e}")

    fs = ss.get("cs_flow_stat")
    if ctx["i_auto"] and fs and fs[1] and fs[0] == 0:
        st.warning(f"외국인·기관 수급을 한 종목도 받지 못해 I 점수가 0으로 계산됐습니다 (대상 {fs[1]}종목). "
                   "'데이터 진단' 탭의 **수급 조회 테스트**를 눌러 원인을 확인해 주세요.")
    elif ctx["i_auto"] and fs and fs[1]:
        st.caption(f"수급(I) 조회: {fs[0]:,} / {fs[1]:,}종목 성공 (기본 점수 45점 미만 종목은 조회하지 않음)")

    if not ss.get("cs_ready"):
        st.info("왼쪽 **▶ 채점 실행**을 누르면 조건에 맞는 종목을 채점합니다. 첫 실행은 수 분 걸리고, "
                "같은 날 다시 누르면 받아둔 데이터를 씁니다. 위 검색창으로 한 종목만 바로 볼 수도 있어요.")
        return

    rows = [build_row(f, ss["cs_px"][f["코드"]], ctx) for f in ss["cs_uni"].to_dict("records")
            if f["코드"] in ss["cs_px"]]
    allrows = pd.DataFrame(rows)
    if allrows.empty:
        st.warning("채점된 종목이 없습니다. 조회 조건을 넓혀 다시 채점해 보세요.")
        return
    fmap = ss["cs_uni"].set_index("코드")

    idx_txt = [f"{n} {ix['close']:,.2f} (M {int(m_score(ix))})" if ix else f"{n} 조회 실패"
               for n, ix in (("KOSPI", ss["cs_kp"]), ("KOSDAQ", ss["cs_kd"]))]
    st.markdown(f"<div class='info'><b>{'성장주' if growth else '실적주'} 모드</b> · 채점 {len(allrows):,}종목 · "
                f"{' · '.join(idx_txt)}<span style='float:right'>기준 시각 {ss['cs_at']} KST</span></div>",
                unsafe_allow_html=True)
    st.write("")

    # 필터 상태 초기값
    for k_, v_ in PRESETS["초기화"].items():
        _init(k_, v_)

    with st.container(border=True):
        f1, f2, f3 = st.columns([3, 3, 4])
        q = f1.text_input("결과 내 필터", placeholder="🔍 결과 내 종목·업종 필터", label_visibility="collapsed")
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

        with st.expander("⚙ 정밀 옵션 확장 (프리셋 · 유통회전 · 수급 · 리스크 제외)"):
            pc = st.columns(4)
            for i, name in enumerate(PRESETS):
                pc[i].button(name, on_click=apply_preset, args=(name,), use_container_width=True,
                             type="secondary" if name == "초기화" else "primary")
            e1, e2, e3 = st.columns([5, 3, 3])
            turn_sel = pills("유통회전 등급", TURN_GRADES + ["-"], TURN_GRADES + ["-"], "turn",
                             fmt=lambda g: f"{g} {TURN_DESC.get(g, '정보없음')}", container=e1)
            _init("imin", -5)
            imin = e2.slider("수급(I) 최소", -5, 10, key="imin", disabled=not i_auto)
            noshort = e3.checkbox("재무 데이터부족 제외", key="noshort")
            nohot = e3.checkbox("단기 과열 제외", key="nohot")
            st.caption("유통회전: 오늘 거래량 ÷ 유통주식수 — 1등급 10%↑ 폭증 · 2등급 3%↑ 활발 · 3등급 1%↑ 보통 · "
                       "4등급 0.3%↑ 한산 · 5등급 건조")

    view = base_t[base_t["체급"].isin(tier_sel)]
    if q.strip():
        qq = q.strip()
        view = view[view["종목명"].str.contains(qq, case=False, regex=False) | view["코드"].str.contains(qq)
                    | view["업종"].str.contains(qq, regex=False) | view["세부업종"].str.contains(qq, regex=False)]
    view = view[view["유통등급"].isin(turn_sel)]
    if i_auto and imin > -5:
        view = view[view["I"].fillna(-99) >= imin]
    if noshort:
        view = view[~view["재무부족"]]
    if nohot:
        view = view[view["타점 진단"] != TIMINGS[4]]

    # 등급 카드
    gc = view["등급"].value_counts()
    cols = st.columns(5)
    for col, g in zip(cols, GRADES):
        lo, rng, desc, color = GRADE_INFO[g]
        n = int(gc.get(g, 0))
        pct = n / len(view) * 100 if len(view) else 0
        on = g in grade_sel
        col.markdown(f"<div class='gcard {'' if on else 'off'}'><div class='top'><span class='g' style='color:{color}'>"
                     f"{g} 등급</span><span>{rng}</span></div><div class='n'>{n}<span class='p'>{pct:.1f}%</span></div>"
                     f"<div class='bot'><span>{desc}</span><span>{'표시중' if on else '제외'}</span></div></div>",
                     unsafe_allow_html=True)
    st.write("")

    res = view[view["등급"].isin(grade_sel) & view["타점 진단"].isin(timing_sel) & (view["총점"] >= min_score)]

    # 주도 업종
    with st.expander("🏁 주도 업종 (S·A 등급 수 · 평균 RS)"):
        if view.empty:
            st.write("종목이 없습니다.")
        else:
            sec = view.groupby("업종").agg(종목수=("코드", "size"),
                                         SA=("등급", lambda s: int(s.isin(["S", "A"]).sum())),
                                         평균RS=("RS(%p)", "mean"), 평균총점=("총점", "mean")).reset_index()
            sec["S·A 비중(%)"] = (sec["SA"] / sec["종목수"] * 100).round(1)
            sec = sec.rename(columns={"SA": "S·A 수"}).sort_values(["S·A 수", "평균RS"], ascending=False)
            sec[["평균RS", "평균총점"]] = sec[["평균RS", "평균총점"]].round(1)
            show_df(sec.head(12), hide_index=True)
            pick = st.multiselect("업종만 보기", sec["업종"].tolist(), key="sec_pick")
            if pick:
                res = res[res["업종"].isin(pick)]

    res = res.sort_values(["총점", "RS(%p)"], ascending=False).reset_index(drop=True)
    res.insert(0, "순위", range(1, len(res) + 1))
    res["차트"] = "https://kr.tradingview.com/chart/?symbol=KRX%3A" + res["코드"]

    h1, h2 = st.columns([8, 2])
    h1.markdown(f"<span class='mono'><b>{len(res):,}</b> / {len(allrows):,} 종목</span> · "
                f"<span style='opacity:.6'>종목 칸을 누르면 상세 창이 열립니다 (안 열리면 맨 왼쪽 체크칸 또는 표 아래 선택 상자)</span>", unsafe_allow_html=True)
    out_cols = ["순위", "등급", "총점", "타점 진단", "종목명", "코드", "시장", "체급", "업종", "현재가", "시총(억)",
                "유통회전", "C", "A", "N", "S", "L", "M", "I", "RS(%p)", "50선 이격(%)", "핵심 요약"]
    h2.download_button("⬇ CSV 저장", res[out_cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"canslim_{dt.date.today():%Y%m%d}.csv", mime="text/csv", use_container_width=True)

    order = ["순위", "등급", "총점", "타점 진단", "종목명", "코드", "시장·체급", "업종", "현재가", "시총(억)",
             "유통회전", "C", "A", "N", "S", "L", "M", "I", "RS(%p)", "50선 이격(%)", "핵심 요약", "차트"]
    table = res[order].copy()
    table["현재가"] = table["현재가"].round(0).astype("Int64")
    table["시총(억)"] = table["시총(억)"].round(0).astype("Int64")
    table["I"] = [f"{int(v):+d}" if nz(v) else "-" for v in pd.to_numeric(table["I"], errors="coerce")]

    def c_sign(v):
        if isinstance(v, str):
            return "color:#16a34a;font-weight:600" if v.startswith("+") and v != "+0" else \
                "color:#dc2626" if v.startswith("-") and len(v) > 1 else ""
        if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
            return ""
        try:
            return "color:#16a34a" if v > 0 else "color:#dc2626" if v < 0 else ""
        except TypeError:
            return ""

    def c_grade(v):
        return f"color:{GRADE_INFO[v][3]};font-weight:700" if v in GRADE_INFO else ""

    def c_turn(v):
        return "color:#16a34a;font-weight:700" if str(v).startswith(("1등급", "2등급")) else ""

    sty = table.style
    for fn, sub in ((c_sign, ["RS(%p)", "50선 이격(%)", "I"]), (c_grade, ["등급"]),
                    (lambda v: TIMING_STYLE.get(v, ""), ["타점 진단"]), (c_turn, ["유통회전"])):
        smap = getattr(sty, "map", None) or sty.applymap
        sty = smap(fn, subset=sub)

    cfg = st.column_config
    kw = dict(hide_index=True, height=min(700, 35 * (len(table) + 1) + 3), column_config={
        "순위": cfg.NumberColumn(width="small"),
        "총점": cfg.ProgressColumn("총점", min_value=0, max_value=100, format="%d"),
        "현재가": cfg.NumberColumn(format="localized"), "시총(억)": cfg.NumberColumn(format="localized"),
        "I": cfg.TextColumn("I", width="small"),
        "RS(%p)": cfg.NumberColumn(format="%+.1f"), "50선 이격(%)": cfg.NumberColumn(format="%+.1f%%"),
        "핵심 요약": cfg.TextColumn("핵심 요약 (C·N·S·I)", width="large"),
        "차트": cfg.LinkColumn("차트", display_text="열기 ↗"),
    })
    picked = None
    ev = None
    for mode in (["single-cell", "single-row"], "single-row"):    # 최신: 아무 칸이나 클릭 / 구버전: 행 체크
        try:
            ev = show_df(sty, on_select="rerun", selection_mode=mode, key=f"tbl_{len(mode)}", **kw)
            break
        except Exception:
            ev = None
    if ev is None:
        show_df(sty, **kw)
    else:
        sel = getattr(ev, "selection", None)
        rows_sel = list(getattr(sel, "rows", []) or [])
        cells = list(getattr(sel, "cells", []) or [])
        if rows_sel:
            picked = int(rows_sel[0])
        elif cells:
            c0 = cells[0]
            picked = int(c0[0] if isinstance(c0, (list, tuple)) else c0.get("row", c0))

    # 클릭이 안 되는 환경(구버전·일부 휴대폰)용 선택 상자
    if len(res):
        opts = ["종목 상세 보기 (선택)"] + [f"{r_.종목명} ({r_.코드})" for r_ in res.itertuples()]
        name = st.selectbox("종목 상세", opts, key="pick_box", label_visibility="collapsed")
        if name != opts[0]:
            code_ = name[-7:-1]
            if ss.get("pick_last") != code_:
                ss["pick_last"] = code_
                picked = int(res.index[res["코드"] == code_][0])
                ss["cs_opened"] = None
        else:
            ss["pick_last"] = None

    if picked is not None and picked < len(res):
        code = res.loc[picked, "코드"]
        if ss.get("cs_opened") != code:               # 같은 선택으로 창이 계속 다시 열리는 것 방지
            ss["cs_opened"] = code
            open_detail(res.loc[picked].to_dict(), {**fmap.loc[code].to_dict(), "코드": code})
    elif ss.get("pick_last") is None:
        ss["cs_opened"] = None


with tab1:
    render_screener()

with tab2:
    st.markdown("""
#### KRX CAN SLIM & 성장주 듀얼 채점 로직
총점 = C(20) + A(20) + N(15) + S(15) + L(20) + M(10) + **수급 I(-5~+10)** → 0~100점.
등급: **S 85↑ · A 70↑ · B 55↑ · C 40↑ · D 40 미만**

| 항목 | 평가 요소 | 고성장 / 턴어라운드 (성장주) | 정통 CAN SLIM (실적주) |
| --- | --- | --- | --- |
| **C** 20 | 분기 실적 모멘텀 | 분기 매출 YoY +40%↑ 14 · +20%↑ 11 · +10%↑ 8 · 플러스 5, 영업이익률 개선 +3%p↑ +4 / 개선 +2 | 분기 EPS YoY (초대형 30%/15%, 중소형 50%/25%) 16·13·9·5 + 매출 10%↑ +2, 적자축소 4, 데이터부족 6 |
| **A** 20 | 연간 실적·수익성 | 연매출 YoY +30%↑ 14 · +15%↑ 11 · 플러스 7 + ROE 10%↑ +6 또는 연간 EPS 증가 +4 | 연간 EPS 증가 + ROE 목표(초대형 12%, 중소형 17%) 20 · 16 · 12 · 9 · 5, 데이터부족 6 |
| **N** 15 | 신고가·정배열·VCP | 중기 추세(종가>20>50, 종가>150) 7 + 52주 고점 -15% 이내 +4 또는 저점 대비 +35%↑ +3 + VCP +2 + 정배열 +2 | 52주 고점 -5% 9 · -12% 7 · -22% 4 + 미너비니 정배열 +4 + VCP +2 |
| **S** 15 | 거래량 폭발·건조·매집 | 상한가 14 · 50일 평균 대비 150%↑ 양봉 13(직전 5일 건조 시 15) · 20일 양봉/음봉 거래량 1.5배↑ 매집 12 · 120%↑ 10 · 건조 8 · 85%↑ 5 | 매집 항목 제외 동일 |
| **L** 20 | 시장 대비 상대강도 | 3·6·9·12개월 가중(0.50/0.25/0.15/0.10) − 지수: 35%p↑ 20 · 15%p↑ 16 · 0↑ 12 · -8↑ 7 (초대형 20/8) | 가중치 0.40/0.20/0.20/0.20 |
| **I** -5~+10 | 외국인·기관 수급 | (외국인+기관) 순매수를 유통주식수 대비 %로 환산: 5일 1%↑ +4 · 0.3%↑ +3 · 0.1%↑ +2 · 플러스 +1 (순매도 -1~-3) + 20일 2%↑ +3 · 0.5%↑ +2 · 플러스 +1 (순매도 -1~-2) + 5일 쌍끌이 +3 | 동일 |
| **M** 10 | 시장 지수 추세 | 지수 > 50선 > 200선 10 · 지수 > 200선 7 · 지수 > 50선 4 · 역배열 1 | 동일 |

#### 체급 · 유통회전
- KOSPI 라지 1조↑ · 미들 3천억↑ · 스몰 3천억↓ / KOSDAQ 라지 5천억↑ · 미들 1.5천억↑ · 스몰 1.5천억↓
- 유통회전 = 오늘 거래량 ÷ 유통주식수: 1등급 10%↑ 폭증 · 2등급 3%↑ 활발 · 3등급 1%↑ 보통 · 4등급 0.3%↑ 한산 · 5등급 건조
""")
    k1, k2 = st.columns(2)
    with k1.container(border=True):
        st.markdown("#### 타점 진단 기준")
        st.markdown(
            f"<p><span style='{TIMING_STYLE[TIMINGS[4]]}'>단기 과열 (추격주의)</span> — 50일선 대비 이격도가 +28% 초과</p>"
            f"<p><span style='{TIMING_STYLE[TIMINGS[0]]}'>★ 정밀 돌파 타점!</span> — 총점 65↑, 추세 충족, 고점 인접"
            f"(성장주 -20% / 실적주 -7%), 거래량 140%↑ 양봉 또는 상한가, 50선 이격 +25% 이하</p>"
            f"<p><span style='{TIMING_STYLE[TIMINGS[1]]}'>VCP 응축 (돌파임박)</span> — 총점 65↑ 및 ATR(10) &lt; ATR(50) × 0.85</p>"
            f"<p><span style='{TIMING_STYLE[TIMINGS[2]]}'>눌림목 지지 확인중</span> — 총점 60↑ 및 유효 상승 추세 유지</p>"
            f"<p><span style='{TIMING_STYLE[TIMINGS[3]]}'>관망 / 대기</span> — 위 조건 미충족 종목</p>",
            unsafe_allow_html=True)
    with k2.container(border=True):
        st.markdown("#### Pine 지표 대비 근사 항목 안내")
        st.markdown(
            "<p style='opacity:.85'>TradingView 스캐너가 과거 분기 EPS 시계열을 제공하지 않아 "
            "<b>EPS 가속(+2)</b> 및 <b>흑자전환 보너스</b>는 미반영됩니다.</p>"
            "<p style='opacity:.85'>성장주 C 항목의 <b>영업이익률 개선</b>은 '최근 영업이익률 − 전년 FY 영업이익률' 차이로 근사합니다.</p>"
            "<p style='opacity:.85'>실적주 A 항목의 <b>3년 연속 EPS 증가</b>는 최근 연간 EPS 전년 대비 증가 여부로 근사합니다.</p>"
            "<p style='opacity:.85'><b>비교 시장 지수 자동 감지</b>는 코스닥 상장 목록(FinanceDataReader)을 우선 쓰고, "
            "없으면 Pine처럼 00/01 코드 또는 시총 3조 이상을 KOSPI로, 나머지는 최근 60일 지수 상관계수로 판별합니다.</p>"
            "<p style='opacity:.85'><b>수급(I)</b>은 Pine의 수동 가산점 대신 네이버 외국인·기관 5일·20일 순매수의 유통주식수 대비 "
            "비중과 쌍끌이(+3)로 자동 산출하며, 사이드바에서 수동 가산점으로 바꿀 수 있습니다.</p>",
            unsafe_allow_html=True)

with tab3:
    if ss.get("cs_tv") is None:
        st.info("채점을 실행하거나 종목을 조회하면 데이터 상태가 표시됩니다.")
    else:
        ic = st.columns(2)
        for col, (name, ix) in zip(ic, (("KOSPI", ss["cs_kp"]), ("KOSDAQ", ss["cs_kd"]))):
            with col.container(border=True):
                st.markdown(f"**{name} 기준 지수 상태** <span style='float:right' class='{'up' if ix else 'dn'}'>"
                            f"{'정상 수신' if ix else '수신 실패'}</span>", unsafe_allow_html=True)
                if ix:
                    m = st.columns(4)
                    for c_, (lab, val) in zip(m, (("종가", f"{ix['close']:,.2f}"), ("50일선", f"{ix['sma50']:,.2f}"),
                                                  ("200일선", fmt_num(ix["sma200"], 2)),
                                                  ("M 점수", f"{int(m_score(ix))} / 10"))):
                        c_.metric(lab, val)
        d = st.columns(4)
        d[0].metric("조회 대상", f"{len(ss['cs_uni']):,}" if ss.get("cs_ready") else "-")
        d[1].metric("일봉 캐시", f"{len(ss['cs_px']):,}")
        d[2].metric("수급 캐시", f"{len(ss['cs_flows']):,}")
        d[3].metric("코스닥 판별", "거래소 목록" if ss.get("cs_kosdaq") is not None else "상관계수(Pine)")
        st.markdown("**TradingView 재무 필드 매핑** — '없음'이면 Pine 지표처럼 데이터부족 기본점수 또는 '-' 표시")
        tvd = ss["cs_tv"]
        show_df(pd.DataFrame([{"재무 항목": CAND_LABEL[k], "매핑된 TradingView 필드": " → ".join(v) if v else "없음",
                               "값 있는 종목": f"{int(tvd[k].notna().sum()):,} / {len(tvd):,}" if k in tvd else "-",
                               "상태": "연결됨" if v else "없음"} for k, v in ss["cs_fields"].items()]),
                hide_index=True)
        st.markdown("**Pine 지표와 다른 점**: EPS 가속(+2)·흑자전환 보너스 미반영 · 영업이익률 개선은 '최근 − 전년 FY'로 근사 · "
                    "실적주 A의 3년 연속 EPS 증가는 전년 대비로 근사 · 수급(I)은 Pine의 수동 가산점 대신 네이버 외국인·기관 "
                    "순매매로 자동 산출")
        if ss.get("cs_failed"):
            st.markdown("**일봉 조회 실패**: " + ", ".join(ss["cs_failed"][:100]))

    st.markdown("**데이터 연결 테스트** — 삼성전자(005930)로 네이버 재무·수급과 Gemini 키를 확인합니다.")
    if st.button("데이터 연결 테스트"):
        FLOW_ERR.clear()
        res_m, res_p = None, None
        try:
            res_m = len(_flow_from_mobile("005930"))
        except Exception as e:
            res_m = f"실패 — {type(e).__name__}: {str(e)[:150]}"
        try:
            r = requests.get(NAVER_FRGN, params={"code": "005930", "page": 1}, timeout=TIMEOUT,
                             headers={**HEADERS, "Referer": "https://finance.naver.com/item/main.naver?code=005930"})
            html = _decode(r)
            res_p = f"HTTP {r.status_code}, 날짜 행 {len(_rows_regex(html))}개, 길이 {len(html):,}자"
        except Exception as e:
            res_p = f"실패 — {type(e).__name__}: {str(e)[:150]}"
        try:
            import lxml  # noqa: F401
            lx = "설치됨"
        except Exception:
            lx = "없음"
        cache_file = CACHE_DIR / dt.date.today().strftime("%Y%m%d") / "005930_flow.pkl"
        if cache_file.exists():
            cache_file.unlink()
        out = fetch_flow("005930")
        try:
            fa, fq = fetch_financials.__wrapped__("005930") if hasattr(fetch_financials, "__wrapped__") \
                else fetch_financials("005930")
            fin_txt = f"연간 {fa.shape[1]}기 · 분기 {fq.shape[1]}기 수신"
        except Exception as e:
            fin_txt = f"실패 — {str(e)[:200]}"
        key_src = ("화면 입력" if (st.session_state.get("gemini_key_input") or "").strip()
                   else "키 파일" if _key_from_files() else "Secrets/환경변수" if gemini_key() else "없음")
        st.code(f"네이버 재무 : {fin_txt}\n"
                f"Gemini 키  : {key_src}  ({' / '.join(KEY_DIAG) or '-'})\n"
                f"모바일 JSON: {res_m if isinstance(res_m, str) else f'{res_m}일치 수신'}\n"
                f"PC 페이지 : {res_p}\n"
                f"lxml      : {lx}\n"
                f"최종 결과  : {out}\n"
                f"오류 기록  : {dict(FLOW_ERR)}")
        st.caption("이 상자 내용을 캡처해서 보내주시면 원인을 바로 찾을 수 있어요.")

with tab4:
    st.markdown("""
#### KRX CAN SLIM 등급 검색기 사용 가이드
1. 왼쪽 **분석 스타일**(성장주/실적주), **체급 기준**, **수급 방식**을 고르고 **▶ 채점 실행**을 누릅니다.
2. 결과 화면에서 **시장 · 체급 · 등급 · 타점**으로 좁히고, 행을 누르면 **종목 상세**(차트·점수·재무)가 열립니다.
3. 상단 검색창에 종목명이나 코드를 넣으면 전체 채점 없이 **한 종목만 바로** 볼 수 있습니다.
4. 같은 날에는 받아둔 데이터로 바로 재채점되니, 스타일·체급을 바꿔 가며 비교해 보세요.
""")
    ex = st.columns(2)
    with ex[0].container(border=True):
        st.markdown("""**EXAMPLE 01 · 코스닥 중소형 'VCP 돌파 임박 주도주'**
1. 왼쪽: 성장주 모드 · 체급 자동 · 수급 외인·기관 자동 → 채점 실행
2. 시장 **KOSDAQ**, 체급 **미들캡 + 스몰캡**
3. 정밀 옵션 → **미너비니 VCP 돌파 임박** 프리셋 (S·A·B, VCP/돌파, 유통회전 3·4등급)
4. 상위 종목 상세 차트에서 50선 지지·수축과 직전 고점 저항선 확인

팁: 이미 거래량이 터지며 돌파한 종목은 **오늘의 돌파 타점** 프리셋으로.""")
    with ex[1].container(border=True):
        st.markdown("""**EXAMPLE 02 · 코스피 대형주 '외인·기관 쌍끌이 실적 주도주'**
1. 왼쪽: 정통 CAN SLIM · 체급 초대형주/우량주 · 수급 자동 → 채점 실행
2. 시장 **KOSPI**, 체급 **라지캡**
3. **주도 업종**에서 S·A 비중과 평균 RS가 높은 업종 확인 → 업종만 보기
4. 정밀 옵션 → **외인·기관 쌍끌이 매집** 프리셋 → RS(%p) 순으로 상위 3~5종목 CSV 저장""")
    ex2 = st.columns(2)
    with ex2[0].container(border=True):
        st.markdown("""**EXAMPLE 03 · 매수 직전 관심 종목 '10초 정밀 점검'**

| 점검 항목 | 양호 | 주의 |
| --- | --- | --- |
| 총점 | 70점(A)↑ | 55점 미만 |
| 50선 이격 | 0% ~ +18% | +28% 초과 (과열) |
| 유통회전 | 돌파 1·2등급 / 수축 4등급 | 고점 음봉 + 1등급 폭증 |
| 외인·기관(I) | 쌍끌이 또는 +5↑ | 동반 매도 (-5) |""")
    with ex2[1].container(border=True):
        st.markdown("""**EXAMPLE 04 · 장 마감 후 10분 주도주 발굴 루틴**
1. **시장 체온(M)**: 상단 줄의 KOSPI·KOSDAQ M 점수 확인 — 10이면 적극, 4 이하면 축소
2. **주도 업종**: S·A 비중과 평균 RS 상위 3개 업종 파악
3. **타점별 분리**: ★정밀 돌파 → 익일 추적, VCP 응축 → 주간 돌파 대기
4. **CSV 누적**: 매일 저장해 며칠 연속 S·A를 유지하는 진짜 대장주 추적""")
    st.caption("이 도구는 조건 검색 보조용이며 투자 판단과 책임은 본인에게 있습니다.")
