import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

IST = timezone(timedelta(hours=5, minutes=30))

SPECIAL_MAP = {
    "SEACOAST": ("yfinance", "SEACOAST.BO"),
    "ICICIAUTO": ("yfinance", "ICICIAUTO.NS"),
    "ICICIGOLD": ("yfinance", "ICICIGOLD.NS"),
    "METALIETF": ("yfinance", "METALIETF.NS"),
    "MODEFENCE": ("yfinance", "MODEFENCE.NS"),
    "MOM100": ("yfinance", "MOM100.NS"),
    "MIDCAPETF": ("yfinance", "MIDCAPETF.NS"),
    "JUNIORBEES": ("yfinance", "JUNIORBEES.NS"),
    "NIFTYBEES": ("yfinance", "NIFTYBEES.NS"),
    "GOLDBEES": ("yfinance", "GOLDBEES.NS"),
    "TATAGOLD": ("yfinance", "TATAGOLD.NS"),
    "ICICIFMCG": ("yfinance", "ICICIFMCG.NS"),
    "ITBEES": ("yfinance", "ITBEES.NS"),
    "BANDHAN-N50": ("amfi", "Bandhan Nifty 50 Index Fund - Direct Plan - Growth"),
    "MOFMIDCAP": ("amfi", "Motilal Oswal Midcap Fund - Direct Plan Growth"),
    "ICICI-OVERNIGHT": ("amfi", "ICICI Prudential Overnight Fund - Direct Plan - Growth"),
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"
}


def compute_rsi(series: pd.Series, period: int = 14):
    if len(series) < period + 1:
        return None
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 1) if pd.notna(val) else None


def fetch_amfi_navs():
    navs = {}
    try:
        resp = requests.get("https://www.amfiindia.com/spages/NAVAll.txt", timeout=20)
        resp.raise_for_status()
        for line in resp.text.splitlines():
            parts = line.split(";")
            if len(parts) >= 5:
                scheme_name = parts[3].strip().lower()
                try:
                    navs[scheme_name] = float(parts[4].strip())
                except ValueError:
                    continue
    except Exception as e:
        print("AMFI fetch warning:", e)
    return navs


def fetch_screener_fundamentals(ticker: str):
    out = {}
    try:
        url = f"https://www.screener.in/company/{ticker}/consolidated/"
        resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200 or "ROCE" not in resp.text:
            url = f"https://www.screener.in/company/{ticker}/"
            resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return out

        soup = BeautifulSoup(resp.text, "html.parser")
        for li in soup.select("#top-ratios li"):
            name_el = li.select_one(".name")
            val_el = li.select_one(".number")
            if not name_el or not val_el:
                continue
            name = name_el.get_text(strip=True).lower()
            raw_num = val_el.get_text(strip=True).replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue

            if "stock p/e" in name:
                out["pe"] = round(val, 2)
            elif "roce" in name:
                out["roce"] = round(val, 2)
            elif "roe" in name and "roce" not in out:
                out["roe"] = round(val, 2)
            elif "debt to equity" in name:
                out["de"] = round(val, 2)
    except Exception as e:
        print(f"Fundamentals warning for {ticker}: {e}")
    return out


def normalize_items(raw):
    if isinstance(raw, dict):
        raw = raw.get("tickers") or raw.get("holdings") or list(raw.values())
    items = []
    for entry in raw:
        if isinstance(entry, str):
            items.append({"t": entry.strip().upper(), "ccy": "INR", "ac": "Stock", "fin": "N"})
        elif isinstance(entry, dict):
            ticker = entry.get("t") or entry.get("ticker") or entry.get("symbol")
            if ticker:
                items.append({
                    "t": str(ticker).strip().upper(),
                    "ccy": str(entry.get("ccy") or entry.get("currency") or "INR").upper(),
                    "ac": str(entry.get("ac") or entry.get("assetClass") or "Stock"),
                    "fin": str(entry.get("fin") or entry.get("financial") or "N").upper(),
                })
    return items


def main():
    with open("tickers.json", "r", encoding="utf-8") as f:
        raw = json.load(f)

    items = normalize_items(raw)
    print(f"Loaded {len(items)} tickers from tickers.json")

    existing_feed = {}
    try:
        with open("market_feed.json", "r", encoding="utf-8") as f:
            existing_feed = json.load(f).get("quotes", {})
    except Exception:
        pass

    usdinr = 92.96
    try:
        fx_hist = yf.Ticker("USDINR=X").history(period="5d")
        if not fx_hist.empty:
            usdinr = round(float(fx_hist["Close"].dropna().iloc[-1]), 4)
    except Exception as e:
        print("FX fallback used:", e)

    amfi_navs = fetch_amfi_navs()

    yf_symbols = {}
    for item in items:
        t = item["t"]
        if t in SPECIAL_MAP:
            kind, target = SPECIAL_MAP[t]
            if kind == "yfinance":
                yf_symbols[t] = target
        elif item["ccy"] == "USD" or "US" in item["ac"]:
            yf_symbols[t] = t
        else:
            yf_symbols[t] = f"{t}.NS"

    unique_yf = sorted(set(yf_symbols.values()))
    hist_data = pd.DataFrame()
    if unique_yf:
        hist_data = yf.download(
            unique_yf,
            period="15mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )

    quotes = {}
    for item in items:
        t = item["t"]
        ac = item["ac"]
        fin = item["fin"]
        entry = dict(existing_feed.get(t, {}))

        if t in SPECIAL_MAP and SPECIAL_MAP[t][0] == "amfi":
            query = SPECIAL_MAP[t][1].lower()
            matched_nav = next((v for k, v in amfi_navs.items() if query in k), None)
            if matched_nav is not None:
                entry["cmp"] = round(matched_nav, 4)
            quotes[t] = entry
            continue

        sym = yf_symbols.get(t)
        try:
            if not hist_data.empty and sym:
                if isinstance(hist_data.columns, pd.MultiIndex):
                    df_sym = (
                        hist_data[sym].dropna(subset=["Close"])
                        if sym in hist_data.columns.get_level_values(0)
                        else pd.DataFrame()
                    )
                else:
                    df_sym = hist_data.dropna(subset=["Close"])

                if not df_sym.empty:
                    closes = df_sym["Close"]
                    cmp_val = float(closes.iloc[-1])
                    entry["cmp"] = round(cmp_val, 4 if cmp_val < 20 else 2)

                    if len(closes) >= 50:
                        entry["ma50"] = round(float(closes.tail(50).mean()), 2)
                    if len(closes) >= 200:
                        entry["ma200"] = round(float(closes.tail(200).mean()), 2)

                    rsi_val = compute_rsi(closes, 14)
                    if rsi_val is not None:
                        entry["rsi"] = rsi_val

                    win_52w = df_sym.tail(252)
                    h52 = float(win_52w["High"].max()) if "High" in win_52w else float(closes.tail(252).max())
                    l52 = float(win_52w["Low"].min()) if "Low" in win_52w else float(closes.tail(252).min())
                    entry["h52"] = round(max(h52, cmp_val), 2)
                    entry["l52"] = round(min(l52, cmp_val), 2)

                    if len(closes) > 63:
                        entry["r3m"] = round((cmp_val / float(closes.iloc[-64]) - 1) * 100, 2)
                    if len(closes) > 126:
                        entry["r6m"] = round((cmp_val / float(closes.iloc[-127]) - 1) * 100, 2)
                    if len(closes) > 250:
                        idx_12m = -252 if len(closes) >= 252 else 0
                        entry["r12m"] = round((cmp_val / float(closes.iloc[idx_12m]) - 1) * 100, 2)
        except Exception as e:
            print(f"Price fetch warning for {t} ({sym}): {e}")

        if ac == "Stock" and item["ccy"] == "INR":
            fund = fetch_screener_fundamentals(t)
            if fin == "Y" and "roe" in fund:
                entry["roce"] = fund["roe"]
            elif "roce" in fund:
                entry["roce"] = fund["roce"]
            if "de" in fund and fin != "Y":
                entry["de"] = fund["de"]
            if "pe" in fund:
                entry["pe"] = fund["pe"]

        quotes[t] = entry

    now_ist = datetime.now(IST)
    payload = {
        "asOf": now_ist.strftime("%Y-%m-%d"),
        "updatedAt": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "usdinr": usdinr,
        "quotes": quotes,
    }

    with open("market_feed.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Successfully wrote market_feed.json with {len(quotes)} symbols at {payload['updatedAt']}")


if __name__ == "__main__":
    main()
