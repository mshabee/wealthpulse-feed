import argparse
import json
import os
import re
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

DEFAULT_SECTOR_PE = {
    "Asset Mgmt/Financials": 34.5,
    "Auto (CV)": 22.7,
    "Auto Ancillary": 34.0,
    "Banking": 15.5,
    "Capital Goods": 40.35,
    "Consumer Durables": 29.15,
    "Consumer Internet": 28.0,
    "Consumer/Retail": 65.0,
    "Defence": 46.0,
    "Electronics Mfg": 68.8,
    "FMCG": 34.6,
    "Fintech/Brokerage": 29.8,
    "Healthcare": 45.0,
    "IT": 15.8,
    "IT / Electronics": 32.0,
    "Industrial/Cryogenics": 48.0,
    "Infra/EPC": 8.5,
    "Logistics/Ports": 41.15,
    "Metals/Ferro Alloys": 14.5,
    "Pharma": 28.2,
    "Pharma/Biotech": 60.65,
    "Power Equipment": 58.0,
    "Real Estate": 27.4,
    "Renewable Energy": 36.0,
    "Renewable/Capital Goods": 35.05,
    "Semiconductors / AI": 34.2,
    "Shipping": 14.0,
    "Telecom": 48.0,
    "Textiles": 29.52,
    "Travel Services": 58.5,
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
    return round(float(val), 2) if pd.notna(val) else None


def compute_atr(df: pd.DataFrame, period: int = 14):
    if len(df) < period + 1 or not {"High", "Low", "Close"}.issubset(df.columns):
        return None
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().iloc[-1]
    return round(float(atr), 2) if pd.notna(atr) else None


def fetch_amfi_navs():
    """Fetch AMFI India NAVAll.txt (handles both 6-col and post-Aug-2026 8-col layout)."""
    navs = {}
    for url in [
        "https://portal.amfiindia.com/spages/NAVAll.txt",
        "https://www.amfiindia.com/spages/NAVAll.txt",
    ]:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            for line in resp.text.splitlines():
                parts = [p.strip() for p in line.split(";")]
                if len(parts) < 5 or not parts[0].isdigit():
                    continue
                # Post-Aug 2026 8-column layout: Code;ISIN1;ISIN2;Scheme Name;Plan;Option;NAV;Date
                if len(parts) >= 8:
                    full_name = f"{parts[3]} - {parts[4]} - {parts[5]}".lower()
                    base_name = parts[3].lower()
                    nav_str, dt_str = parts[6], parts[7]
                else:
                    full_name = parts[3].lower()
                    base_name = full_name
                    nav_str, dt_str = parts[4], (parts[5] if len(parts) > 5 else "")
                try:
                    nav_val = float(nav_str)
                    navs[full_name] = (nav_val, dt_str)
                    navs.setdefault(base_name, (nav_val, dt_str))
                except ValueError:
                    continue
            if navs:
                break
        except Exception as e:
            print(f"AMFI fetch warning ({url}): {e}")
    return navs


def fetch_screener_fundamentals(ticker: str):
    """Fetch ROCE/ROE, 3Y Profit CAGR, YoY growth, Debt/Equity, and Stock P/E from Screener.in."""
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

        # Extract 3-Year Compounded Profit Growth from Screener ranges tables
        for tbl in soup.select("table.ranges-table"):
            th = tbl.find("th")
            if th and "compounded profit growth" in th.get_text(strip=True).lower():
                for tr in tbl.select("tr"):
                    cells = [c.get_text(strip=True) for c in tr.find_all("td")]
                    if len(cells) == 2 and "3 years" in cells[0].lower():
                        m = re.search(r"([-+]?\d+(?:\.\d+)?)", cells[1])
                        if m:
                            out["cagr3y"] = round(float(m.group(1)), 2)
    except Exception as e:
        print(f"Fundamentals warning for {ticker}: {e}")
    return out


def normalize_items(raw):
    if isinstance(raw, dict):
        raw = raw.get("tickers") or raw.get("holdings") or list(raw.values())
    items = []
    for entry in raw:
        if isinstance(entry, str):
            items.append({"t": entry.strip().upper(), "ccy": "INR", "ac": "Stock", "fin": "N", "sec": ""})
        elif isinstance(entry, dict):
            ticker = entry.get("t") or entry.get("ticker") or entry.get("symbol")
            if ticker:
                items.append({
                    "t": str(ticker).strip().upper(),
                    "ccy": str(entry.get("ccy") or entry.get("currency") or "INR").upper(),
                    "ac": str(entry.get("ac") or entry.get("assetClass") or "Stock"),
                    "fin": str(entry.get("fin") or entry.get("financial") or "N").upper(),
                    "sec": str(entry.get("sec") or entry.get("sector") or ""),
                })
    return items


def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def validate_price(new_cmp: float, prev_entry: dict, l52: float, h52: float):
    """Validation gate: reject zero, out-of-band, or >25% single-day jumps unless flagged."""
    if new_cmp is None or new_cmp <= 0:
        return False, "zero_or_negative_price"
    prev_cmp = prev_entry.get("cmp")
    if prev_cmp and prev_cmp > 0:
        pct_jump = abs(new_cmp - prev_cmp) / prev_cmp
        if pct_jump > 0.25:
            return False, f"unflagged_move_{round(pct_jump*100,1)}pct_possible_split"
    if l52 and h52 and h52 > l52:
        if new_cmp < l52 * 0.75 or new_cmp > h52 * 1.25:
            return False, "outside_52w_sanity_band"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "daily", "quarterly", "weekly"], default="all")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")

    items = normalize_items(load_json("tickers.json", []))
    prev_market = load_json("market_feed.json", {})
    prev_quotes = prev_market.get("quotes", {})
    prev_fund_doc = load_json("fundamentals.json", {})
    fundamentals = prev_fund_doc.get("fundamentals", {})
    prev_sec_doc = load_json("sector_pe.json", {})
    sector_pe = {**DEFAULT_SECTOR_PE, **prev_sec_doc.get("sectors", {})}

    # 1. DAILY FEED: FX + AMFI NAVs + Yahoo Finance Technicals + Validation Gate
    if args.mode in ("all", "daily"):
        usdinr = prev_market.get("usdinr", 92.96)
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
            prev = prev_quotes.get(t, {})
            entry = dict(prev)

            # Mutual fund via AMFI
            if t in SPECIAL_MAP and SPECIAL_MAP[t][0] == "amfi":
                query = SPECIAL_MAP[t][1].lower()
                matched = next(((v, dt) for k, (v, dt) in amfi_navs.items() if query in k), None)
                if matched:
                    nav_val, nav_dt = matched
                    ok, reason = validate_price(nav_val, prev, None, None)
                    if ok:
                        entry["cmp"] = round(nav_val, 4)
                        entry["asOf"] = nav_dt or today_str
                        entry["stale"] = False
                        entry["validationNote"] = "ok"
                    else:
                        entry["stale"] = True
                        entry["validationNote"] = reason
                quotes[t] = entry
                continue

            # Equity / ETF via Yahoo Finance (all technicals from same closing series)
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
                        bar_date = str(df_sym.index[-1])[:10]

                        win_52w = df_sym.tail(252)
                        h52 = float(win_52w["High"].max()) if "High" in win_52w else float(closes.tail(252).max())
                        l52 = float(win_52w["Low"].min()) if "Low" in win_52w else float(closes.tail(252).min())

                        ok, reason = validate_price(cmp_val, prev, l52, h52)
                        if not ok:
                            entry["stale"] = True
                            entry["validationNote"] = reason
                            quotes[t] = entry
                            continue

                        entry["cmp"] = round(cmp_val, 4 if cmp_val < 20 else 2)
                        entry["asOf"] = bar_date
                        entry["stale"] = False
                        entry["validationNote"] = "ok"

                        if len(closes) >= 50:
                            entry["ma50"] = round(float(closes.tail(50).mean()), 2)
                        if len(closes) >= 200:
                            entry["ma200"] = round(float(closes.tail(200).mean()), 2)

                        rsi_val = compute_rsi(closes, 14)
                        if rsi_val is not None:
                            entry["rsi"] = rsi_val

                        atr_val = compute_atr(df_sym, 14)
                        if atr_val is not None:
                            entry["atr14"] = atr_val

                        if "Volume" in df_sym.columns and len(df_sym) >= 20:
                            vol_20 = float(df_sym["Volume"].tail(20).mean())
                            vol_last = float(df_sym["Volume"].iloc[-1])
                            if vol_20 > 0:
                                entry["volRatio"] = round(vol_last / vol_20, 2)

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
                entry["stale"] = True

            quotes[t] = entry

        market_payload = {
            "asOf": today_str,
            "updatedAt": now_ist.strftime("%Y-%m-%d %H:%M IST"),
            "usdinr": usdinr,
            "quotes": quotes,
        }
        with open("market_feed.json", "w", encoding="utf-8") as f:
            json.dump(market_payload, f, ensure_ascii=False, indent=2)

        # Save rolling daily snapshot (last 30 runs) for "What Changed" diffing
        os.makedirs("snapshots", exist_ok=True)
        snap_path = os.path.join("snapshots", f"{today_str}.json")
        with open(snap_path, "w", encoding="utf-8") as f:
            json.dump(market_payload, f, ensure_ascii=False, indent=2)

    # 2. QUARTERLY FUNDAMENTALS FEED (Screener.in ROCE/ROE, 3Y CAGR, D/E, Stock P/E)
    if args.mode in ("all", "quarterly"):
        for item in items:
            t = item["t"]
            if item["ac"] == "Stock" and item["ccy"] == "INR":
                fund = fetch_screener_fundamentals(t)
                if fund:
                    prev_f = dict(fundamentals.get(t, {}))
                    if item["fin"] == "Y" and "roe" in fund:
                        prev_f["roce"] = fund["roe"]
                    elif "roce" in fund:
                        prev_f["roce"] = fund["roce"]
                    if "cagr3y" in fund:
                        prev_f["cagr3y"] = fund["cagr3y"]
                    if "de" in fund and item["fin"] != "Y":
                        prev_f["de"] = fund["de"]
                    if "pe" in fund:
                        prev_f["pe"] = fund["pe"]
                    prev_f["fin"] = item["fin"]
                    prev_f["fetchedAt"] = today_str
                    fundamentals[t] = prev_f

        with open("fundamentals.json", "w", encoding="utf-8") as f:
            json.dump({"updatedAt": today_str, "fundamentals": fundamentals}, f, ensure_ascii=False, indent=2)

    # 3. WEEKLY SECTOR P/E TABLE (Keyed by Sector, never per-stock)
    if args.mode in ("all", "weekly"):
        sec_buckets = {}
        for item in items:
            t = item["t"]
            sec = item.get("sec", "")
            pe_val = fundamentals.get(t, {}).get("pe")
            if sec and pe_val and 3 < pe_val < 120:
                sec_buckets.setdefault(sec, []).append(pe_val)
        for sec, vals in sec_buckets.items():
            if len(vals) >= 2:
                vals_s = sorted(vals)
                mid = len(vals_s) // 2
                sector_pe[sec] = round(vals_s[mid], 2)

        with open("sector_pe.json", "w", encoding="utf-8") as f:
            json.dump({"updatedAt": today_str, "sectors": sector_pe}, f, ensure_ascii=False, indent=2)

    print(f"Completed feed generation (mode={args.mode}) at {now_ist.strftime('%Y-%m-%d %H:%M IST')}")


if __name__ == "__main__":
    main()
