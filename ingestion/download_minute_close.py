"""
Download historical trades and funding rates from Tardis.

Downloads one month at a time with a 60-second wait between requests
to stay friendly with the API. Each month is saved as its own file.

Usage:
    python download_minute_close.py --from 2021-01-01 --to 2026-04-13
    python download_minute_close.py --from 2024-01-01 --to 2024-06-01 --data trades
    python download_minute_close.py --from 2024-01-01 --to 2024-06-01 --data funding

Output:
    output/trades/<symbol>/YYYY-MM.csv      — timestamp, close_price
    output/funding/<symbol>/YYYY-MM.csv     — timestamp, funding_rate, mark_price
"""

import argparse
import os
import glob
import time
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path

import pandas as pd
from tardis_dev import download_datasets


WAIT_SECONDS = 60


def get_api_key() -> str:
    """Resolve API key from env, .env file, or interactive prompt."""
    api_key = os.environ.get("TARDIS_API_KEY")
    if not api_key:
        env_path = Path(__file__).parent / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("TARDIS_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()
                    break
    if not api_key:
        api_key = input("Enter your Tardis API key: ")
    if not api_key:
        raise SystemExit("Error: No API key provided.")
    return api_key


def day_chunks(from_date: str, to_date: str) -> list[tuple[str, str]]:
    """Split a date range into daily chunks."""
    start = datetime.strptime(from_date, "%Y-%m-%d")
    end = datetime.strptime(to_date, "%Y-%m-%d")
    chunks = []
    current = start
    while current < end:
        next_day = current + relativedelta(days=1)
        chunks.append((current.strftime("%Y-%m-%d"), next_day.strftime("%Y-%m-%d")))
        current = next_day
    return chunks


def download_chunk(symbol: str, from_date: str, to_date: str, api_key: str,
                   download_dir: str, data_types: list[str]):
    """Download one month of data from Tardis."""
    download_datasets(
        exchange="binance-futures",
        data_types=data_types,
        symbols=[symbol],
        from_date=from_date,
        to_date=to_date,
        api_key=api_key,
        download_dir=download_dir,
    )


def process_trade_files(files: list[str]) -> pd.DataFrame:
    """Load trade CSVs and resample to 1-minute close."""
    chunks = []
    for f in files:
        chunks.append(pd.read_csv(f))

    df = pd.concat(chunks, ignore_index=True)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    df = df.set_index("ts").sort_index()

    minute_close = df["price"].resample("1min").last().ffill()
    result = minute_close.reset_index()
    result.columns = ["timestamp", "close_price"]
    return result


def process_funding_files(files: list[str]) -> pd.DataFrame:
    """Load funding rate CSVs into a clean dataframe."""
    chunks = []
    for f in files:
        chunks.append(pd.read_csv(f))

    df = pd.concat(chunks, ignore_index=True)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="us", utc=True)
    df = df.set_index("ts").sort_index()

    cols = ["funding_rate"]
    if "mark_price" in df.columns:
        cols.append("mark_price")

    result = df[cols].copy()
    mask = result["funding_rate"] != result["funding_rate"].shift()
    result = result[mask].reset_index()
    result.rename(columns={"ts": "timestamp"}, inplace=True)
    return result


def download_and_process_trades(symbol: str, from_date: str, to_date: str,
                                api_key: str, download_dir: str, output_dir: str):
    """Download trades month by month, save each as its own CSV."""
    chunks = day_chunks(from_date, to_date)
    month_dir = os.path.join(output_dir, "trades", symbol)
    os.makedirs(month_dir, exist_ok=True)

    print(f"Downloading {symbol} trades: {len(chunks)} months")
    print(f"Output: {month_dir}/YYYY-MM.csv")
    print(f"Waiting {WAIT_SECONDS}s between each month\n")

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        month_label = chunk_start[:7]  # YYYY-MM
        output_path = os.path.join(month_dir, f"{month_label}.csv")

        # Skip if already downloaded
        if os.path.exists(output_path):
            print(f"[{i}/{len(chunks)}] {month_label} — already exists, skipping")
            continue

        print(f"[{i}/{len(chunks)}] {month_label} — downloading...", end=" ", flush=True)

        try:
            download_chunk(symbol, chunk_start, chunk_end, api_key, download_dir, ["trades"])
        except Exception as e:
            print(f"download error: {e}")
            continue

        # Find files for this chunk
        pattern = os.path.join(download_dir, f"binance-futures_trades_*_{symbol}.csv.gz")
        all_files = sorted(glob.glob(pattern))
        chunk_files = [f for f in all_files
                       if chunk_start.replace("-", "") <= Path(f).stem.split("_")[2].replace("-", "")
                       < chunk_end.replace("-", "")]

        if not chunk_files:
            print("no data for this period")
            continue

        try:
            result = process_trade_files(chunk_files)
            result.to_csv(output_path, index=False)
            print(f"{len(result)} minute bars saved")
        except Exception as e:
            print(f"processing error: {e}")
            continue

        # Clean up raw files to save disk
        for f in chunk_files:
            os.remove(f)

        # Wait before next request (skip wait on last chunk)
        if i < len(chunks):
            print(f"  Waiting {WAIT_SECONDS}s before next download...")
            time.sleep(WAIT_SECONDS)

    print(f"\nTrades done! Files saved to {month_dir}/")


def download_and_process_funding(symbol: str, from_date: str, to_date: str,
                                 api_key: str, download_dir: str, output_dir: str):
    """Download funding rates month by month, save each as its own CSV."""
    chunks = day_chunks(from_date, to_date)
    month_dir = os.path.join(output_dir, "funding", symbol)
    os.makedirs(month_dir, exist_ok=True)

    print(f"\nDownloading {symbol} funding rates: {len(chunks)} months")
    print(f"Output: {month_dir}/YYYY-MM.csv")
    print(f"Waiting {WAIT_SECONDS}s between each month\n")

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        month_label = chunk_start[:7]
        output_path = os.path.join(month_dir, f"{month_label}.csv")

        if os.path.exists(output_path):
            print(f"[{i}/{len(chunks)}] {month_label} — already exists, skipping")
            continue

        print(f"[{i}/{len(chunks)}] {month_label} — downloading...", end=" ", flush=True)

        try:
            download_chunk(symbol, chunk_start, chunk_end, api_key, download_dir, ["derivative_ticker"])
        except Exception as e:
            print(f"download error: {e}")
            continue

        pattern = os.path.join(download_dir, f"binance-futures_derivative_ticker_*_{symbol}.csv.gz")
        all_files = sorted(glob.glob(pattern))
        chunk_files = [f for f in all_files
                       if chunk_start.replace("-", "") <= Path(f).stem.split("_")[3].replace("-", "")
                       < chunk_end.replace("-", "")]

        if not chunk_files:
            print("no data for this period")
            continue

        try:
            result = process_funding_files(chunk_files)
            result.to_csv(output_path, index=False)
            print(f"{len(result)} funding rate changes saved")
        except Exception as e:
            print(f"processing error: {e}")
            continue

        for f in chunk_files:
            os.remove(f)

        if i < len(chunks):
            print(f"  Waiting {WAIT_SECONDS}s before next download...")
            time.sleep(WAIT_SECONDS)

    print(f"\nFunding rates done! Files saved to {month_dir}/")


def download_both_by_day(symbol: str, from_date: str, to_date: str,
                          api_key: str, download_dir: str, output_dir: str):
    """Download trades + funding day by day, append into monthly CSV files."""
    chunks = day_chunks(from_date, to_date)
    trades_dir = os.path.join(output_dir, "trades", symbol)
    funding_dir = os.path.join(output_dir, "funding", symbol)
    os.makedirs(trades_dir, exist_ok=True)
    os.makedirs(funding_dir, exist_ok=True)

    # Track which days are already done (stored as a simple marker file per day)
    done_dir = os.path.join(output_dir, ".done", symbol)
    os.makedirs(done_dir, exist_ok=True)

    print(f"Downloading {symbol} trades + funding: {len(chunks)} days")
    print(f"Trades:  {trades_dir}/YYYY-MM.csv (appended daily)")
    print(f"Funding: {funding_dir}/YYYY-MM.csv (appended daily)")
    print(f"Waiting {WAIT_SECONDS}s between each day\n")

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        day_label = chunk_start  # YYYY-MM-DD
        month_label = chunk_start[:7]  # YYYY-MM
        done_marker = os.path.join(done_dir, f"{day_label}.done")

        if os.path.exists(done_marker):
            print(f"[{i}/{len(chunks)}] {day_label} — already done, skipping")
            continue

        print(f"[{i}/{len(chunks)}] {day_label}")

        trades_path = os.path.join(trades_dir, f"{month_label}.csv")
        funding_path = os.path.join(funding_dir, f"{month_label}.csv")

        # --- Trades ---
        print(f"  Trades: downloading...", end=" ", flush=True)
        try:
            download_chunk(symbol, chunk_start, chunk_end, api_key, download_dir, ["trades"])
            pattern = os.path.join(download_dir, f"binance-futures_trades_*_{symbol}.csv.gz")
            all_files = sorted(glob.glob(pattern))
            chunk_files = [f for f in all_files
                           if chunk_start.replace("-", "") <= Path(f).stem.split("_")[2].replace("-", "")
                           < chunk_end.replace("-", "")]
            if chunk_files:
                result = process_trade_files(chunk_files)
                # Append to monthly file
                write_header = not os.path.exists(trades_path)
                result.to_csv(trades_path, mode="a", header=write_header, index=False)
                print(f"{len(result)} minute bars")
                for f in chunk_files:
                    os.remove(f)
            else:
                print("no data")
        except Exception as e:
            print(f"error: {e}")

        # --- Funding ---
        print(f"  Funding: downloading...", end=" ", flush=True)
        try:
            download_chunk(symbol, chunk_start, chunk_end, api_key, download_dir, ["derivative_ticker"])
            pattern = os.path.join(download_dir, f"binance-futures_derivative_ticker_*_{symbol}.csv.gz")
            all_files = sorted(glob.glob(pattern))
            chunk_files = [f for f in all_files
                           if chunk_start.replace("-", "") <= Path(f).stem.split("_")[3].replace("-", "")
                           < chunk_end.replace("-", "")]
            if chunk_files:
                result = process_funding_files(chunk_files)
                write_header = not os.path.exists(funding_path)
                result.to_csv(funding_path, mode="a", header=write_header, index=False)
                print(f"{len(result)} funding rate entries")
                for f in chunk_files:
                    os.remove(f)
            else:
                print("no data")
        except Exception as e:
            print(f"error: {e}")

        # Mark this day as done
        Path(done_marker).touch()

        # Wait before next day
        if i < len(chunks):
            time.sleep(WAIT_SECONDS)

    # Merge all monthly files into one big file
    for data_type, data_dir in [("trades", trades_dir), ("funding", funding_dir)]:
        all_csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if all_csvs:
            merged = pd.concat([pd.read_csv(f) for f in all_csvs], ignore_index=True)
            merged_path = os.path.join(output_dir, f"{symbol}_{data_type}_all.csv")
            merged.to_csv(merged_path, index=False)
            print(f"\nMerged {data_type}: {merged_path} ({len(merged)} rows)")

    print(f"\nDone! Files saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Download Tardis trades & funding rates")
    parser.add_argument("--symbol", default="BTCUSDT", help="Trading pair (default: BTCUSDT)")
    parser.add_argument("--from", dest="from_date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--to", dest="to_date", required=True, help="End date exclusive (YYYY-MM-DD)")
    parser.add_argument("--data", choices=["trades", "funding", "all"], default="all",
                        help="What to download (default: all)")
    parser.add_argument("--download-dir", default="./tardis_data", help="Where to store raw CSVs")
    parser.add_argument("--output-dir", default="./output", help="Where to save result CSVs")
    parser.add_argument("--wait", type=int, default=60, help="Seconds to wait between months (default: 60)")
    args = parser.parse_args()

    global WAIT_SECONDS
    WAIT_SECONDS = args.wait

    api_key = get_api_key()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.download_dir, exist_ok=True)

    if args.data == "trades":
        download_and_process_trades(args.symbol, args.from_date, args.to_date,
                                    api_key, args.download_dir, args.output_dir)
    elif args.data == "funding":
        download_and_process_funding(args.symbol, args.from_date, args.to_date,
                                     api_key, args.download_dir, args.output_dir)
    else:
        download_both_by_day(args.symbol, args.from_date, args.to_date,
                              api_key, args.download_dir, args.output_dir)


if __name__ == "__main__":
    main()
