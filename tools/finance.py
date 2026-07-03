"""Finance tools for NEXUS v5.

Exposes four voice-friendly tools backed by the ``yfinance`` library (which
reads Yahoo Finance's public market data, no API key required):

* ``stock_price``     - latest price and day change for one stock/ETF/index.
* ``compare_stocks``  - side-by-side price and day change for two tickers.
* ``crypto_price``    - latest price and day change for a cryptocurrency.
* ``market_summary``  - a quick read on the major US indices.

``yfinance`` is imported lazily inside each function so a missing dependency
only disables these tools and never breaks NEXUS startup. Every tool catches
its own exceptions and returns a short spoken-friendly string; nothing ever
raises out of a tool.
"""
from __future__ import annotations

from core.registry import tool
from core.context import ctx
from core.logger import get_logger

log = get_logger(__name__)

# Friendly names for the major US indices used by market_summary().
_INDICES = [
    ("^GSPC", "the S&P 500"),
    ("^DJI", "the Dow Jones"),
    ("^IXIC", "the Nasdaq"),
]

# Common spoken / shorthand crypto names mapped to Yahoo's "<COIN>-USD" tickers.
_CRYPTO_ALIASES = {
    "BTC": "BTC-USD",
    "BITCOIN": "BTC-USD",
    "ETH": "ETH-USD",
    "ETHER": "ETH-USD",
    "ETHEREUM": "ETH-USD",
    "DOGE": "DOGE-USD",
    "DOGECOIN": "DOGE-USD",
    "SOL": "SOL-USD",
    "SOLANA": "SOL-USD",
    "XRP": "XRP-USD",
    "RIPPLE": "XRP-USD",
    "ADA": "ADA-USD",
    "CARDANO": "ADA-USD",
    "BNB": "BNB-USD",
    "LTC": "LTC-USD",
    "LITECOIN": "LTC-USD",
    "MATIC": "MATIC-USD",
    "POLYGON": "MATIC-USD",
    "DOT": "DOT-USD",
    "POLKADOT": "DOT-USD",
    "AVAX": "AVAX-USD",
    "AVALANCHE": "AVAX-USD",
    "SHIB": "SHIB-USD",
    "TRX": "TRX-USD",
    "TRON": "TRX-USD",
    "USDT": "USDT-USD",
    "TETHER": "USDT-USD",
    "USDC": "USDC-USD",
}


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _import_yf():
    """Return the ``yfinance`` module, or ``None`` if it isn't installed."""
    try:
        import yfinance as yf  # noqa: WPS433 - intentional lazy import
        return yf
    except Exception as e:  # noqa: BLE001
        log.error("yfinance import failed: %s", e)
        return None


def _clean_symbol(symbol) -> str:
    """Normalise a user-supplied ticker into an uppercase Yahoo symbol."""
    if symbol is None:
        return ""
    text = str(symbol).strip().upper()
    # Drop a leading "$" people often speak/write before tickers (e.g. $AAPL).
    if text.startswith("$"):
        text = text[1:].strip()
    return text


def _resolve_crypto(symbol) -> str:
    """Map a spoken/shorthand crypto name to a Yahoo '<COIN>-USD' ticker."""
    text = _clean_symbol(symbol)
    if not text:
        return ""
    # Already a Yahoo crypto pair like "BTC-USD"? Use it as-is.
    if "-" in text:
        return text
    alias = _CRYPTO_ALIASES.get(text)
    if alias:
        return alias
    # Unknown coin: assume a USD pair on Yahoo Finance.
    return f"{text}-USD"


def _fmt_money(value) -> str:
    """Format a price for speech: thousands separators, sensible precision."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "an unknown amount"
    if num == 0:
        return "0"
    absnum = abs(num)
    if absnum >= 1000:
        return f"{num:,.0f}"
    if absnum >= 1:
        return f"{num:,.2f}"
    if absnum >= 0.01:
        return f"{num:.4f}"
    # Tiny prices (e.g. meme coins): keep more significant digits.
    return f"{num:.8f}".rstrip("0").rstrip(".")


def _move_phrase(pct) -> str:
    """Return an 'up/down X.XX percent' phrase, or 'flat' when unchanged."""
    try:
        p = float(pct)
    except (TypeError, ValueError):
        return "with an unknown change"
    if abs(p) < 0.005:
        return "flat on the day"
    direction = "up" if p > 0 else "down"
    return f"{direction} {abs(p):.2f} percent on the day"


def _quote(yf, symbol: str):
    """Return ``(name, price, prev_close, currency)`` for ``symbol``.

    Pulls fast_info / info first and falls back to recent history so it keeps
    working even when one Yahoo endpoint is flaky. Returns ``None`` if no usable
    price could be found.
    """
    ticker = yf.Ticker(symbol)

    price = None
    prev = None
    currency = ""
    name = symbol

    # 1) fast_info: lightweight, no extra request in most cases.
    try:
        fi = ticker.fast_info
        price = _num(_fi_get(fi, "last_price"))
        prev = _num(_fi_get(fi, "previous_close"))
        currency = (_fi_get(fi, "currency") or "") or currency
    except Exception:  # noqa: BLE001
        pass

    # 2) info: richer (display name, currency), but slower / sometimes blocked.
    info = {}
    try:
        info = ticker.info or {}
    except Exception:  # noqa: BLE001
        info = {}
    if info:
        name = (
            info.get("shortName")
            or info.get("longName")
            or info.get("displayName")
            or name
        )
        if price is None:
            price = _num(
                info.get("regularMarketPrice")
                or info.get("currentPrice")
                or info.get("regularMarketPreviousClose")
            )
        if prev is None:
            prev = _num(info.get("regularMarketPreviousClose") or info.get("previousClose"))
        if not currency:
            currency = info.get("currency") or ""

    # 3) Last resort: recent daily history.
    if price is None or prev is None:
        try:
            hist = ticker.history(period="5d", interval="1d")
            closes = [c for c in list(hist.get("Close", [])) if _num(c) is not None]
            if closes:
                if price is None:
                    price = _num(closes[-1])
                if prev is None and len(closes) >= 2:
                    prev = _num(closes[-2])
                elif prev is None:
                    prev = _num(closes[-1])
        except Exception:  # noqa: BLE001
            pass

    if price is None:
        return None
    if prev is None:
        prev = price
    return name, price, prev, (currency or "USD")


def _fi_get(fast_info, key):
    """Read a key from a yfinance fast_info object (dict-like or attr-like)."""
    try:
        # Newer yfinance exposes mapping access.
        if key in fast_info:  # type: ignore[operator]
            return fast_info[key]
    except Exception:  # noqa: BLE001
        pass
    return getattr(fast_info, key, None)


def _num(value):
    """Coerce ``value`` to float, returning None for NaN / garbage."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN check
        return None
    return num


def _pct_change(price, prev) -> float:
    """Percent change from ``prev`` to ``price`` (0.0 if prev is unusable)."""
    p = _num(price)
    pv = _num(prev)
    if p is None or pv is None or pv == 0:
        return 0.0
    return (p - pv) / pv * 100.0


def _currency_word(currency: str) -> str:
    """Turn a currency code into a short spoken word ('' for plain numbers)."""
    code = (currency or "").upper()
    return {
        "USD": "dollars",
        "INR": "rupees",
        "EUR": "euros",
        "GBP": "pounds",
        "JPY": "yen",
        "CAD": "Canadian dollars",
        "AUD": "Australian dollars",
    }.get(code, code)


def _describe(name: str, price, prev, currency: str) -> str:
    """Build a 'NAME is at PRICE WORD, up/down X percent' clause."""
    pct = _pct_change(price, prev)
    word = _currency_word(currency)
    money = _fmt_money(price)
    amount = f"{money} {word}".strip() if word else money
    return f"{name} is at {amount}, {_move_phrase(pct)}"


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool(
    name="stock_price",
    description=(
        "Get the latest price and day change for a stock, ETF or market index "
        "by ticker symbol (for example AAPL, TSLA, MSFT, SPY). Returns a short "
        "spoken summary."
    ),
    parameters={
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "Ticker symbol, e.g. 'AAPL', 'TSLA' or 'MSFT'.",
            }
        },
        "required": ["symbol"],
    },
)
def stock_price(symbol=None):
    try:
        sym = _clean_symbol(symbol)
        if not sym:
            return "Which stock would you like? Please give me a ticker symbol."

        yf = _import_yf()
        if yf is None:
            return "Stock quotes need the yfinance library. Please run: pip install yfinance."

        quote = _quote(yf, sym)
        if quote is None:
            return f"Sorry, I couldn't find a price for {sym}."
        name, price, prev, currency = quote
        return _describe(name, price, prev, currency) + "."
    except Exception as e:  # noqa: BLE001
        log.error("stock_price failed: %s", e)
        return "Sorry, I couldn't get that stock price right now."


@tool(
    name="compare_stocks",
    description=(
        "Compare two stocks by ticker symbol: shows each one's latest price and "
        "day change, and which had the bigger move. Example: AAPL vs MSFT."
    ),
    parameters={
        "type": "object",
        "properties": {
            "symbol1": {
                "type": "string",
                "description": "First ticker symbol, e.g. 'AAPL'.",
            },
            "symbol2": {
                "type": "string",
                "description": "Second ticker symbol, e.g. 'MSFT'.",
            },
        },
        "required": ["symbol1", "symbol2"],
    },
)
def compare_stocks(symbol1=None, symbol2=None):
    try:
        s1 = _clean_symbol(symbol1)
        s2 = _clean_symbol(symbol2)
        if not s1 or not s2:
            return "Please give me two ticker symbols to compare."

        yf = _import_yf()
        if yf is None:
            return "Stock quotes need the yfinance library. Please run: pip install yfinance."

        q1 = _quote(yf, s1)
        q2 = _quote(yf, s2)
        if q1 is None and q2 is None:
            return f"Sorry, I couldn't find prices for {s1} or {s2}."
        if q1 is None:
            return f"Sorry, I couldn't find a price for {s1}."
        if q2 is None:
            return f"Sorry, I couldn't find a price for {s2}."

        n1, p1, pv1, c1 = q1
        n2, p2, pv2, c2 = q2
        part1 = _describe(n1, p1, pv1, c1)
        part2 = _describe(n2, p2, pv2, c2)

        pct1 = _pct_change(p1, pv1)
        pct2 = _pct_change(p2, pv2)
        if abs(pct1 - pct2) < 0.01:
            verdict = "Both are moving about the same today."
        elif pct1 > pct2:
            verdict = f"{n1} is outperforming {n2} today."
        else:
            verdict = f"{n2} is outperforming {n1} today."

        return f"{part1}. {part2}. {verdict}"
    except Exception as e:  # noqa: BLE001
        log.error("compare_stocks failed: %s", e)
        return "Sorry, I couldn't compare those stocks right now."


@tool(
    name="crypto_price",
    description=(
        "Get the latest price and day change for a cryptocurrency. Accepts a "
        "coin name or symbol like 'bitcoin', 'BTC', 'ETH' or 'dogecoin'. "
        "Returns a short spoken summary in US dollars."
    ),
    parameters={
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "Coin name or ticker, e.g. 'bitcoin', 'BTC', 'ETH'.",
            }
        },
        "required": ["symbol"],
    },
)
def crypto_price(symbol=None):
    try:
        if symbol is None or not str(symbol).strip():
            return "Which coin would you like? For example bitcoin or ethereum."

        pair = _resolve_crypto(symbol)
        if not pair:
            return "Which coin would you like? For example bitcoin or ethereum."

        yf = _import_yf()
        if yf is None:
            return "Crypto quotes need the yfinance library. Please run: pip install yfinance."

        quote = _quote(yf, pair)
        if quote is None:
            spoken = _clean_symbol(symbol)
            return f"Sorry, I couldn't find a price for {spoken}."
        name, price, prev, currency = quote
        # yfinance names crypto like "Bitcoin USD"; that reads fine for voice.
        return _describe(name, price, prev, currency or "USD") + "."
    except Exception as e:  # noqa: BLE001
        log.error("crypto_price failed: %s", e)
        return "Sorry, I couldn't get that crypto price right now."


@tool(
    name="market_summary",
    description=(
        "Get a quick summary of how the major US stock markets are doing today "
        "(the S&P 500, Dow Jones and Nasdaq), with each index's day change."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def market_summary():
    try:
        yf = _import_yf()
        if yf is None:
            return "Market data needs the yfinance library. Please run: pip install yfinance."

        parts: list[str] = []
        for sym, label in _INDICES:
            quote = _quote(yf, sym)
            if quote is None:
                continue
            _name, price, prev, _currency = quote
            pct = _pct_change(price, prev)
            parts.append(f"{label} is at {_fmt_money(price)}, {_move_phrase(pct)}")

        if not parts:
            return "Sorry, I couldn't get the market summary right now."
        return "Here's the market. " + ". ".join(parts) + "."
    except Exception as e:  # noqa: BLE001
        log.error("market_summary failed: %s", e)
        return "Sorry, I couldn't get the market summary right now."
