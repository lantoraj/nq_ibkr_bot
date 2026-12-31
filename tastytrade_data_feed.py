"""
Zero-Dependency Tastytrade DXLink Real-Time CME Futures Data Feed (NQ / MNQ / ES / MES).

Design goals:
- Stdlib HTTP + RFC 6455 TLS WebSocket + pandas/numpy only (NO `tastytrade` SDK dependency,
  saving ~100 MB RSS per container on memory-constrained VPS hosts).
- Streams real-time exchange-direct CME `Candle` bars (with OHLCV plus `bar_vwap`, `bid_volume`,
  and `ask_volume`) and L1 `Quote` bid/ask snapshots over DXLink COMPACT protocol.
- Maintains a persistent background daemon thread with automatic keepalive, proactive token
  refresh before expiration, reconnect backoff, and automatic contract-rollover restart.
- Never logs or prints OAuth secrets, access tokens, or DXLink quote tokens.
"""
from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

API_BASE_URL = "https://api.tastyworks.com"
API_VERSION = "20251101"
DXLINK_VERSION = "0.1-DXF-JS/0.3.0"
USER_AGENT = "nq-ibkr-bot/1.0"

CANDLE_FIELDS = [
    "eventSymbol",
    "eventFlags",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vwap",
    "bidVolume",
    "askVolume",
]
QUOTE_FIELDS = [
    "eventSymbol",
    "bidPrice",
    "askPrice",
    "bidSize",
    "askSize",
]

# dxFeed IndexedEvent REMOVE_EVENT bit
_EVENT_FLAG_REMOVE = 0x02

_INTERVAL_MAP = {
    "1": "1m",
    "1m": "1m",
    "1 min": "1m",
    "1 mins": "1m",
    "2": "2m",
    "2m": "2m",
    "2 min": "2m",
    "2 mins": "2m",
    "3": "3m",
    "3m": "3m",
    "3 min": "3m",
    "3 mins": "3m",
    "5": "5m",
    "5m": "5m",
    "5 min": "5m",
    "5 mins": "5m",
    "15": "15m",
    "15m": "15m",
    "15 min": "15m",
    "15 mins": "15m",
    "30": "30m",
    "30m": "30m",
    "30 min": "30m",
    "30 mins": "30m",
}

_BAR_COLS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "bar_vwap",
    "bid_volume",
    "ask_volume",
]


def _bar_size_to_dxlink_interval(bar_size: str) -> str:
    key = (bar_size or "2 mins").strip().lower()
    if key in _INTERVAL_MAP:
        return _INTERVAL_MAP[key]
    m = re.search(r"(\d+)", key)
    if m:
        return f"{int(m.group(1))}m"
    return "2m"


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s or s in ("NaN", "Infinity", "-Infinity", "null"):
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _round_to_tick(price: float, tick_size: float = 0.25) -> float:
    if tick_size <= 0:
        return price
    return round(round(price / tick_size) * tick_size, 4)


def ibkr_symbol_to_dxlink_symbol(
    local_symbol: Optional[str],
    base_symbol: str = "MNQ",
    ref_year: Optional[int] = None,
) -> str:
    """
    Convert an IBKR futures `localSymbol` (e.g. 'MNQH7', 'NQH7', 'MESH7', 'ESH7', 'MNQH27')
    to a dxFeed / DXLink CME futures symbol (e.g. '/MNQH27:XCME').
    Already-formatted DXLink symbols like '/MNQH27:XCME' are returned unchanged.
    """
    if local_symbol:
        raw = local_symbol.strip().upper()
        if raw.startswith("/") and ":" in raw:
            return raw
        if raw.startswith("/"):
            raw = raw[1:]
        m2 = re.match(r"^([A-Z]+)([FGHJKMNQUVXZ])(\d{2})$", raw)
        if m2:
            root, month_code, yy = m2.groups()
            return f"/{root}{month_code}{yy}:XCME"
        m1 = re.match(r"^([A-Z]+)([FGHJKMNQUVXZ])(\d)$", raw)
        if m1:
            root, month_code, year_digit = m1.groups()
            cur_year = ref_year if ref_year is not None else datetime.now(timezone.utc).year
            decade = (cur_year // 10) * 10
            full_year = decade + int(year_digit)
            if full_year < cur_year - 1:
                full_year += 10
            return f"/{root}{month_code}{full_year % 100:02d}:XCME"

    base = (base_symbol or "MNQ").strip().upper().lstrip("/")
    return f"/{base}:XCME"


def _parse_iso_utc(ts_str: str) -> datetime:
    s = ts_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class _DXLinkWebSocket:
    """Minimal zero-dependency RFC 6455 TLS WebSocket client for DXLink."""

    def __init__(self, url: str, timeout: float = 10.0) -> None:
        self.url = url
        self.timeout = timeout
        self.sock: Optional[ssl.SSLSocket] = None
        self._buf = bytearray()
        self._send_lock = threading.Lock()

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("wss", "ws"):
            raise ValueError(f"Unsupported DXLink URL scheme: {parsed.scheme!r}")
        host = parsed.hostname
        if not host:
            raise ValueError("Missing hostname in DXLink URL")
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self.timeout)
        if parsed.scheme == "wss":
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            self.sock = raw_sock  # type: ignore[assignment]
        self.sock.settimeout(self.timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = host if (parsed.scheme == "wss" and port == 443) or (parsed.scheme == "ws" and port == 80) else f"{host}:{port}"
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_hdr}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"User-Agent: {USER_AGENT}\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))

        raw = bytearray()
        while b"\r\n\r\n" not in raw:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("DXLink WebSocket closed during HTTP upgrade handshake")
            raw.extend(chunk)

        sep_idx = raw.index(b"\r\n\r\n") + 4
        header_text = raw[:sep_idx].decode("latin1", errors="ignore")
        self._buf = bytearray(raw[sep_idx:])
        status_line = header_text.splitlines()[0] if header_text else ""
        if " 101 " not in f"{status_line} ":
            raise ConnectionError(f"DXLink WebSocket handshake failed: {status_line}")

    def _send_frame(self, opcode: int, data: bytes) -> None:
        with self._send_lock:
            if self.sock is None:
                raise ConnectionError("DXLink WebSocket is not connected")
            mask = os.urandom(4)
            header = bytearray([0x80 | (opcode & 0x0F)])
            n = len(data)
            if n < 126:
                header.append(0x80 | n)
            elif n < 65536:
                header.append(0x80 | 126)
                header.extend(struct.pack("!H", n))
            else:
                header.append(0x80 | 127)
                header.extend(struct.pack("!Q", n))
            header.extend(mask)
            masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            self.sock.sendall(bytes(header) + masked)

    def send_json(self, payload: Dict[str, Any]) -> None:
        self._send_frame(0x1, json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    def _recv_exact(self, n: int) -> bytes:
        if self.sock is None:
            raise ConnectionError("DXLink WebSocket is not connected")
        while len(self._buf) < n:
            chunk = self.sock.recv(8192)
            if not chunk:
                raise ConnectionError("DXLink WebSocket closed while reading frame")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def recv_json(self) -> Optional[Dict[str, Any]]:
        """Read next complete text frame and decode JSON. Returns None on socket timeout."""
        frag_opcode: Optional[int] = None
        frag_buf = bytearray()
        while True:
            try:
                hdr = self._recv_exact(2)
            except (socket.timeout, TimeoutError):
                return None

            fin = (hdr[0] & 0x80) != 0
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                raise ConnectionError("DXLink WebSocket closed by remote peer")
            if opcode == 0x9:  # Ping -> Pong with matching payload
                try:
                    self._send_frame(0xA, payload)
                except Exception:
                    pass
                continue
            if opcode == 0xA:  # Pong
                continue

            if opcode == 0x0:  # Continuation
                frag_buf.extend(payload)
                if fin:
                    raw_text = frag_buf.decode("utf-8", errors="ignore")
                    frag_buf.clear()
                    frag_opcode = None
                    if raw_text:
                        return json.loads(raw_text)
                continue

            if opcode in (0x1, 0x2):
                if not fin:
                    frag_opcode = opcode
                    frag_buf = bytearray(payload)
                    continue
                if opcode == 0x1:
                    return json.loads(payload.decode("utf-8", errors="ignore"))
                continue

            if frag_opcode is None:
                continue

    def close(self) -> None:
        sock = self.sock
        self.sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass


def parse_dxlink_compact_events(msg_data: Any) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Parse DXLink COMPACT `FEED_DATA` payload into a list of `(event_type, field_dict)`.

    Supports both:
    - Flat format: `["Candle", [f0, f1, ..., fN, f0, f1, ...]]`
    - Nested format: `[["Candle", [...]], ["Quote", [...]]]`
    """
    out: List[Tuple[str, Dict[str, Any]]] = []
    if not isinstance(msg_data, list) or not msg_data:
        return out

    pairs: List[Tuple[str, List[Any]]] = []
    if isinstance(msg_data[0], str) and len(msg_data) >= 2 and isinstance(msg_data[1], list):
        pairs.append((msg_data[0], msg_data[1]))
    else:
        for item in msg_data:
            if isinstance(item, list) and len(item) >= 2 and isinstance(item[0], str) and isinstance(item[1], list):
                pairs.append((item[0], item[1]))

    for ev_type, values in pairs:
        if ev_type == "Candle":
            fields = CANDLE_FIELDS
        elif ev_type == "Quote":
            fields = QUOTE_FIELDS
        else:
            continue
        width = len(fields)
        if width == 0 or len(values) < width:
            continue
        n_rows = len(values) // width
        for i in range(n_rows):
            chunk = values[i * width : (i + 1) * width]
            out.append((ev_type, dict(zip(fields, chunk))))
    return out


class TastytradeDXLinkFeed:
    """
    Persistent zero-dependency real-time CME futures candle & L1 quote feed via Tastytrade DXLink.
    """

    def __init__(
        self,
        client_secret: str = "",
        refresh_token: str = "",
        tick_size: float = 0.25,
        lookback_days: int = 3,
        stale_timeout_sec: float = 120.0,
        max_bars: int = 2500,
        logger_name: str = "nq_ibkr_bot",
    ) -> None:
        self._client_secret = (client_secret or os.getenv("TASTYTRADE_CLIENT_SECRET", "")).strip()
        self._refresh_token = (refresh_token or os.getenv("TASTYTRADE_REFRESH_TOKEN", "")).strip()
        self.tick_size = float(tick_size)
        self.lookback_days = int(max(1, lookback_days))
        self.stale_timeout_sec = float(max(30.0, stale_timeout_sec))
        self.max_bars = int(max(200, max_bars))
        self._log = logging.getLogger(logger_name)

        self._lock = threading.Lock()
        self._candles: Dict[int, Dict[str, Any]] = {}
        self._quote: Optional[Dict[str, Any]] = None
        self._last_msg_mono: float = 0.0
        self._last_connected_mono: float = 0.0
        self._connected: bool = False
        self._last_error: str = ""

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._active_ws: Optional[_DXLinkWebSocket] = None
        self._active_dx_symbol: str = ""
        self._active_interval: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self._client_secret and self._refresh_token)

    @property
    def active_symbol(self) -> str:
        return self._active_dx_symbol

    @property
    def is_healthy(self) -> bool:
        with self._lock:
            if not self._connected or self._last_msg_mono <= 0.0:
                return False
            return (time.monotonic() - self._last_msg_mono) <= self.stale_timeout_sec

    def _fetch_dxlink_token(self) -> Tuple[str, str, datetime]:
        """Exchange refresh token for access token, then retrieve DXLink URL & quote token."""
        if not self.is_configured:
            raise RuntimeError("Tastytrade credentials are not configured")

        token_body = json.dumps(
            {
                "grant_type": "refresh_token",
                "client_secret": self._client_secret,
                "refresh_token": self._refresh_token,
            }
        ).encode("utf-8")
        req1 = urllib.request.Request(
            f"{API_BASE_URL}/oauth/token",
            data=token_body,
            method="POST",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Accept-Version": API_VERSION,
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req1, timeout=15) as resp:
                tok_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Tastytrade OAuth token request failed with HTTP {exc.code}") from None
        except Exception as exc:
            raise RuntimeError(f"Tastytrade OAuth token request failed: {type(exc).__name__}") from None

        access_token = tok_data.get("access_token")
        if not access_token:
            raise RuntimeError("Tastytrade OAuth response missing access_token")

        req2 = urllib.request.Request(
            f"{API_BASE_URL}/api-quote-tokens",
            method="GET",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
                "Accept-Version": API_VERSION,
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req2, timeout=15) as resp:
                qt_resp = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Tastytrade api-quote-tokens request failed with HTTP {exc.code}") from None
        except Exception as exc:
            raise RuntimeError(f"Tastytrade api-quote-tokens request failed: {type(exc).__name__}") from None

        qt_data = qt_resp.get("data", qt_resp)
        dxlink_url = qt_data.get("dxlink-url")
        quote_token = qt_data.get("token")
        expires_at_raw = qt_data.get("expires-at")
        if not dxlink_url or not quote_token:
            raise RuntimeError("Tastytrade api-quote-tokens response missing dxlink-url or token")

        if expires_at_raw:
            expires_at = _parse_iso_utc(str(expires_at_raw))
        else:
            expires_at = datetime.now(timezone.utc) + timedelta(hours=12)
        return str(dxlink_url), str(quote_token), expires_at

    def _ingest_events(self, events: List[Tuple[str, Dict[str, Any]]], target_sym: str) -> None:
        now_mono = time.monotonic()
        with self._lock:
            self._last_msg_mono = now_mono
            for ev_type, row in events:
                ev_sym = str(row.get("eventSymbol") or "")
                base_sym = ev_sym.split("{", 1)[0]
                if base_sym and base_sym != target_sym:
                    continue

                if ev_type == "Candle":
                    ts_val = _to_float(row.get("time"))
                    if ts_val is None:
                        continue
                    ts_ms = int(ts_val)
                    flags_val = _to_float(row.get("eventFlags"))
                    flags = int(flags_val) if flags_val is not None else 0
                    if flags & _EVENT_FLAG_REMOVE:
                        self._candles.pop(ts_ms, None)
                        continue

                    o = _to_float(row.get("open"))
                    h = _to_float(row.get("high"))
                    l = _to_float(row.get("low"))
                    c = _to_float(row.get("close"))
                    if o is None or h is None or l is None or c is None:
                        continue
                    if o <= 0.0 or h <= 0.0 or l <= 0.0 or c <= 0.0:
                        continue

                    vol = _to_float(row.get("volume"))
                    vwap = _to_float(row.get("vwap"))
                    bv = _to_float(row.get("bidVolume"))
                    av = _to_float(row.get("askVolume"))
                    self._candles[ts_ms] = {
                        "timestamp_ms": ts_ms,
                        "open": _round_to_tick(o, self.tick_size),
                        "high": _round_to_tick(h, self.tick_size),
                        "low": _round_to_tick(l, self.tick_size),
                        "close": _round_to_tick(c, self.tick_size),
                        "volume": float(vol) if vol is not None else 0.0,
                        "bar_vwap": float(vwap) if vwap is not None else None,
                        "bid_volume": float(bv) if bv is not None else None,
                        "ask_volume": float(av) if av is not None else None,
                    }
                    if len(self._candles) > self.max_bars:
                        excess = len(self._candles) - self.max_bars
                        for old_k in sorted(self._candles.keys())[:excess]:
                            self._candles.pop(old_k, None)

                elif ev_type == "Quote":
                    bid = _to_float(row.get("bidPrice"))
                    ask = _to_float(row.get("askPrice"))
                    bid_sz = _to_float(row.get("bidSize"))
                    ask_sz = _to_float(row.get("askSize"))
                    if bid is not None and ask is not None and bid > 0.0 and ask > 0.0:
                        self._quote = {
                            "bid_price": _round_to_tick(bid, self.tick_size),
                            "ask_price": _round_to_tick(ask, self.tick_size),
                            "bid_size": float(bid_sz) if bid_sz is not None else None,
                            "ask_size": float(ask_sz) if ask_sz is not None else None,
                            "updated_mono": now_mono,
                        }

    def _run_stream_loop(self, dx_sym: str, interval: str, stop_ev: threading.Event) -> None:
        backoff = 2.0
        candle_sub_sym = f"{dx_sym}{{={interval}}}"

        while not stop_ev.is_set():
            ws: Optional[_DXLinkWebSocket] = None
            try:
                dxlink_url, quote_token, expires_at = self._fetch_dxlink_token()
                refresh_before = expires_at - timedelta(minutes=10)
                ws = _DXLinkWebSocket(dxlink_url, timeout=10.0)
                ws.connect()
                self._active_ws = ws

                ws.send_json(
                    {
                        "type": "SETUP",
                        "channel": 0,
                        "keepaliveTimeout": 60,
                        "acceptKeepaliveTimeout": 60,
                        "version": DXLINK_VERSION,
                    }
                )

                last_ka = time.monotonic()
                backoff = 2.0

                while not stop_ev.is_set():
                    now_utc = datetime.now(timezone.utc)
                    if now_utc >= refresh_before:
                        self._log.info("Tastytrade DXLink quote token approaching expiry; rotating connection.")
                        break

                    now_mono = time.monotonic()
                    if (now_mono - last_ka) >= 25.0:
                        ws.send_json({"type": "KEEPALIVE", "channel": 0})
                        last_ka = now_mono

                    msg = ws.recv_json()
                    if msg is None:
                        continue

                    mtype = msg.get("type")
                    if mtype == "FEED_DATA":
                        events = parse_dxlink_compact_events(msg.get("data"))
                        if events:
                            self._ingest_events(events, dx_sym)
                        else:
                            with self._lock:
                                self._last_msg_mono = time.monotonic()
                    elif mtype == "KEEPALIVE":
                        with self._lock:
                            self._last_msg_mono = time.monotonic()
                    elif mtype == "SETUP":
                        ws.send_json({"type": "AUTH", "channel": 0, "token": quote_token})
                    elif mtype == "AUTH_STATE":
                        state = msg.get("state")
                        if state == "AUTHORIZED":
                            with self._lock:
                                self._connected = True
                                self._last_connected_mono = time.monotonic()
                                self._last_msg_mono = time.monotonic()
                                self._last_error = ""
                            ws.send_json(
                                {
                                    "type": "CHANNEL_REQUEST",
                                    "channel": 1,
                                    "service": "FEED",
                                    "parameters": {"contract": "AUTO"},
                                }
                            )
                            ws.send_json(
                                {
                                    "type": "CHANNEL_REQUEST",
                                    "channel": 3,
                                    "service": "FEED",
                                    "parameters": {"contract": "AUTO"},
                                }
                            )
                        elif state == "UNAUTHORIZED":
                            # Only treat as error if we already sent AUTH
                            continue
                    elif mtype == "CHANNEL_OPENED":
                        ch = msg.get("channel")
                        if ch == 1:
                            ws.send_json(
                                {
                                    "type": "FEED_SETUP",
                                    "channel": 1,
                                    "acceptAggregationPeriod": 0.5,
                                    "acceptDataFormat": "COMPACT",
                                    "acceptEventFields": {"Candle": CANDLE_FIELDS},
                                }
                            )
                            start_ms = int(
                                (datetime.now(timezone.utc) - timedelta(days=self.lookback_days)).timestamp() * 1000
                            )
                            ws.send_json(
                                {
                                    "type": "FEED_SUBSCRIPTION",
                                    "channel": 1,
                                    "add": [{"type": "Candle", "symbol": candle_sub_sym, "fromTime": start_ms}],
                                }
                            )
                        elif ch == 3:
                            ws.send_json(
                                {
                                    "type": "FEED_SETUP",
                                    "channel": 3,
                                    "acceptAggregationPeriod": 0.5,
                                    "acceptDataFormat": "COMPACT",
                                    "acceptEventFields": {"Quote": QUOTE_FIELDS},
                                }
                            )
                            ws.send_json(
                                {
                                    "type": "FEED_SUBSCRIPTION",
                                    "channel": 3,
                                    "add": [{"type": "Quote", "symbol": dx_sym}],
                                }
                            )
                    elif mtype == "ERROR":
                        err_msg = str(msg.get("message") or msg.get("error") or "unknown DXLink error")
                        with self._lock:
                            self._last_error = err_msg
                        self._log.warning("Tastytrade DXLink protocol error for %s: %s", dx_sym, err_msg)
                        break
                    elif mtype in ("FEED_CONFIG", "CHANNEL_CLOSED"):
                        with self._lock:
                            self._last_msg_mono = time.monotonic()

            except Exception as exc:
                if not stop_ev.is_set():
                    with self._lock:
                        self._last_error = str(exc)
                    self._log.warning("Tastytrade DXLink stream error (%s): %s; retrying in %.0fs", dx_sym, exc, backoff)
            finally:
                with self._lock:
                    self._connected = False
                if ws is not None:
                    ws.close()
                if self._active_ws is ws:
                    self._active_ws = None

            if not stop_ev.is_set():
                stop_ev.wait(timeout=backoff)
                backoff = min(30.0, backoff * 2.0)

    def _ensure_stream(self, dx_sym: str, interval: str) -> None:
        if (
            self._thread is not None
            and self._thread.is_alive()
            and self._active_dx_symbol == dx_sym
            and self._active_interval == interval
        ):
            return

        # Stop previous stream (e.g., on quarterly contract rollover)
        self.close()
        self._stop_event = threading.Event()
        with self._lock:
            self._candles.clear()
            self._quote = None
            self._connected = False
            self._last_msg_mono = 0.0
            self._last_error = ""
        self._active_dx_symbol = dx_sym
        self._active_interval = interval
        self._thread = threading.Thread(
            target=self._run_stream_loop,
            args=(dx_sym, interval, self._stop_event),
            name=f"dxlink-{dx_sym}",
            daemon=True,
        )
        self._thread.start()

    def fetch_bars(
        self,
        local_symbol: Optional[str] = "MNQH7",
        base_symbol: str = "MNQ",
        bar_size: str = "2 mins",
        n_bars: int = 1500,
    ) -> pd.DataFrame:
        """
        Return standardized UTC DataFrame (`timestamp, open, high, low, close, volume,
        bar_vwap, bid_volume, ask_volume`) including the currently forming candle as `iloc[-1]`.
        Raises RuntimeError when stream is unconfigured, stale, or still empty so callers fall back cleanly.
        """
        if not self.is_configured:
            raise RuntimeError("Tastytrade DXLink credentials missing")

        dx_sym = ibkr_symbol_to_dxlink_symbol(local_symbol, base_symbol=base_symbol)
        interval = _bar_size_to_dxlink_interval(bar_size)
        is_cold_start = (self._active_dx_symbol != dx_sym or self._active_interval != interval or self._thread is None or not self._thread.is_alive())
        self._ensure_stream(dx_sym, interval)

        if is_cold_start:
            deadline = time.monotonic() + 12.0
            last_cnt = 0
            last_growth_mono = time.monotonic()
            while time.monotonic() < deadline:
                now_m = time.monotonic()
                with self._lock:
                    cnt = len(self._candles)
                    err = self._last_error
                if cnt > last_cnt:
                    last_cnt = cnt
                    last_growth_mono = now_m
                # Wait briefly for dxFeed's initial backfill burst to finish (all ~2000 bars arrive in ~1s)
                if cnt >= min(1000, n_bars):
                    break
                if cnt >= 50 and (now_m - last_growth_mono) >= 0.8:
                    break
                if err and cnt == 0:
                    time.sleep(0.25)
                else:
                    time.sleep(0.15)

        now_mono = time.monotonic()
        with self._lock:
            n_have = len(self._candles)
            connected = self._connected
            age = (now_mono - self._last_msg_mono) if self._last_msg_mono > 0 else float("inf")
            last_err = self._last_error
            if n_have >= 10 and connected and age <= self.stale_timeout_sec:
                keys = sorted(self._candles.keys())[-max(10, int(n_bars)) :]
                rows = [self._candles[k] for k in keys]
            else:
                rows = []

        if not rows:
            raise RuntimeError(
                f"Tastytrade DXLink unavailable for {dx_sym} (connected={connected}, bars={n_have}, age={age:.1f}s, err={last_err or 'none'})"
            )

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
        return df[_BAR_COLS].sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    def get_latest_quote(self, max_age_sec: float = 60.0) -> Optional[Dict[str, Any]]:
        """Return latest live L1 bid/ask quote dict if fresh, else None."""
        now_mono = time.monotonic()
        with self._lock:
            if self._quote is None:
                return None
            age = now_mono - self._quote["updated_mono"]
            if age > max_age_sec:
                return None
            return {
                "bid_price": self._quote["bid_price"],
                "ask_price": self._quote["ask_price"],
                "bid_size": self._quote["bid_size"],
                "ask_size": self._quote["ask_size"],
                "age_sec": round(age, 2),
            }

    def close(self) -> None:
        """Stop background DXLink stream cleanly."""
        self._stop_event.set()
        ws = self._active_ws
        if ws is not None:
            ws.close()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._connected = False
