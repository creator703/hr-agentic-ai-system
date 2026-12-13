"""Timezone-aware 'now' helpers.

The app stores naive ISO timestamps in the configured timezone (APP_TIMEZONE,
default Asia/Kolkata) instead of whatever timezone the server happens to use.
"""
import os
from datetime import date, datetime

from dotenv import load_dotenv

load_dotenv()


def _tzinfo():
    name = os.getenv("APP_TIMEZONE", "Asia/Kolkata")
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:  # missing tzdata or bad name -> fall back to system time
        return None


def now() -> datetime:
    tz = _tzinfo()
    value = datetime.now(tz) if tz else datetime.now()
    return value.replace(tzinfo=None)


def today() -> date:
    return now().date()


def now_iso() -> str:
    return now().isoformat(timespec="seconds")
