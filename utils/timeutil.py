from __future__ import annotations
import datetime
from bisect import bisect_left


def parse_date(date_str: str) -> datetime.datetime:
    """Parse common ISO formats with or without 'Z', return UTC-aware datetime."""
    formats = [
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",
    ]
    for fmt in formats:
        try:
            dt = datetime.datetime.strptime(date_str, fmt)
            return dt.replace(tzinfo=datetime.timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Could not parse date string: {date_str}")


def prepare_train_list(train_metas_map):
    """Return (sorted_filenames, sorted_dates) by ascending post_date."""
    train_list = []
    for filename, meta in train_metas_map.items():
        post_date_str = meta.get("post_date")
        if not post_date_str:
            raise KeyError(f"Training sample '{filename}' missing 'post_date'.")
        post_date = parse_date(post_date_str)
        train_list.append((post_date, filename))
    train_list.sort()
    sorted_train_dates = [item[0] for item in train_list]
    sorted_train_filenames = [item[1] for item in train_list]
    return sorted_train_filenames, sorted_train_dates


def find_earlier_train_samples(sorted_train_filenames, sorted_train_dates, target_date):
    """Return all training filenames earlier than target_date (with small safety margin)."""
    index = bisect_left(sorted_train_dates, target_date)
    if index <= 3:
        return sorted_train_filenames
    return sorted_train_filenames[:index]
