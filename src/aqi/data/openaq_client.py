"""Minimal OpenAQ API v3 client with on-disk response cache."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

import requests


class OpenAQError(RuntimeError):
    pass


class OpenAQClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openaq.org/v3",
        cache_dir: Path | None = None,
        page_limit: int = 1000,
        timeout_sec: int = 60,
        pause_sec: float = 0.15,
        max_retries: int = 5,
        resume: bool = False,
        hours_server_error_retries: int | None = None,
    ) -> None:
        if not api_key:
            raise OpenAQError(
                "Missing OpenAQ API key. Set the OPENAQ_API_KEY environment variable "
                "(Colab: add it under Secrets)."
            )
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.page_limit = page_limit
        self.timeout_sec = timeout_sec
        self.pause_sec = pause_sec
        self.max_retries = max_retries
        self.resume = resume
        self.hours_server_error_retries = hours_server_error_retries
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": api_key})

    def _cache_path(self, key: str) -> Path | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _read_cache(self, key: str) -> list[dict[str, Any]] | None:
        path = self._cache_path(key)
        if not path or not path.is_file():
            return None
        if not self.resume:
            return None
        with path.open(encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("results", payload)

    def _write_cache(self, key: str, results: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> None:
        path = self._cache_path(key)
        if not path:
            return
        with path.open("w", encoding="utf-8") as f:
            json.dump({"meta": meta or {}, "results": results}, f)

    def _request_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        server_error_retries: int | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        default_backoff = [2, 4, 8, 16, 32]
        if server_error_retries is not None:
            max_attempts = server_error_retries + 1
            backoff_sec = default_backoff[:server_error_retries]
        else:
            max_attempts = 6
            backoff_sec = default_backoff
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            try:
                if self.pause_sec:
                    time.sleep(self.pause_sec)
                resp = self.session.get(url, params=params, timeout=self.timeout_sec)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = OpenAQError(f"OpenAQ HTTP {resp.status_code} for {url}")
                    if attempt < max_attempts - 1:
                        time.sleep(backoff_sec[min(attempt, len(backoff_sec) - 1)])
                        continue
                    raise last_err
                resp.raise_for_status()
                return resp.json()
            except requests.HTTPError as exc:
                last_err = exc
                status = exc.response.status_code if exc.response is not None else None
                if status in (429, None) or (status is not None and status >= 500):
                    if attempt < max_attempts - 1:
                        time.sleep(backoff_sec[min(attempt, len(backoff_sec) - 1)])
                        continue
                raise OpenAQError(f"OpenAQ request failed for {url}: {exc}") from exc
            except requests.RequestException as exc:
                last_err = exc
                if attempt < max_attempts - 1:
                    time.sleep(backoff_sec[min(attempt, len(backoff_sec) - 1)])
                    continue
        raise OpenAQError(f"OpenAQ request failed for {url}: {last_err}") from last_err

    def paginate(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        cache_key: str | None = None,
        server_error_retries: int | None = None,
    ) -> list[dict[str, Any]]:
        if cache_key:
            cached = self._read_cache(cache_key)
            if cached is not None:
                return cached

        params = dict(params or {})
        params.setdefault("limit", self.page_limit)
        page = 1
        all_results: list[dict[str, Any]] = []
        meta_last: dict[str, Any] = {}

        while True:
            params["page"] = page
            payload = self._request_json(path, params, server_error_retries=server_error_retries)
            meta_last = payload.get("meta", {})
            batch = payload.get("results") or []
            all_results.extend(batch)
            if len(batch) < params["limit"]:
                break
            page += 1

        if cache_key:
            self._write_cache(cache_key, all_results, meta_last)
        return all_results

    def locations_in_bbox(
        self,
        west: float,
        south: float,
        east: float,
        north: float,
        iso: str,
    ) -> list[dict[str, Any]]:
        bbox = f"{west},{south},{east},{north}"
        cache_key = f"locations_{iso}_{bbox.replace(',', '_')}"
        return self.paginate(
            "/locations",
            {"bbox": bbox, "iso": iso},
            cache_key=cache_key,
        )

    def location_sensors(self, location_id: int) -> list[dict[str, Any]]:
        cache_key = f"location_{location_id}_sensors"
        return self.paginate(f"/locations/{location_id}/sensors", cache_key=cache_key)

    def sensor_hours(
        self,
        sensor_id: int,
        datetime_from: str,
        datetime_to: str,
    ) -> list[dict[str, Any]]:
        cache_key = f"sensor_{sensor_id}_hours_{datetime_from}_{datetime_to}".replace(":", "-")
        return self.paginate(
            f"/sensors/{sensor_id}/hours",
            {"datetime_from": datetime_from, "datetime_to": datetime_to},
            cache_key=cache_key,
            server_error_retries=self.hours_server_error_retries,
        )


def pick_sensor(
    sensors: list[dict[str, Any]],
    aliases: set[str],
) -> dict[str, Any] | None:
    """Choose a sensor whose parameter name matches one of the aliases."""
    matches: list[dict[str, Any]] = []
    for sensor in sensors:
        param = sensor.get("parameter") or {}
        name = str(param.get("name", "")).strip().lower()
        display = str(param.get("displayName") or "").strip().lower()
        if name in aliases or display in aliases:
            matches.append(sensor)
    if not matches:
        return None
    # Prefer reference monitors when flagged on parent sensor object (rare here).
    return sorted(matches, key=lambda s: s.get("id", 0))[0]


def normalize_aliases(cfg_aliases: list[str]) -> set[str]:
    return {a.strip().lower() for a in cfg_aliases}