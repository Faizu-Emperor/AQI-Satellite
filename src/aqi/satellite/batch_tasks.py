"""Optional Earth Engine batch Export.image.toDrive tasks (GeoTIFF backup)."""

from __future__ import annotations

import time
from typing import Iterable

import ee


def start_image_export_tasks(
    exports: Iterable[dict],
    *,
    drive_folder: str,
    scale_m: float,
    max_started_per_batch: int,
    pause_sec: float,
) -> list[ee.batch.Task]:
    """
    Start Export.image.toDrive tasks in batches with pauses (quota-friendly).

    Each export dict: description, image (ee.Image), region (ee.Geometry).
    """
    tasks: list[ee.batch.Task] = []
    batch_count = 0
    for spec in exports:
        task = ee.batch.Export.image.toDrive(
            image=spec["image"],
            description=spec["description"][:100],
            folder=drive_folder,
            region=spec["region"],
            scale=scale_m,
            maxPixels=int(1e9),
            fileFormat="GeoTIFF",
        )
        task.start()
        tasks.append(task)
        batch_count += 1
        if batch_count >= max_started_per_batch:
            time.sleep(pause_sec)
            batch_count = 0
    return tasks


def wait_for_tasks(tasks: list[ee.batch.Task], *, poll_sec: float = 30.0) -> None:
    pending = list(tasks)
    while pending:
        still: list[ee.batch.Task] = []
        for task in pending:
            status = task.status()
            state = status.get("state")
            if state in ("COMPLETED", "SUCCEEDED"):
                continue
            if state in ("FAILED", "CANCELLED"):
                raise RuntimeError(f"EE export task failed: {status}")
            still.append(task)
        pending = still
        if pending:
            time.sleep(poll_sec)