# Multi-Output Project
# - Spawns one DataRobot project per target; other targets stay as features for chained-style learning.
# - Runs projects in parallel with a configurable worker pool
# - Earlier targets act as autoregressive features; later ones are excluded to prevent leakage.

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import datarobot as dr

DATASET_PATH ="/home/notebooks/storage/data.csv"

TARGET_COLUMNS: List[str] = [
    "P0",
    "P10",
    "P20",
    "P30",
    "P40",
    "P50",
    "P60",
    "P70",
    "P80",
    "P90",
    "P100",
]

FEATURE_COLUMNS: List[str] = [
    "Budget Owner",
    "GlobalCategory",
    "Where",
    "Why",
    "TPC_Size",
    "Duration(Month)"
]

AUTOPILOT_MODE = dr.AUTOPILOT_MODE.QUICK
MAX_PARALLEL_PROJECTS = 4


def launch_project(target: str) -> Dict[str, str]:

    idx = TARGET_COLUMNS.index(target)
    permitted_targets = TARGET_COLUMNS[:idx]  # only earlier targets
    feature_columns = permitted_targets + FEATURE_COLUMNS

    project = dr.Project.create(
        sourcedata=DATASET_PATH,
        project_name=f"MultiOutput-{target}-autoregressive",
    )

    feature_list = project.create_featurelist(
        name=f"Features_for_{target}",
        features=feature_columns,
    )

    project.set_target(
        target=target,
        mode=AUTOPILOT_MODE,
        featurelist_id=feature_list.id,
    )

    return {
        "project_id": project.id,
        "project_name": project.project_name,
        "target": target,
    }


def run_all_targets() -> None:
    successes: List[Dict[str, str]] = []
    failures: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_PROJECTS) as executor:
        future_map = {
            executor.submit(launch_project, target): target for target in TARGET_COLUMNS
        }
        for future in as_completed(future_map):
            target = future_map[future]
            try:
                successes.append(future.result())
            except Exception as exc:
                failures.append({"target": target, "error": str(exc)})

    for record in successes:
        print(
            f"[OK] {record['target']} → project `{record['project_name']}` "
            f"(id {record['project_id']})"
        )

    if failures:
        for record in failures:
            print(f"[FAIL] {record['target']}: {record['error']}")
        raise RuntimeError("One or more target projects failed; see log.")


if __name__ == "__main__":
    run_all_targets()
