#DataRobotDeprecationWarning: `set_target` has been deprecated in `v3.0`, will be removed in `v4.0`. This method, 'set_target' is deprecated. Please use 'analyze_and_model' instead.
#project.set_target(**target_kwargs)


import inspect
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterable, List

import datarobot as dr

DATASET_PATH = "/home/notebooks/storage/DS_What_If_PopSales_Train_00.csv"
PROJECT_NAME_PREFIX = "TS-FD"

TARGET_NAME = "Sales"
SERIES_ID_COLUMN = "Product"
DATETIME_COLUMN = "Date"

KNOWN_IN_ADVANCE: Iterable[str] = (
    "Num_Locations_Available",
    "On_Duty_Sellers",
    "Promo_Event",
)

FEATURE_DERIVATION_WINDOW_START = -35
FEATURE_DERIVATION_WINDOW_END = 0
FORECAST_HORIZONS: List[int] = list(range(1, 14))

MAX_PARALLEL_PROJECTS = 4
AUTOPILOT_MODE = dr.AUTOPILOT_MODE.QUICK
CALENDAR_ID = None  # swap in your calendar ID if needed



def filter_kwargs(kwargs: Dict, callable_obj) -> Dict:
    allowed = set(inspect.signature(callable_obj).parameters)
    return {k: v for k, v in kwargs.items() if k in allowed and v is not None}


def optional_ts_defaults(distance: int) -> Dict:
    return {
        "forecast_window_interval": None,
        "windows_basis_unit": None,
        "default_to_known_in_advance": False,
        "default_to_do_not_derive": False,
        "calendar_id": CALENDAR_ID,
        "number_of_backtests": None,
        "backtests": None,
        "gap_duration": None,
        "validation_duration": None,
        "holdout_duration": None,
        "holdout_start_date": None,
        "holdout_end_date": None,
        "disable_holdout": None,
        "model_splits": None,
        "allow_partial_history_time_series_predictions": False,
        "unsupervised_mode": False,
        "unsupervised_type": None,
        "treat_as_exponential": None,
        "use_supervised_feature_reduction": None,
        "use_cross_series_features": None,
        "cross_series_group_by_columns": None,
        "periodicities": None,
        "feature_derivation_window_length": None,
        "average_replacement_delay": None,
        "differencing_method": None,
        "forecast_point_method": None,
        "forecast_window_alignment": None,
        "origin_timestamp_column": None,
        "windows_baseline_collections": None,
        "user_backtest_config_id": None,
        "blending_parameters": None,
        "metric_custom_loss": None,
    }


def build_partition_spec(distance: int) -> dr.DatetimePartitioningSpecification:
    feature_settings = [
        dr.FeatureSettings(feature_name=feature, known_in_advance=True)
        for feature in KNOWN_IN_ADVANCE
    ]

    spec_kwargs = {
        "datetime_partition_column": DATETIME_COLUMN,
        "use_time_series": True,
        "multiseries_id_columns": [SERIES_ID_COLUMN],
        "feature_derivation_window_start": FEATURE_DERIVATION_WINDOW_START,
        "feature_derivation_window_end": FEATURE_DERIVATION_WINDOW_END,
        "forecast_window_start": distance,
        "forecast_window_end": distance,
        "feature_settings": feature_settings,
    }

    spec_kwargs.update(optional_ts_defaults(distance))
    filtered = filter_kwargs(spec_kwargs, dr.DatetimePartitioningSpecification)
    return dr.DatetimePartitioningSpecification(**filtered)


def launch_ts_project(distance: int) -> Dict[str, str]:

    project = dr.Project.create(
        sourcedata=DATASET_PATH,
        project_name=f"{PROJECT_NAME_PREFIX}-{distance:02d}",
    )

    partition_spec = build_partition_spec(distance)

    target_kwargs = filter_kwargs(
        {
            "target": TARGET_NAME,
            "mode": AUTOPILOT_MODE,
            "partitioning_method": partition_spec,
            "worker_count": -1,
        },
        project.set_target,
    )
    project.set_target(**target_kwargs)

    return {
        "project_id": project.id,
        "project_name": project.project_name,
        "forecast_distance": distance,
    }


def run_all_projects() -> None:
    successes: List[Dict[str, str]] = []
    failures: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_PROJECTS) as executor:
        future_map = {
            executor.submit(launch_ts_project, distance): distance
            for distance in FORECAST_HORIZONS
        }

        for future in as_completed(future_map):
            distance = future_map[future]
            try:
                successes.append(future.result())
            except Exception as exc:
                failures.append({"forecast_distance": distance, "error": str(exc)})

    for record in sorted(successes, key=lambda r: r["forecast_distance"]):
        print(
            f"[OK] FD={record['forecast_distance']:02d} → "
            f"{record['project_name']} (id {record['project_id']})"
        )

    if failures:
        for record in failures:
            print(f"[FAIL] FD={record['forecast_distance']:02d}: {record['error']}")
        raise RuntimeError("One or more time-series projects failed; see log.")


if __name__ == "__main__":
    run_all_projects()
