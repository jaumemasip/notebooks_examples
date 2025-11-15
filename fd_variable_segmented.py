import inspect
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterable, List, Optional

import datarobot as dr

#DATASET_PATH = "/home/notebooks/storage/DS_What_If_PopSales_Train_00.csv"
CATALOG_DATASET_ID = "66a88f96a22097479a75a6a4"

PROJECT_NAME_PREFIX = "TS-FD"

TARGET_NAME = "SalesQty"
SERIES_ID_COLUMN = "seriesID"
DATETIME_COLUMN = "Date"
SEGMENT_COLUMN = "Cat"

KNOWN_IN_ADVANCE: Iterable[str] = (
    "FrontPg",
    "OnDisplay",
    "WeekNbr",
)

FEATURE_DERIVATION_WINDOW_START = -35
FEATURE_DERIVATION_WINDOW_END = 0

FORECAST_HORIZONS: List[int] = list(range(1, 7))
MAX_PARALLEL_PROJECTS = 4
AUTOPILOT_MODE = dr.AUTOPILOT_MODE.QUICK
CALENDAR_ID = None  # replace with actual calendar ID if you have one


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


def create_segmentation_task(project: dr.Project) -> Optional[str]:
    segmentation_cls = getattr(dr, "SegmentationTask", None)
    if segmentation_cls is None:
        raise RuntimeError("SegmentationTask is not available in this SDK version.")

    seg_kwargs = {
        "project_id": project.id,
        "target": TARGET_NAME,
        "use_time_series": True,
        "datetime_partition_column": DATETIME_COLUMN,
        "multiseries_id_columns": [SERIES_ID_COLUMN],
        "user_defined_segment_id_columns": [SEGMENT_COLUMN],
    }

    filtered = filter_kwargs(seg_kwargs, segmentation_cls.create)
    result = segmentation_cls.create(**filtered)

    completed_jobs = []
    if isinstance(result, dict):
        completed_jobs = result.get("completedJobs", [])
        failed_jobs = result.get("failedJobs", [])
        if not completed_jobs and failed_jobs:
            raise RuntimeError(
                "Segmentation task failed: {}".format(
                    "; ".join(str(job) for job in failed_jobs)
                )
            )

    if not completed_jobs:
        return None

    segmentation_task = completed_jobs[0]
    return getattr(segmentation_task, "id", None)


# HERE ARE THE NEW LINES OF CODE TO CREATE A PROJECT FROM A DATASET IN THE DATAROBOT AI CATALOG
def build_project_name(distance: int, segment_column: str) -> str:
    return f"{PROJECT_NAME_PREFIX}-{distance:02d}-SEG-{segment_column}"
    
def create_project_from_catalog(distance: int) -> dr.Project:
    project_name = build_project_name(distance, SEGMENT_COLUMN)

    create_kwargs = filter_kwargs(
        {
            "dataset_id": CATALOG_DATASET_ID,
            "project_name": project_name,
        },
        dr.Project.create_from_dataset,
    )
    return dr.Project.create_from_dataset(**create_kwargs)



def launch_ts_project(distance: int) -> Dict[str, str]:

    #project = dr.Project.create(
    #    sourcedata=DATASET_PATH,
    #    project_name=f"{PROJECT_NAME_PREFIX}-{distance:02d}",
    #)

    ## CHANGE HERE - Project is created not from a dataset stored in the file management system of the notebook
    ## Instead: Project is triggered from a Dataset of the AI Catalog
    project = create_project_from_catalog(distance)

    
    segmentation_task_id = create_segmentation_task(project)
    partition_spec = build_partition_spec(distance)

    if segmentation_task_id is None:
        raise RuntimeError(
            "Segmentation task did not return an id; segmented modeling cannot proceed."
        )

    analyze_kwargs = filter_kwargs(
        {
            "target": TARGET_NAME,
            "mode": AUTOPILOT_MODE,
            "partitioning_method": partition_spec,
            "segmentation_task_id": segmentation_task_id,
            "worker_count": -1,
        },
        project.analyze_and_model,
    )
    project.analyze_and_model(**analyze_kwargs)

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

