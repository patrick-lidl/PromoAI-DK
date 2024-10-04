# Databricks notebook source
# flake8: noqa
# type: ignore

import os
import sys
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

sys.path.insert(0, os.environ["BASE_PATH"])
sys.path.insert(0, os.environ["BASE_PATH"] + "/src")

from infrastructure_api.task_utils import run_pipelines
from py4j.protocol import Py4JJavaError

if __name__ == "__main__":
    current_pipeline = dbutils.widgets.get("pipeline")

    force_recache = False
    try:
        if dbutils.widgets.get("force_recache") == "true":
            force_recache = True
    except Py4JJavaError:
        pass

    try:
        if dbutils.widgets.get("no_cache") == "true":
            os.environ["LOAD_CACHE"] = "False"
    except Py4JJavaError:
        pass

    run_pipelines(
        pipelines=[current_pipeline],
        save_data_on_snowflake=True,
        force_recache=force_recache,
    )
