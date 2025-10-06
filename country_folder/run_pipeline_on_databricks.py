# Databricks notebook source
# INFO: Use this notebook as entry point to execute the PromoAI Pipeline on Databricks.
rtf_username = dbutils.secrets.get(scope="uapc-prj-kv-secret-scope", key="ArtifactoryTechUserName")
rtf_password = dbutils.secrets.get(scope="uapc-prj-kv-secret-scope", key="ArtifactoryTechUserApiKey")

%pip install plotly promoai infrastructure_api --index-url https://$rtf_username:$rtf_password@schwarzit.jfrog.io/artifactory/api/pypi/pypi/simple --extra-index-url https://$rtf_username:$rtf_password@schwarzit.jfrog.io/artifactory/api/pypi/xx-sit-uapc-cop-pypi-local/simple

dbutils.library.restartPython()

# COMMAND ----------

# Import and initialize plotly - corrected version
import plotly.offline as pyo
pyo.init_notebook_mode(connected=True)

# COMMAND ----------

import promoai
from infrastructure_api import load_configs

# COMMAND ----------

load_configs("pipelines")

# COMMAND ----------

import os
os.getenv("BASE_PATH")  # Verify this is sth. like '/Workspace/Users/eric_henri.fischer@lidl.com/<name_of_your_repo>'

# COMMAND ----------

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
    # Define here the Tasks/Pipelines you want to run. E.g., ['ProcessApt']
    pipeline_to_execute = ['Promo']
    run_pipelines(pipelines=pipeline_to_execute,
                  run_non_specified_parents=True,  # T/F: Force that all tasks are executed that are not specified but required by a task that is specified in 'pipeline_to_execute'
                  save_data_on_snowflake=True,  # T/F: Save data to Snowflake
                  force_recache=False,  # T/F: Force re-caching of data from Snowflake
                  setup_logging=False)
