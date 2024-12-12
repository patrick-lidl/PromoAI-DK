# INFO: This file is only to be used when want to run the pipeline on your own laptop instead of Databricks.

# import promoai  # Either use the package or run directly from source files for development
from infrastructure_api import load_configs
from infrastructure_api.task_utils import run_pipelines

# flake8: noqa
# type: ignore

# load env variables
from dotenv import load_dotenv
load_dotenv()

# Uncomment if you have path issues with the python interpreter
# sys.path.insert(0, os.environ["BASE_PATH"])
# sys.path.insert(0, os.environ["BASE_PATH"] + "/src")

if __name__ == "__main__":
    load_configs("pipelines")

    run_pipelines(pipelines=['PromoPredictions'],  # Promo PromoPredictions
                  run_non_specified_parents=True,   # On local machine, set this to True if you execute the pipeline the first time in the given data/<date> folder
                  save_data_on_snowflake=False,
                  force_recache=False,
                  setup_logging=False)
