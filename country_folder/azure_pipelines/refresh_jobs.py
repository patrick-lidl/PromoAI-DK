import os

from infrastructure_api import DatabricksManager
from infrastructure_api.config_manager import load_configs

if __name__ == "__main__":
    api_manager = DatabricksManager()
    stage = "PROD"

    try:
        print(os.listdir())
        cluster_configs = load_configs("clusters")["train"]
        pipeline_configs = load_configs("pipelines", extras=False)
        jobs = load_configs("jobs", extras=False)
    except:
        print("failure")
        print(os.listdir(".."))
        os.environ["BASE_PATH"] = ".."
        cluster_configs = load_configs("clusters")["train"]
        pipeline_configs = load_configs("pipelines", extras=False)
        jobs = load_configs("jobs", extras=False)


    api_manager.create_jobs_with_cluster(
        stage=stage, jobs=jobs, cluster_configs=cluster_configs, pipeline_configs=pipeline_configs
    )
