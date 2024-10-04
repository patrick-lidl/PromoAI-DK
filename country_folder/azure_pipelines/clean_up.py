import datetime

from infrastructure_api import DatabricksManager

if __name__ == "__main__":
    api_manager = DatabricksManager()

    for job in api_manager.list_jobs():
        days_since_created = (
            datetime.datetime.now() - datetime.datetime.fromtimestamp(job["created_time"] / 1000)
        ).days
        if ("qa_" in job["settings"]["name"]) and (days_since_created > 7):
            api_manager.delete_job(job)
            print(f"Deleted job {job['settings']['name']}")
