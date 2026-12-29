"""Prefect deployments (Atelier 3, step 5): each flow is registered with its own schedule, in Tunis time.

    all        every night at 02:00   code checks + preparation + training + saving + evaluation
    train      every Monday at 03:00  retraining of the 18 models (new data added during the week)
    predict    every hour             predictions of the files in incoming/ + drift check
    code       no schedule            launched by the GitHub webhook (webhook_receiver.py) after each push
    evaluate, install, clean, test    no schedule: launched by hand (Run button or prefect deployment run)

Without timezone="Africa/Tunis", Prefect uses UTC and every run would start one hour late.

Terminal 1:  prefect server start
Terminal 2:  prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api" && python deploiement_prefect.py
Terminal 3:  prefect deployment ls  ·  prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_clean, flow_code, flow_evaluate, flow_install, flow_predict, flow_test
from pipeline_prefect import flow_train

TZ = "Africa/Tunis"


def deployments():
    return [
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[CronSchedule(cron="0 2 * * *", timezone=TZ)],
            tags=["mlops", "full-pipeline"],
        ),
        flow_train.to_deployment(
            name="ml-pipeline-train", schedules=[CronSchedule(cron="0 3 * * 1", timezone=TZ)], tags=["mlops", "train"]
        ),
        flow_predict.to_deployment(
            name="ml-pipeline-predict",
            schedules=[CronSchedule(cron="0 * * * *", timezone=TZ)],
            tags=["mlops", "predict"],
        ),
        flow_code.to_deployment(name="ml-pipeline-code", tags=["mlops", "code", "webhook"]),
        flow_evaluate.to_deployment(name="ml-pipeline-evaluate", tags=["mlops", "manual"]),
        flow_install.to_deployment(name="ml-pipeline-install", tags=["mlops", "manual"]),
        flow_clean.to_deployment(name="ml-pipeline-clean", tags=["mlops", "manual"]),
        flow_test.to_deployment(name="ml-pipeline-test", tags=["mlops", "manual"]),
    ]


if __name__ == "__main__":
    serve(*deployments())
