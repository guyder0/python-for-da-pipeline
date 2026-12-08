import json
import os
import subprocess
from pathlib import Path


username = os.environ["AIRFLOW_ADMIN_USER"]
password_file = Path("/tmp/airflow_passwords.json")
password_file.write_text(json.dumps({username: os.environ["AIRFLOW_ADMIN_PASSWORD"]}))
os.environ["AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS"] = f"{username}:admin"
os.environ["AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE"] = str(password_file)


def finish_previous_runs():
    from airflow.models import DagRun
    from airflow.utils.session import create_session
    from airflow.utils.state import DagRunState, State, TaskInstanceState

    with create_session() as session:
        runs = session.query(DagRun).filter(
            DagRun.dag_id == "reviews", DagRun.state.in_(State.unfinished_dr_states),
        ).all()
        for run in runs:
            for task in run.get_task_instances(session=session):
                if task.state not in State.finished:
                    task.set_state(TaskInstanceState.FAILED, session=session)
            run.state = DagRunState.FAILED
        print(f"Closed {len(runs)} unfinished reviews DAG runs", flush=True)


if __name__ == "__main__":
    subprocess.run(["airflow", "db", "migrate"], check=True)
    finish_previous_runs()
    subprocess.run(["airflow", "dags", "reserialize"], check=True)
    os.execvp("airflow", ["airflow", "standalone"])
