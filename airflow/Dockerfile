FROM apache/airflow:3.4.0-python3.12

COPY --chown=airflow:root database_uri.py /opt/airflow/database_uri.py
COPY --chown=airflow:root start.py /opt/airflow/start.py

CMD ["python", "/opt/airflow/start.py"]
