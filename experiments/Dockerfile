# One AI agent per container: see docs/TASKSET.md. It has the packages that the prompts promise, in the versions used for scoring.
FROM python:3.14
COPY requirements.txt .
RUN pip install -r requirements.txt
# RUN the command that installs your agent
