from prefect import task, flow
import subprocess
import sys
import argparse

from main import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# ==========================================
# TASKS : INSTALLATION
# ==========================================


@task
def install_dependencies_task():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


# ==========================================
# TASKS : SUIVI DU CODE
# ==========================================


# Formatage du code
@task
def format_code_task():
    subprocess.run(
        [sys.executable, "-m", "black", *FILES],
        check=True,
    )


# Qualité du code
@task
def quality_code_task():
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=88", *FILES],
        check=True,
    )


# Sécurité du code
@task
def security_code_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "--severity-level",
            "medium",
            *FILES,
        ],
        check=True,
    )


# Tests unitaires
@task
def unit_tests_task():
    subprocess.run(
        [sys.executable, "-m", "pytest", "test_model.py", "-v"],
        check=True,
    )


# ==========================================
# TASKS : MACHINE LEARNING
# ==========================================


@task
def prepare_data_task():
    return prepare_data()


@task
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task
def save_model_task(model):
    save_model(model)


@task
def load_model_task():
    return load_model()


@task
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ==========================================
# FLOWS
# ==========================================


# Flow : suivi du code
@flow(name="code")
def code_flow():

    format_code_task()

    quality_code_task()

    security_code_task()

    unit_tests_task()


# Flow : pipeline complet
@flow(name="all")
def all_flow():

    install_dependencies_task()

    code_flow()

    X_train, X_test, y_train, y_test, _, _ = prepare_data_task()

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    evaluate_model_task(model, X_test, y_test)


# Flow : entraînement
@flow(name="train")
def train_flow():

    X_train, _, y_train, _, _, _ = prepare_data_task()

    model = train_model_task(X_train, y_train)

    return model


# Flow : évaluation
@flow(name="evaluate")
def evaluate_flow():

    _, X_test, _, y_test, _, _ = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, X_test, y_test)


# ==========================================
# SCRIPT DE LANCEMENT
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
        ],
        required=True,
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()
