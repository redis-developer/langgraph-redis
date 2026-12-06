"""Development commands for this repository.

Run them from the repository root, for example ``poetry run python scripts.py
test-verbose -k ttl``. They are not installed with the package: the module is
not part of the wheel, so console scripts pointing here would only put broken
``test``, ``format`` and other executables on users' PATH.
"""

import subprocess
import sys


def format():
    subprocess.run(["isort", "./langgraph", "./tests/", "--profile", "black"], check=True)
    subprocess.run(["black", "./langgraph", "./tests/"], check=True)


def check_format():
    subprocess.run(["black", "--check", "./langgraph"], check=True)


def sort_imports():
    subprocess.run(["isort", "./langgraph", "./tests/", "--profile", "black"], check=True)


def check_sort_imports():
    subprocess.run(
        ["isort", "./langgraph", "--check-only", "--profile", "black"], check=True
    )


def check_lint():
    subprocess.run(["pylint", "--rcfile=.pylintrc", "./langgraph"], check=True)


def check_mypy():
    subprocess.run(["python", "-m", "mypy", "./langgraph"], check=True)


def test():
    test_cmd = ["python", "-m", "pytest", "--log-level=CRITICAL"]
    # Get any extra arguments passed to the script
    extra_args = sys.argv[1:]
    if extra_args:
        test_cmd.extend(extra_args)
    subprocess.run(test_cmd, check=True)


def test_verbose():
    test_cmd = ["python", "-m", "pytest", "-vv", "-s", "--log-level=CRITICAL"]
    # Get any extra arguments passed to the script
    extra_args = sys.argv[1:]
    if extra_args:
        test_cmd.extend(extra_args)
    subprocess.run(test_cmd, check=True)


def test_coverage():
    """Run tests with coverage reporting."""
    test_cmd = [
        "python", "-m", "pytest",
        "--cov=langgraph",
        "--cov-report=html",
        "--cov-report=term-missing",
        "--cov-report=xml",
        "--log-level=CRITICAL"
    ]
    # Get any extra arguments passed to the script
    extra_args = sys.argv[1:]
    if extra_args:
        test_cmd.extend(extra_args)
    subprocess.run(test_cmd, check=True)


def coverage_report():
    """Generate coverage report without running tests."""
    subprocess.run(["python", "-m", "coverage", "report"], check=True)


def coverage_html():
    """Generate HTML coverage report."""
    subprocess.run(["python", "-m", "coverage", "html"], check=True)
    print("Coverage HTML report generated in htmlcov/")


def find_dead_code():
    """Find dead code using vulture."""
    result = subprocess.run(
        ["python", "-m", "vulture", "langgraph", "--sort-by-size"],
        capture_output=True,
        text=True
    )

    if result.stdout:
        print("Dead code found:")
        print(result.stdout)
    else:
        print("No dead code found!")

    if result.stderr:
        print("Errors:")
        print(result.stderr)

    # Don't fail the build for dead code detection, just report
    return result.returncode


COMMANDS = {
    "format": format,
    "check-format": check_format,
    "sort-imports": sort_imports,
    "check-sort-imports": check_sort_imports,
    "check-lint": check_lint,
    "check-mypy": check_mypy,
    "test": test,
    "test-verbose": test_verbose,
    "test-coverage": test_coverage,
    "coverage-report": coverage_report,
    "coverage-html": coverage_html,
    "find-dead-code": find_dead_code,
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python scripts.py {{{','.join(COMMANDS)}}} [args...]")
    command = COMMANDS[sys.argv[1]]
    # The test commands pass sys.argv[1:] on to pytest, so drop the command name.
    del sys.argv[1]
    sys.exit(command())


if __name__ == "__main__":
    main()
