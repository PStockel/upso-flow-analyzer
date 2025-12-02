"""Script to compare code coverage between current and base branches in a markdown report."""

import json
import os
import sys
from pathlib import Path


def get_coverage_percentage(path):
    """Reads the coverage percentage from a coverage.json file."""
    try:
        if not path.exists():
            return None
        with open(path) as f:
            data = json.load(f)
            return round(data["totals"]["percent_covered"], 2)
    except Exception as e:
        print(f"Error reading {path}: {e}", file=sys.stderr)
        return None


def extract_text_report(path):
    """Extracts relevant coverage table from coverage report."""
    content = []
    try:
        if not path.exists():
            return "Log file not found."

        with open(path) as f:
            print_lines = False
            for line in f:
                # Start printing lines after table header
                if line.strip().startswith("Name") or line.strip().startswith("File"):
                    print_lines = True
                if print_lines:
                    content.append(line)
        return "".join(content)
    except Exception:
        return "Error reading log file."


def main():
    """Main function to compare coverage and generate markdown report."""
    current_cov_path = Path("results/coverage.json")
    base_cov_path = Path("results-base/coverage.json")
    text_log_path = Path("pytest-coverage.txt")
    output_file = Path("coverage-summary.md")

    target_branch = os.environ.get("TARGET_BRANCH", "Base Branch")

    current_cov = get_coverage_percentage(current_cov_path)
    base_cov = get_coverage_percentage(base_cov_path)

    print(f"Current Coverage: {current_cov}")
    print(f"Base Coverage: {base_cov}")

    # Generate Markdown Report
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("## 📊 Code Coverage Report\n\n")

        if current_cov is not None:
            f.write(f"| Current | {target_branch} | Difference |\n")
            f.write("| :---: | :---: | :---: |\n")

            base_str = "n/a"
            diff_str = "n/a"

            if base_cov is not None:
                base_str = f"{base_cov}%"
                diff = round(current_cov - base_cov, 2)

                if diff > 0:
                    diff_str = f"**+{diff}%** 🟢"
                elif diff < 0:
                    diff_str = f"**{diff}%** 🔴"
                else:
                    diff_str = "±0% ⚪"

            f.write(f"| **{current_cov}%** | {base_str} | {diff_str} |\n\n")

            if base_cov is not None and current_cov < base_cov:
                diff_val = abs(round(current_cov - base_cov, 2))
                f.write(f"> ⚠️ **Warning:** Coverage decreased by {diff_val}%!\n\n")
        else:
            f.write("❌ Could not read current coverage.json\n\n")

        # Detailed Text Report
        f.write("<details><summary>📄 Detailed Text Report</summary>\n\n")
        f.write("```text\n")
        f.write(extract_text_report(text_log_path))
        f.write("\n```\n")
        f.write("</details>\n\n")

        f.write("✅ **Full HTML Report:** Available in Artifacts.\n")


if __name__ == "__main__":
    main()
