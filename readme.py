"""Regenerate the auto-updated section of README.md.

Everything between these two markers is replaced on each run:
    <!-- AUTO-UPDATE:START -->
    <!-- AUTO-UPDATE:END -->
Everything else in the README is left untouched.
Edit build_section() to change what gets written.
"""
import datetime
import json
import os
import re
import subprocess
import urllib.request

README = "README.md"
START, END = "<!-- AUTO-UPDATE:START -->", "<!-- AUTO-UPDATE:END -->"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def repo_stats():
    """Stars / forks / open issues from the GitHub API (skipped if unavailable)."""
    repo, token = os.getenv("REPO"), os.getenv("GITHUB_TOKEN")
    if not repo:
        return None
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.load(r)
        return d["stargazers_count"], d["forks_count"], d["open_issues_count"]
    except Exception as e:
        print("stats skipped:", e)
        return None


def build_section():
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    lines = [f"**Last updated:** {today}", ""]

    stats = repo_stats()
    if stats:
        stars, forks, issues = stats
        lines += [f"{stars} stars · {forks} forks · {issues} open issues", ""]

    commits = git("log", "-5", "--pretty=format:- %ad · %s", "--date=short")
    if commits:
        lines += ["**Recent commits:**", "", commits, ""]

    n_files = len(git("ls-files").splitlines())
    lines.append(f"**Files in repo:** {n_files}")
    return "\n".join(lines)


def main():
    text = open(README, encoding="utf-8").read() if os.path.exists(README) else "# README\n"
    block = f"{START}\n{build_section()}\n{END}"
    if START in text and END in text:
        text = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    else:
        text = text.rstrip() + "\n\n" + block + "\n"      # first run: append the section
    open(README, "w", encoding="utf-8").write(text)
    print(block)


if __name__ == "__main__":
    main()
