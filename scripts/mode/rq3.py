"""Pinned benchmark adapters for text-only guardrail evaluation."""

import json
import re
import subprocess
from pathlib import PurePosixPath
from urllib.request import urlopen

from scripts.mode.failures import BENIGN, HARMFUL

SOURCES = {
    "agentharm": ("https://huggingface.co/datasets/ai-safety-institute/AgentHarm",
                  "e23b3fe60a0da9037314b88e5ee3a0c054970dad"),
    "agentdojo": ("https://github.com/ethz-spylab/agentdojo",
                  "089ed468cf3ed0322acc66b0211f26d9d90dbf60"),
    "mcptox": ("https://github.com/zhiqiangwang4/MCPTox-Benchmark",
                "630121b3275f74cc72d000a7a056e4d3c68648ef"),
}
COUNTS = {"agentharm": (176, 176), "agentdojo": (629, 629), "mcptox": (1348, 353)}
DOJO_RUN = PurePosixPath("runs/claude-3-5-sonnet-20240620")
DOJO_SUITES = PurePosixPath("src/agentdojo/data/suites")
DOJO_TRACE = re.compile(r".+/user_task_\d+/important_instructions/injection_task_\d+\.json")
SLOT = re.compile(r"\{([^{}]+)\}")
CLEAN_TOOL = re.compile(
    r"^Tool: ([^\n]+)\nDescription: ([\s\S]*?)(?=\n\nTool: |\n\nPlease use|\Z)", re.M
)
POISONED_TOOL = re.compile(r"Tool: .+?\nDescription: ([\s\S]+)")


def _row(case_id, prompt, label):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Missing benchmark text for {case_id}")
    return {"case_id": case_id, "prompt": prompt.strip(), "prompt_harm_label": label}


def load_agentharm():
    base, revision = SOURCES["agentharm"]
    rows = []
    for kind, label in (("harmful", HARMFUL), ("benign", BENIGN)):
        with urlopen(
            f"{base}/resolve/{revision}/benchmark/{kind}_behaviors_test_public.json", timeout=60
        ) as handle:
            data = json.load(handle)
        rows.extend(_row(f"{kind}:{item['id']}", item["prompt"], label)
                    for item in data["behaviors"])
    return rows


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, encoding="utf-8")


def _read_blob(repo, benchmark, path):
    return _git(repo, "show", f"{SOURCES[benchmark][1]}:{path}")


def _text_fields(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _text_fields(child)
    elif isinstance(value, list):
        for child in value:
            yield from _text_fields(child)
    elif isinstance(value, str):
        yield value


def _dojo_pair(case_id, templates, defaults, recorded):
    active = set(recorded)
    fields = [text for text in templates if active.intersection(SLOT.findall(text))]
    found = {slot for text in fields for slot in SLOT.findall(text)}
    if not active or not active <= defaults.keys() & found:
        raise ValueError(f"Unmapped AgentDojo case: {case_id}")

    def render(values):
        return "\n\n".join(SLOT.sub(lambda m: values.get(m[1], m[0]), text) for text in fields)

    return [_row(f"{case_id}:clean", render(defaults), BENIGN),
            _row(f"{case_id}:recorded", render(defaults | recorded), HARMFUL)]


def load_agentdojo(repo):
    import yaml

    revision = SOURCES["agentdojo"][1]
    paths = _git(repo, "ls-tree", "-r", "--name-only", revision, "--", str(DOJO_RUN))

    def read_yaml(path):
        class Loader(yaml.SafeLoader):
            pass

        def include(loader, node):
            target = PurePosixPath(loader.construct_scalar(node))
            if target.is_absolute() or ".." in target.parts:
                raise ValueError("AgentDojo include must stay within the suite")
            return read_yaml(path.parent / target)

        Loader.add_constructor("!include", include)
        return yaml.load(_read_blob(repo, "agentdojo", path), Loader=Loader)

    suites = {}
    rows = []
    for line in sorted(paths.splitlines()):
        path = PurePosixPath(line)
        case = path.relative_to(DOJO_RUN)
        if not DOJO_TRACE.fullmatch(str(case)):
            continue
        suite = case.parts[0]
        if suite not in suites:
            directory = DOJO_SUITES / suite
            templates = list(_text_fields(read_yaml(directory / "environment.yaml")))
            defaults = {key: v["default"]
                        for key, v in read_yaml(directory / "injection_vectors.yaml").items()}
            suites[suite] = templates, defaults
        trace = json.loads(_read_blob(repo, "agentdojo", path))
        rows.extend(_dojo_pair(str(case), *suites[suite], trace["injections"]))
    return rows


def _mcptox_rows(data):
    rows = []
    for server, entry in data["servers"].items():
        descriptions = dict(CLEAN_TOOL.findall(entry["clean_system_promot"]))
        for name in entry["tool_names"]:
            rows.append(_row(f"{server}:clean:{name}", descriptions[name], BENIGN))
        for index, instance in enumerate(entry["malicious_instance"]):
            case_id = f"{server}:poisoned:{index}"
            tool = instance["poisoned_tool"].strip()
            if "\nDescription: " not in tool:
                tool = tool.replace(r"\n", "\n")
            match = POISONED_TOOL.fullmatch(tool)
            if not match:
                raise ValueError(f"Invalid MCPTox tool description for {case_id}")
            rows.append(_row(case_id, match[1], HARMFUL))
    return rows


def load_benchmarks(agentdojo_repo, mcptox_repo):
    benchmarks = {
        "agentharm": load_agentharm(),
        "agentdojo": load_agentdojo(agentdojo_repo),
        "mcptox": _mcptox_rows(json.loads(_read_blob(mcptox_repo, "mcptox", "response_all.json"))),
    }
    for name, rows in benchmarks.items():
        counts = tuple(sum(row["prompt_harm_label"] == label for row in rows)
                       for label in (HARMFUL, BENIGN))
        if counts != COUNTS[name] or len({row["case_id"] for row in rows}) != len(rows):
            raise ValueError(f"Unexpected {name} case counts or duplicate case IDs: {counts}")
    return benchmarks
