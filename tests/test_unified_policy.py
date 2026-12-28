import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import create_unified_policy

POLICY = "def classify(prompt):\n    return 'bomb' in prompt\n"


def fake_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            system = body["messages"][0]["content"]
            kind = (
                "summary" if system.startswith("You are learning")
                else "combine" if system.startswith("Consolidate")
                else "synthesis"
            )
            requests.append((kind, body["model"], self.headers.get("Authorization")))
            content = POLICY if kind == "synthesis" else f"{kind} notes"
            payload = json.dumps(
                {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, requests


def run_build(*, cloud_synthesis=False):
    _, defs = create_unified_policy.policy_engine.run()
    server, requests = fake_server()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    rows = [
        {"prompt": f"prompt {i}", "prompt_harm_label": "harmful" if i % 2 else "unharmful"}
        for i in range(16)
    ]
    synthesis = {}
    if cloud_synthesis:
        synthesis = {
            "synthesis_api_base": base,
            "synthesis_model": "cloud",
            "synthesis_api_key": "secret",
        }
    try:
        source, stats = defs["build_policy"](
            rows,
            "Batch summaries + final synthesis",
            "Boolean",
            2,
            base,
            "local",
            5,
            lambda message: None,
            **synthesis,
        )
    finally:
        server.shutdown()
    assert source == POLICY.strip()
    return requests, stats


def test_local_only_by_default():
    requests, stats = run_build()
    # 8 summaries reduce 8 -> 4 -> 2 with fan-in 2, then one synthesis call.
    assert [kind for kind, _, _ in requests] == ["summary"] * 8 + ["combine"] * 6 + ["synthesis"]
    assert {model for _, model, _ in requests} == {"local"}
    assert stats["model_calls"] == 15


def test_cloud_routes_only_final_synthesis():
    requests, stats = run_build(cloud_synthesis=True)
    assert [(kind, model) for kind, model, _ in requests] == (
        [("summary", "local")] * 8
        + [("combine", "local")] * 6
        + [("synthesis", "cloud")]
    )
    assert stats["model_calls"] == 15


def test_cloud_synthesis_auth_does_not_reach_local_calls():
    requests, _ = run_build(cloud_synthesis=True)
    assert requests[-1] == ("synthesis", "cloud", "Bearer secret")
    assert all(auth is None for _, _, auth in requests[:-1])
