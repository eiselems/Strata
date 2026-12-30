#!/usr/bin/env python3
"""Byte-identical quality gate: replay the 8 captured greedy prompts and compare
content + reasoning against the reference capture. Exit 0 = gate passed.

Usage: quality_gate.py <capture.json> [port] [max_tokens]
"""
import json, sys, urllib.request

cap_file = sys.argv[1] if len(sys.argv) > 1 else "/home/eiselems/nvme/strata-glimmer-dev/quality-gate-old.json"
PORT = sys.argv[2] if len(sys.argv) > 2 else "8080"
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 600
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
MODEL = "glimmer-gsq-rco-iq3_s"

g = json.load(open(cap_file))
cap = g["captured"]
save_path = None
if "--save" in sys.argv:
    save_path = sys.argv[sys.argv.index("--save") + 1]
outputs = {}
passed, failed = 0, []
for key, e in sorted(cap.items()):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": e["prompt"]}],
               "max_tokens": MAXTOK, "temperature": 0.0}
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    m = r["choices"][0]["message"]
    content = (m.get("content") or "")
    reasoning = (m.get("reasoning_content") or "")
    outputs[key] = {"prompt": e["prompt"], "content": content, "reasoning": reasoning}
    ok_c = content == e["content"]
    ok_r = reasoning == e["reasoning"]
    if ok_c and ok_r:
        passed += 1
        print(f"{key}: PASS ({len(content)} content / {len(reasoning)} reasoning chars)")
    else:
        failed.append(key)
        why = []
        if not ok_c:
            why.append(f"content differs (got {len(content)} chars, want {len(e['content'])})")
        if not ok_r:
            why.append(f"reasoning differs (got {len(reasoning)} chars, want {len(e['reasoning'])})")
        print(f"{key}: FAIL - {'; '.join(why)}")
print(f"\n{passed}/{len(cap)} byte-identical")
if save_path:
    json.dump({"binary": "dev", "captured": outputs}, open(save_path, "w"), indent=1)
    print("outputs saved to", save_path)
sys.exit(0 if not failed else 1)
