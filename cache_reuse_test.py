#!/usr/bin/env python3
"""Cache-reuse validation for the prefix-truncation + logging patches.

Runs a three-turn synthetic conversation against a strata-glimmer instance and
reports, per turn, the reused prefix length and wall time. Turn 2 replays the
assistant turn faithfully (content + reasoning_content). Turn 3 tampers with a
token deep in the corpus (mid-conversation divergence - the case that failed
silently before the patch).

Usage: cache_reuse_test.py [port]
"""
import json, sys, time, urllib.request, random

PORT = sys.argv[1] if len(sys.argv) > 1 else "8080"
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
MODEL = "glimmer-gsq-rco-iq3_s"

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
         "omicron pi rho sigma tau upsilon phi chi psi omega signal noise packet "
         "router matrix vector kernel daemon cluster ledger cipher beacon anchor").split()
rnd = random.Random(4711)
chunks = []
for i in range(60):
    words = ' '.join(rnd.choice(WORDS) + str(i) + str(rnd.randrange(999)) for _ in range(550))
    chunks.append(f"[DOC-{i:02d}] {words}")
# Divergence marker inside DOC-55 (~92% deep, within ring+extra rescue reach):
# turn 3 replaces ONE token there.
CHUNK_55 = chunks[55]
chunks[55] = CHUNK_55.replace("signal55", "SIGNAL55", 1) if "signal55" in CHUNK_55 else CHUNK_55 + " delta55x"
filler = "\n".join(chunks)

base_user = (filler + "\n\nThe secret codeword in this archive is PINEAPPLE-47. "
             "Reply with exactly: OK, codeword registered.")

def chat(messages, tag):
    payload = {"model": MODEL, "messages": messages, "max_tokens": 60, "temperature": 0.0}
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    dt = time.time() - t0
    m = r["choices"][0]["message"]
    t = r["timings"]
    out = {"turn": tag, "prompt": r["usage"]["prompt_tokens"],
           "reused": r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0),
           "decode_tps": round(t["predicted_per_second"], 1),
           "accept": f"{t.get('draft_n_accepted')}/{t.get('draft_n')}",
           "dur_s": round(dt, 1)}
    print(json.dumps(out))
    return out, (m.get("content") or "").strip(), (m.get("reasoning_content") or "").strip()

msgs1 = [{"role": "user", "content": base_user}]
r1, c1, rs1 = chat(msgs1, "1 fresh prefill")

asst = {"role": "assistant", "content": c1 or "OK"}
if rs1:
    asst["reasoning_content"] = rs1
msgs2 = msgs1 + [asst, {"role": "user", "content": "What was the codeword? One word."}]
r2, c2, _ = chat(msgs2, "2 faithful replay (expect full reuse)")

# Turn 3: same history but with the deep token edit -> mid-conversation divergence
msgs3 = [{"role": "user", "content": filler + "\n\nThe secret codeword in this archive is PINEAPPLE-47. "
          "Reply with exactly: OK, codeword registered."},
         asst,
         {"role": "user", "content": "List the document IDs you can see. Three max."}]
r3, _, _ = chat(msgs3, "3 deep divergence (~75% into corpus)")

json.dump({"turn1": r1, "turn2": r2, "turn3": r3},
          open("/home/eiselems/nvme/strata-glimmer-dev/cache-reuse-test.json", "w"), indent=1)
print("done")
