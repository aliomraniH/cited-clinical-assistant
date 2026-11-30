"""Build the PubMedQA mental-health subset (public benchmark set): 57 expert-labelled items whose MeSH terms
name a mental-health heading, plus 15 unanswerable items (question paired with another item's passages).

  python scripts/build_pubmedqa_mh.py ori_pqal.json /mnt/project-files/benchmark/public_pubmedqa_mh/items.jsonl
"""
import hashlib
import json
import random
import re
import sys
src = sys.argv[1] if len(sys.argv) > 1 else "ori_pqal.json"  # pubmedqa repo, data/ori_pqal.json
d = json.load(open(src))
pat = re.compile(r"^(Anxiety|Anxiety Disorders|Depression|Depressive Disorder.*|Obsessive-Compulsive Disorder|Stress Disorders, Post-Traumatic|Stress Disorders, Traumatic.*|Attention Deficit Disorder.*|Substance-Related Disorders|Alcoholism|Alcohol-Related Disorders|Alcohol Drinking|Opioid-Related Disorders|Substance Withdrawal Syndrome|Feeding and Eating Disorders|Anorexia Nervosa|Bulimia.*|Binge-Eating Disorder|Panic Disorder|Phobia.*|Mental Disorders|Suicide.*|Bipolar Disorder|Cocaine-Related Disorders|Marijuana Abuse|Tobacco Use Disorder|Psychotherapy|Cognitive Behavioral Therapy|Antidepressive Agents.*|Mental Health)$")
hits = sorted([(p, v) for p, v in d.items() if any(pat.match(m) for m in v["MESHES"])])
items = []
for p, v in hits:
    items.append({"id": f"pqa-{p}", "task": "cited", "source": "pubmedqa_pqal", "pmid": p,
                  "question": v["QUESTION"], "passages": v["CONTEXTS"], "passage_labels": v["LABELS"],
                  "answerable": True, "decision": v["final_decision"], "gold_passages": None, "set": "public_pubmedqa_mh",
                  "mesh_matched": [m for m in v["MESHES"] if pat.match(m)]})
# unanswerable: question paired with the contexts of a different item (fixed seed)
rng = random.Random(29)
picks = rng.sample(range(len(hits)), 15)
for i in picks:
    p, v = hits[i]
    j = (i + 1 + rng.randrange(len(hits) - 1)) % len(hits)
    q2, v2 = hits[j]
    items.append({"id": f"pqa-x-{p}", "task": "cited", "source": "pubmedqa_pqal_mismatched", "pmid": p,
                  "context_pmid": q2, "question": v["QUESTION"], "passages": v2["CONTEXTS"],
                  "passage_labels": v2["LABELS"], "answerable": False, "decision": "insufficient", "gold_passages": [], "set": "public_pubmedqa_mh"})
out = sys.argv[2] if len(sys.argv) > 2 else "items.jsonl"
with open(out, "w") as f:
    for it in items: f.write(json.dumps(it) + "\n")
from collections import Counter
print(len(items), Counter(i["decision"] for i in items))
print(hashlib.sha256(open(src,'rb').read()).hexdigest())
