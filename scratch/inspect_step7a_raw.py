import json

raw = json.load(open("audit/emergency_optimization/STEP7_BENCHMARK_RAW_RUNS.json"))
print("=== PART A & B: Trials with R1_conf > 0 or T5_YELLOW is None ===")
for t in raw["trials"]:
    r1c = t["detection_audit"]["confirmed_events_by_road"]["1"]
    t5y = t["milestones"]["T5_YELLOW_ns"]
    if r1c > 0 or (t["status"] == "CONFIRMED" and t5y is None):
        print(t["trial_id"], "status=", t["status"], "R1_conf=", r1c, "R1_pub=", t["detection_audit"]["published_events_by_road"]["1"])
        print("  T0->T2:", t["latencies_ms"]["T0_to_T2"], "T0->T4:", t["latencies_ms"]["T0_to_T4"], "T0->T5Y:", t["latencies_ms"]["T0_to_T5_YELLOW"])
        print("  T2_meta:", t["milestones"]["T2_meta"])
        print("  safety_audit:", t["safety_audit"])

print("\n=== PART C: T0A vs T1 across all 20 trials ===")
for t in raw["trials"]:
    m = t["milestones"]
    t0a_c = (m["T0A_meta"] or {}).get("confidence")
    t1_c = (m["T1_meta"] or {}).get("confidence")
    t0a_f = (m["T0A_meta"] or {}).get("frame")
    t1_f = (m["T1_meta"] or {}).get("frame")
    print(f"{t['trial_id']:15s} | eq={m['T0A_ns']==m['T1_ns']} | frame=({t0a_f},{t1_f}) | conf=({t0a_c},{t1_c}) | T0->T0A={t['latencies_ms']['T0_to_T0A']}")
