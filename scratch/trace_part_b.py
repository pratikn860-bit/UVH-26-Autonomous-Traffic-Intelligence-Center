import os, sys, time, threading, yaml
sys.path.insert(0, os.getcwd())
os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = "true"
os.environ["UVH26_EMERGENCY_CANDIDATE_BURST"] = "true"
from control.clock import RealtimeClock
from control.decision_store import DecisionStore
from control.main_loop import control_loop
from control.signal_state_machine import SignalStateMachine
from control.video_pipeline import VideoPipeline
from detection.factory import create_detector
from system_health.health_monitor import HealthMonitor

det = create_detector("dual_inference", yaml.safe_load(open("configs/models.yaml")))
clock = RealtimeClock()
store = DecisionStore(ttl_sec=60.0)
health = HealthMonitor(maxlen=1000)
fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
pipe = VideoPipeline(
    {1: "uploads/road1.mp4", 2: "uploads/road2.mp4", 3: "uploads/road3.mp4", 4: "uploads/road4.mp4"},
    clock, store, health, signal_controller=fsm, detector=det, roads_yaml="configs/roads.yaml", mode="PRODUCTION"
)

t0_wall = time.monotonic()
for r in (1, 4):
    trk = pipe.process_workers[r].emergency_tracker
    orig = trk.update
    def make_u(rv, fn):
        def u(dets, timestamp=0.0, emergency_evaluated=True):
            evts = fn(dets, timestamp=timestamp, emergency_evaluated=emergency_evaluated)
            for e in evts:
                print(f"[{time.monotonic()-t0_wall:6.2f}s] TRK R{rv}: {e.state} cat={e.category_id} conf={e.confidence:.3f} tid={e.track_id} eid={e.event_id}", flush=True)
            return evts
        return u
    trk.update = make_u(r, orig)

orig_req = fsm.request_transition
last_req = [None]
def wrap_req(road, now=None, reason=""):
    res = orig_req(road, now=now, reason=reason)
    key = (road, reason, res, fsm.state, fsm.active_road)
    if key != last_req[0]:
        print(f"[{time.monotonic()-t0_wall:6.2f}s] FSM_REQ(road={road}, reason={reason}) -> {res} (cur={fsm.state}, active={fsm.active_road}, next={fsm._next_road})", flush=True)
        last_req[0] = key
    return res
fsm.request_transition = wrap_req

orig_tick = fsm.tick
prev_s = fsm.state
def wrap_tick(now, mode):
    global prev_s
    res = orig_tick(now, mode)
    if fsm.state != prev_s:
        emg_f = getattr(fsm, "_current_phase_is_emergency", False)
        print(f"[{time.monotonic()-t0_wall:6.2f}s] FSM_TRANS: {prev_s} -> {fsm.state} (active={fsm.active_road}, next={fsm._next_road}, emg={emg_f})", flush=True)
        prev_s = fsm.state
    return res
fsm.tick = wrap_tick

run_flag = [True]
pipe.start()
ct = threading.Thread(target=control_loop, kwargs={"clock":clock,"decision_store":store,"health_monitor":health,"signal_controller":fsm,"control_loop_hz":20.0,"system_running":lambda:run_flag[0]}, daemon=True)
ct.start()
time.sleep(22.0)
run_flag[0] = False
pipe.stop()
ct.join(timeout=2.0)
