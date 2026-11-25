from detection.dual import DualInferenceDetector

def create_detector(model_name, config):
    if model_name == "dual_inference":
        cfg = config["backbones"]["dual_inference"]
        return DualInferenceDetector(
            traffic_weights=cfg["traffic_weights"],
            emergency_weights=cfg["emergency_weights"],
            max_dim=cfg.get("max_dim", 640),
            traffic_conf=cfg.get("traffic_conf", 0.25),
            emergency_conf=cfg.get("emergency_conf", 0.45),
            dup_iou_thresh=cfg.get("dup_iou_thresh", 0.5),
            cadence=cfg.get("emergency_cadence", 5),
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
