// dashboard/static/script.js
// Dashboard controller for UVH-26 Autonomous Traffic Intelligence Center

const timelineMaxItems = 50;
const timelineList = document.getElementById('timeline-list');
let lastSignalState = null;
let lastEmergencyIds = new Set();
let lastMode = null;
let sseConnection = null;
let streamsActive = false;
let dashboardBootstrapped = false;
let currentRuntimeStatus = 'STOPPED';
let currentUploadAllowed = true;
let currentStoppedEpoch = 1;
let streamGeneration = 0;
const pendingUploadContext = {};

function idleCameraPlaceholder(roadId) {
    return `data:image/svg+xml;charset=UTF-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='640' height='360'%3E%3Crect width='100%25' height='100%25' fill='%230b1120'/%3E%3Ctext x='50%25' y='48%25' fill='%2394a3b8' font-family='sans-serif' font-size='20' text-anchor='middle'%3EROAD ${roadId} — IDLE%3C/text%3E%3Ctext x='50%25' y='58%25' fill='%2364748b' font-family='sans-serif' font-size='14' text-anchor='middle'%3EClick START ANALYSIS%3C/text%3E%3C/svg%3E`;
}

function formatTimeSafe(ts) {
    if (ts === undefined || ts === null || isNaN(Number(ts)) || Number(ts) <= 0) {
        return '--:--:--';
    }
    const d = new Date(Number(ts) * 1000);
    if (isNaN(d.getTime())) {
        return '--:--:--';
    }
    return d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function showLoginScreen(errorMsg = '') {
    detachVideoStreams();
    closeSSE();
    dashboardBootstrapped = false;
    document.body.setAttribute('data-auth-state', 'unauthenticated');
    const loginScreen = document.getElementById('login-screen');
    const dashShell = document.getElementById('dashboard-shell');
    const errEl = document.getElementById('login-error');
    if (loginScreen) loginScreen.classList.remove('is-hidden');
    if (dashShell) dashShell.classList.add('is-hidden');
    if (errEl) errEl.innerText = errorMsg || '';
}

function showDashboardShell() {
    document.body.setAttribute('data-auth-state', 'authenticated');
    const loginScreen = document.getElementById('login-screen');
    const dashShell = document.getElementById('dashboard-shell');
    const errEl = document.getElementById('login-error');
    if (loginScreen) loginScreen.classList.add('is-hidden');
    if (dashShell) dashShell.classList.remove('is-hidden');
    if (errEl) errEl.innerText = '';

    if (!dashboardBootstrapped) {
        dashboardBootstrapped = true;
        detachVideoStreams();
        connectSSE();
        fetchVideoSources();
        addTimelineEvent("Dashboard initialized — Connected to UVH-26 Core System", "system", Date.now() / 1000);
    }
}

async function handleUnauthorizedResponse() {
    try {
        const resp = await fetch('/api/auth/session');
        if (resp.ok) {
            const data = await resp.json();
            if (!data.authenticated) {
                showLoginScreen('Session expired or invalid. Please log in.');
                return true;
            }
        }
    } catch (_) {}
    return false;
}

function updateSystemStatus(state) {
    if (!state || state.error) {
        return;
    }

    // Mode Banner (Application Mode + Runtime Status + System Mode — never UNDEFINED)
    const modeEl = document.getElementById('system-mode');
    const modeBanner = document.getElementById('system-mode-banner');
    const degradedReasonsEl = document.getElementById('degraded-reasons');
    const appMode = state.application_mode || 'PROTOTYPE';
    const runtimeStatus = state.runtime_status || 'STOPPED';
    updateUploadControlsAvailability(runtimeStatus, state.upload_allowed, state.stopped_epoch);
    const sysMode = state.system_mode || 'NORMAL';
    const displayLabel = runtimeStatus === 'RUNNING'
        ? `${appMode} · ${runtimeStatus} (${sysMode})`
        : `${appMode} · ${runtimeStatus}`;

    if (lastMode !== displayLabel || sysMode === 'DEGRADED' || runtimeStatus === 'ERROR') {
        const bannerClass = runtimeStatus === 'ERROR'
            ? 'DEGRADED'
            : (runtimeStatus === 'RUNNING' ? sysMode : 'NORMAL');
        modeBanner.className = `mode-banner mode-${bannerClass}`;
        modeEl.innerText = displayLabel;

        if (runtimeStatus === 'ERROR' && state.runtime_error) {
            degradedReasonsEl.innerText = `ERROR: ${state.runtime_error}`;
            degradedReasonsEl.style.display = 'block';
        } else if (sysMode === 'DEGRADED' && state.degraded_reasons && state.degraded_reasons.length > 0) {
            degradedReasonsEl.innerText = `ISSUES: ${state.degraded_reasons.join(', ').toUpperCase()}`;
            degradedReasonsEl.style.display = 'block';
        } else {
            degradedReasonsEl.innerText = '';
            degradedReasonsEl.style.display = 'none';
        }

        if (lastMode && lastMode !== displayLabel) {
            addTimelineEvent(`System status: ${displayLabel}`, 'system', state.timestamp);
        }
        lastMode = displayLabel;
    }

    // Verified Stream Badge (only green 4/4 LIVE STREAMS when 4 streams deliver real frames)
    const streamBadge = document.getElementById('live-streams-badge');
    if (streamBadge) {
        const verified = Number(state.verified_streams || 0);
        const total = Number(state.total_streams || 4);
        if (runtimeStatus === 'RUNNING' && verified === total && total > 0) {
            streamBadge.className = 'badge badge-live';
            streamBadge.innerText = `${verified}/${total} LIVE STREAMS (TRUE 1×)`;
        } else if (runtimeStatus === 'RUNNING' || runtimeStatus === 'STARTING') {
            streamBadge.className = 'badge';
            streamBadge.innerText = `${verified}/${total} STREAMS (${runtimeStatus})`;
        } else {
            streamBadge.className = 'badge';
            streamBadge.innerText = `0/${total} STREAMS IDLE`;
        }
    }

    // Sync MJPEG stream connections strictly with RUNNING state to avoid HTTP/1.1 6-socket starvation
    if (runtimeStatus === 'RUNNING' && !streamsActive) {
        attachVideoStreams();
    } else if ((runtimeStatus === 'STOPPED' || runtimeStatus === 'ERROR') && streamsActive) {
        detachVideoStreams();
    }

    // Uptime / Server Time
    document.getElementById('server-time').innerText = formatTimeSafe(state.timestamp);

    // Connection Status
    const connEl = document.getElementById('connection-status');
    if (connEl) {
        connEl.innerText = 'CONNECTED';
        connEl.style.color = 'var(--color-green)';
    }
}

function updateSignalControl(state) {
    const signal = state.signal || {};
    const decision = state.decision || {};

    // Update Decision Card & Explanation (Section 5)
    document.getElementById('decision-reason').innerText = decision.reason || "NORMAL_PRIORITY";
    const expEl = document.getElementById('decision-explanation');
    if (expEl) {
        if (decision.stale) {
            expEl.innerText = "STALE DECISION — AWAITING NEXT AI INFERENCE CYCLE";
            expEl.style.color = "var(--color-yellow)";
        } else {
            expEl.innerText = decision.explanation || `NORMAL ADAPTIVE PRIORITY: ROAD ${decision.selected_road || 1} SELECTED`;
            expEl.style.color = "";
        }
    }

    // Default all road indicators to RED and reset video containers
    for (let i = 1; i <= 4; i++) {
        const textEl = document.getElementById(`r${i}-text`);
        const itemEl = document.getElementById(`road-state-${i}`);
        const vcEl = document.getElementById(`vc-${i}`);

        if (textEl && itemEl) {
            textEl.innerText = 'RED';
            textEl.className = 'rs-value state-text-RED';
            itemEl.className = 'road-state-item';
        }
        if (vcEl) {
            vcEl.className = 'video-container video-state-RED';
        }
    }

    // Update FSM Status & Backend Timer (Section 4)
    const activeState = signal.active_state || 'GREEN';
    const currentGreen = signal.current_green_road || 1;
    const targetRoad = signal.target_road || 1;
    const remainingSec = signal.remaining_sec !== null && signal.remaining_sec !== undefined
        ? (signal.remaining_sec === 0.0 ? 'Transitioning...' : signal.remaining_sec.toFixed(1))
        : 'Waiting for green';
    const maxDurationSec = signal.max_duration_sec !== null && signal.max_duration_sec !== undefined
        ? signal.max_duration_sec.toFixed(1) : '—';

    document.getElementById('fsm-remaining-sec').innerText = remainingSec;
    document.getElementById('fsm-active-state').innerText = activeState;
    document.getElementById('fsm-current-green').innerText = `ROAD ${currentGreen}`;
    document.getElementById('fsm-target-road').innerText = `ROAD ${targetRoad}`;
    document.getElementById('fsm-max-duration').innerText = maxDurationSec !== '—' ? `${maxDurationSec}s` : '—';

    // Highlight active road state
    if (activeState && currentGreen) {
        const activeRoadId = currentGreen;
        const textEl = document.getElementById(`r${activeRoadId}-text`);
        const itemEl = document.getElementById(`road-state-${activeRoadId}`);
        const vcEl = document.getElementById(`vc-${activeRoadId}`);

        if (textEl && itemEl) {
            textEl.innerText = activeState;
            const phaseClass = `state-text-${activeState}`;
            textEl.className = `rs-value ${phaseClass}`;

            if (activeState === 'GREEN') itemEl.classList.add('active-green');
            if (activeState === 'YELLOW') itemEl.classList.add('active-yellow');
        }
        if (vcEl) {
            vcEl.className = `video-container video-state-${activeState}`;
        }

        // Timeline logging
        const currentStateKey = `${activeRoadId}-${activeState}`;
        if (lastSignalState !== currentStateKey) {
            addTimelineEvent(`Signal: Road ${activeRoadId} → ${activeState}`, 'signal', state.timestamp);
            lastSignalState = currentStateKey;
        }

    } else if (activeState === 'ALL_RED_CLEARANCE') {
        for (let i = 1; i <= 4; i++) {
            const vcEl = document.getElementById(`vc-${i}`);
            if (vcEl) vcEl.className = 'video-container video-state-ALL_RED_CLEARANCE';
        }

        if (lastSignalState !== 'ALL_RED') {
            addTimelineEvent(`All Red Clearance Phase (Target: Road ${targetRoad})`, 'signal', state.timestamp);
            lastSignalState = 'ALL_RED';
        }
    }
}

function updateMetrics(state) {
    const container = document.getElementById('road-metrics-container');
    if (!container) return;
    container.innerHTML = '';

    const roads = state.roads || [];
    const perRoadDiag = (state.telemetry && state.telemetry.per_road_diagnostics) ? state.telemetry.per_road_diagnostics : {};

    roads.forEach((road, idx) => {
        const card = document.createElement('div');
        card.className = `metric-card rank-${idx + 1}`;
        const diag = perRoadDiag[road.road_id] || perRoadDiag[String(road.road_id)] || {};

        const qLen = road.queue_length !== undefined && road.queue_length !== null ? road.queue_length : 'N/A';
        const vCnt = road.count !== undefined && road.count !== null ? road.count : 'N/A';
        const density = road.density !== undefined && road.density !== null && !isNaN(road.density) ? road.density.toFixed(2) : 'N/A';
        const pce = road.pce_load !== undefined && road.pce_load !== null && !isNaN(road.pce_load) ? road.pce_load.toFixed(1) : 'N/A';
        const waitTime = road.avg_waiting_time !== undefined && road.avg_waiting_time !== null && !isNaN(road.avg_waiting_time) ? road.avg_waiting_time.toFixed(1) + 's' : 'N/A';
        const speed = road.velocity_avg !== undefined && road.velocity_avg !== null && !isNaN(road.velocity_avg) ? road.velocity_avg.toFixed(1) : 'N/A';
        const cong = road.congestion_level !== undefined && road.congestion_level !== null && !isNaN(road.congestion_level) ? (road.congestion_level * 100).toFixed(0) + '%' : 'N/A';
        const score = road.road_load_score !== undefined && road.road_load_score !== null && !isNaN(road.road_load_score) ? road.road_load_score.toFixed(2) : 'N/A';
        const grants = diag.normal_green_grants !== undefined ? diag.normal_green_grants : 0;
        const emgFps = diag.emergency_inference_fps !== undefined ? Number(diag.emergency_inference_fps).toFixed(1) : '0.0';

        card.innerHTML = `
            <div class="card-header">
                <span class="road-name">ROAD ${road.road_id}</span>
                <span class="road-score">Load: ${score} · Grants: ${grants} · AI: ${emgFps} FPS</span>
            </div>
            <div class="card-stats">
                <div class="stat"><span class="label">Queue / Vehicles:</span><span class="value">${qLen} / ${vCnt}</span></div>
                <div class="stat"><span class="label">Density:</span><span class="value">${density}</span></div>
                <div class="stat"><span class="label">PCE Load:</span><span class="value">${pce}</span></div>
                <div class="stat"><span class="label">Wait Time:</span><span class="value">${waitTime}</span></div>
                <div class="stat"><span class="label">Speed (px/frame):</span><span class="value">${speed}</span></div>
                <div class="stat"><span class="label">Congestion:</span><span class="value">${cong}</span></div>
            </div>
        `;

        container.appendChild(card);
    });
}

function updateEmergencies(state) {
    const list = document.getElementById('emergency-list');
    const badge = document.getElementById('emergency-count');
    const panel = document.getElementById('emergency-panel');
    const alertBanner = document.getElementById('active-emergency-alert');

    const emergencies = state.emergencies || [];
    const currentIds = new Set(emergencies.map(e => e.event_id));

    if (badge) badge.innerText = `${emergencies.length} ACTIVE`;

    if (emergencies.length > 0) {
        if (panel) panel.style.display = 'flex';
        if (list) list.innerHTML = '';

        // Pick primary active emergency (prioritize APPROACHING first, then highest confidence)
        const e = emergencies.find(x => x.state === 'APPROACHING') || emergencies[0];

        // Show prominent emergency banner (Section 2)
        if (alertBanner) {
            alertBanner.style.display = 'flex';
            document.getElementById('alert-road').innerText = `ROAD ${e.road_id}`;
            document.getElementById('alert-type').innerText = (e.type || 'EMERGENCY').replace('_', ' ').toUpperCase();
            document.getElementById('alert-conf').innerText = e.confidence.toFixed(2);
            document.getElementById('alert-priority').innerText = 'EMERGENCY PREEMPTION';
            document.getElementById('alert-signal').innerText = `ROAD ${state.signal.current_green_road || e.road_id} ${state.signal.active_state || 'GREEN'}`;
            document.getElementById('alert-status').innerText = e.state.toUpperCase();

            document.getElementById('alert-time').innerText = formatTimeSafe(state.timestamp);
        }

        emergencies.forEach(emg => {
            const el = document.createElement('div');
            el.className = 'emergency-item';
            el.innerHTML = `
                <div>
                    <div class="emergency-type">🚨 ${(emg.type || 'EMERGENCY').replace('_', ' ').toUpperCase()} <span style="font-size:0.8em;opacity:0.8">(${(emg.confidence * 100).toFixed(0)}%)</span></div>
                    <div class="emergency-detail">Road ${emg.road_id} • Status: ${emg.state}</div>
                </div>
                <div>
                    <div class="badge badge-emergency">ID: ${emg.event_id}</div>
                </div>
            `;
            if (list) list.appendChild(el);

            if (!lastEmergencyIds.has(emg.event_id)) {
                addTimelineEvent(`🚨 EMERGENCY VEHICLE: ${(emg.type || 'EMERGENCY').replace('_', ' ').toUpperCase()} ON ROAD ${emg.road_id} (CONF: ${emg.confidence.toFixed(2)})`, 'emergency', state.timestamp);
            }
        });
    } else {
        if (panel) panel.style.display = 'none';
        if (alertBanner) alertBanner.style.display = 'none';
        if (list) list.innerHTML = '<div class="no-emergency">No active emergencies</div>';
    }

    lastEmergencyIds = currentIds;

    // Update Emergency Event History Table (Section 3)
    updateEmergencyHistory(state.emergency_history || []);
}

function updateEmergencyHistory(history) {
    const tbody = document.getElementById('emergency-history-tbody');
    const countBadge = document.getElementById('history-count');
    if (!tbody) return;

    if (countBadge) countBadge.innerText = `${history.length} EVENTS`;

    if (!history || history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" class="empty-history">No emergency events logged yet.</td></tr>';
        return;
    }

    tbody.innerHTML = '';
    const reversed = [...history].reverse();
    reversed.forEach(item => {
        const tr = document.createElement('tr');
        const timeStr = formatTimeSafe(item.timestamp);

        tr.innerHTML = `
            <td>${timeStr}</td>
            <td><strong>R${item.road_id}</strong></td>
            <td><span class="vehicle-tag">${(item.type || 'EMERGENCY').replace('_', ' ').toUpperCase()}</span></td>
            <td>${item.confidence.toFixed(2)}</td>
            <td><span class="badge badge-action">${item.action || 'PRIORITY'} (${item.state})</span></td>
        `;
        tbody.appendChild(tr);
    });
}

function updateTelemetry(state) {
    const tel = state.telemetry;
    if (!tel) return;

    // Video Playback FPS (True 1x source camera speed)
    const vidFpsEl = document.getElementById('video-fps-value');
    if (vidFpsEl && tel.fps && tel.fps.source_video_fps) {
        const fpsVals = Object.values(tel.fps.source_video_fps);
        if (fpsVals.length > 0) {
            const minFps = Math.min(...fpsVals);
            const maxFps = Math.max(...fpsVals);
            vidFpsEl.innerText = minFps === maxFps ? `${minFps.toFixed(0)} FPS (1×)` : `${minFps.toFixed(0)}-${maxFps.toFixed(0)} FPS (1×)`;
        } else if (tel.camera && tel.camera.fps) {
            vidFpsEl.innerText = `${tel.camera.fps.toFixed(0)} FPS (1×)`;
        }
    }

    // AI Inference FPS (Real rate of AI execution)
    const aiFpsEl = document.getElementById('ai-fps-value');
    if (aiFpsEl) {
        if (tel.fps && tel.fps.ai_inference_fps) {
            let total_ai_fps = 0;
            for (let rid in tel.fps.ai_inference_fps) {
                total_ai_fps += tel.fps.ai_inference_fps[rid];
            }
            aiFpsEl.innerText = total_ai_fps > 0 ? `${total_ai_fps.toFixed(2)} FPS` : '0.00 FPS';
        } else if (tel.pipeline && tel.pipeline.ai_fps) {
            let total_ai_fps = 0;
            for (let rid in tel.pipeline.ai_fps) {
                total_ai_fps += tel.pipeline.ai_fps[rid];
            }
            aiFpsEl.innerText = `${total_ai_fps.toFixed(2)} FPS`;
        }
    }

    // Dashboard Refresh Rate (SSE stream rate)
    const dashRefEl = document.getElementById('dash-refresh-value');
    if (dashRefEl) {
        const hz = (tel.fps && tel.fps.dashboard_refresh_hz) ? tel.fps.dashboard_refresh_hz : 10.0;
        dashRefEl.innerText = `${hz.toFixed(1)} Hz (SSE)`;
    }

    // Latency Metrics
    if (tel.latency) {
        const latEl = document.getElementById('latency-value');
        if (latEl) latEl.innerText = tel.latency.total_latency_ms ? `${tel.latency.total_latency_ms.toFixed(1)} ms` : '-- ms';

        const aiLatEl = document.getElementById('ai-latency-value');
        if (aiLatEl) aiLatEl.innerText = tel.latency.inference_ms ? `${tel.latency.inference_ms.toFixed(1)} ms` : '-- ms';

        const emgDelayEl = document.getElementById('emg-delay-value');
        if (emgDelayEl) {
            emgDelayEl.innerText = tel.latency.emergency_detection_delay_ms !== null && tel.latency.emergency_detection_delay_ms !== undefined
                ? `${tel.latency.emergency_detection_delay_ms.toFixed(1)} ms`
                : 'N/A';
        }
    }

    // Pipeline Buffer Metrics
    if (tel.pipeline) {
        const dropEl = document.getElementById('drop-rate-value');
        if (dropEl) dropEl.innerText = (tel.pipeline.drop_rate * 100).toFixed(1) + '%';
        const qEl = document.getElementById('queue-depth-value');
        if (qEl) qEl.innerText = tel.pipeline.queue_depth;
    }

    // System Health Status Panel (Dynamic from backend)
    if (tel.health) {
        const h = tel.health;
        const setHealthItem = (id, val) => {
            const el = document.getElementById(id);
            if (!el) return;
            const text = val || 'UNKNOWN';
            el.innerText = text;
            el.className = 'h-val ' + (text.includes('HEALTHY') || text.includes('ONLINE') || text.includes('ACTIVE') || text.includes('RUNNING') || text.includes('CONTAINER') || text.includes('LOCAL') || text.includes('Connected')
                ? 'status-pass'
                : (text.includes('DEGRADED') || text.includes('STALE') || text.includes('STANDBY') || text.includes('STOPPED') || text.includes('Idle') ? 'status-warn' : 'status-fail'));
        };

        setHealthItem('sh-system', h.system);
        setHealthItem('sh-streams', h.video_streams);
        setHealthItem('sh-traffic-model', h.vehicle_model);
        setHealthItem('sh-emergency-model', h.emergency_model);
        setHealthItem('sh-sort', h.sort_tracking);
        setHealthItem('sh-fsm', h.signal_fsm);
        setHealthItem('sh-decision', h.decision_engine);
        setHealthItem('sh-docker', h.docker);
    }
}

function addTimelineEvent(message, type, timestamp) {
    const timeStr = formatTimeSafe(timestamp);

    const li = document.createElement('li');
    li.className = `type-${type}`;
    li.innerHTML = `<span class="time-badge">${timeStr}</span> ${message}`;

    if (timelineList) {
        timelineList.prepend(li);
        while (timelineList.children.length > timelineMaxItems) {
            timelineList.removeChild(timelineList.lastChild);
        }
    }
}

function closeSSE() {
    if (sseConnection) {
        try {
            sseConnection.close();
        } catch (_) {}
        sseConnection = null;
    }
}

// SSE Stream Connection (singleton — never open duplicate EventSource sockets)
function connectSSE() {
    closeSSE();
    const evtSource = new EventSource("/api/stream");
    sseConnection = evtSource;

    evtSource.addEventListener("update", function (event) {
        try {
            const state = JSON.parse(event.data);
            updateSystemStatus(state);
            updateSignalControl(state);
            updateMetrics(state);
            updateEmergencies(state);
            updateTelemetry(state);
        } catch (e) {
            console.error("Error parsing SSE data", e);
        }
    });

    evtSource.onmessage = function (event) {
        try {
            const state = JSON.parse(event.data);
            updateSystemStatus(state);
            updateSignalControl(state);
            updateMetrics(state);
            updateEmergencies(state);
            updateTelemetry(state);
        } catch (e) {
            console.error("Error parsing SSE data", e);
        }
    };

    evtSource.onerror = function () {
        const connEl = document.getElementById('connection-status');
        if (connEl) {
            connEl.innerText = 'DISCONNECTED';
            connEl.style.color = 'var(--color-red)';
        }
        handleUnauthorizedResponse();
    };
}

// Video Source Controls
async function fetchVideoSources() {
    try {
        const resp = await fetch('/api/sources');
        if (resp.status === 401) {
            await handleUnauthorizedResponse();
            return;
        }
        if (!resp.ok) return;
        const data = await resp.json();
        const sources = data.sources || {};
        let customCount = 0;

        for (let r = 1; r <= 4; r++) {
            const src = sources[r];
            if (!src) continue;
            const nameEl = document.getElementById(`upload-filename-${r}`);
            const tagEl = document.getElementById(`source-tag-${r}`);
            if (nameEl) {
                nameEl.innerText = `${src.filename} (${src.resolution || '—'} @ ${src.fps || '—'}fps)`;
                nameEl.title = src.path;
            }
            if (tagEl) {
                if (src.custom) {
                    tagEl.className = 'source-tag custom-tag';
                    tagEl.innerText = 'CUSTOM';
                    customCount++;
                } else {
                    tagEl.className = 'source-tag default-tag';
                    tagEl.innerText = 'DEFAULT';
                }
            }
        }

        const badgeEl = document.getElementById('upload-status-badge');
        if (badgeEl) {
            badgeEl.innerText = customCount > 0 ? `${customCount}/4 CUSTOM SOURCES` : '4 DEFAULT SOURCES';
        }
        if (data.runtime_status !== undefined || data.upload_allowed !== undefined) {
            updateUploadControlsAvailability(
                data.runtime_status || currentRuntimeStatus,
                data.upload_allowed,
                data.stopped_epoch
            );
        }
    } catch (e) {
        console.error('Error fetching sources:', e);
    }
}

function setUploadMessage(text, level = '') {
    const msgEl = document.getElementById('upload-msg');
    if (!msgEl) return;
    msgEl.className = level ? `upload-msg ${level}` : 'upload-msg';
    msgEl.innerText = text;
}

function updateUploadControlsAvailability(runtimeStatus, uploadAllowed, stoppedEpoch) {
    const statusStr = runtimeStatus || 'STOPPED';
    const isStopped = (uploadAllowed !== undefined && uploadAllowed !== null)
        ? Boolean(uploadAllowed)
        : statusStr === 'STOPPED';
    currentRuntimeStatus = statusStr;
    currentUploadAllowed = isStopped;
    if (isStopped) {
        if (typeof stoppedEpoch === 'number' && stoppedEpoch > 0) {
            currentStoppedEpoch = stoppedEpoch;
        } else if (currentStoppedEpoch <= 0) {
            currentStoppedEpoch = 1;
        }
    } else {
        currentStoppedEpoch = 0;
        for (const key of Object.keys(pendingUploadContext)) {
            pendingUploadContext[key] = { initiatedWhileStopped: false, stoppedEpoch: 0 };
        }
    }

    for (let r = 1; r <= 4; r++) {
        const fileInput = document.getElementById(`file-input-${r}`);
        if (fileInput) {
            fileInput.disabled = !isStopped;
            fileInput.setAttribute('aria-disabled', isStopped ? 'false' : 'true');
            fileInput.title = isStopped
                ? `Select a custom video for Road ${r}`
                : 'Uploads are only allowed while STOPPED. Click STOP ANALYSIS first.';
        }
        const label = document.querySelector(`label[for="file-input-${r}"]`);
        if (label) {
            label.setAttribute('aria-disabled', isStopped ? 'false' : 'true');
            label.title = isStopped
                ? `Select a custom video for Road ${r}`
                : 'Uploads are only allowed while STOPPED. Click STOP ANALYSIS first.';
            label.style.opacity = isStopped ? '' : '0.45';
            label.style.cursor = isStopped ? '' : 'not-allowed';
        }
    }

    const resetBtn = document.getElementById('btn-reset-sources');
    if (resetBtn) {
        resetBtn.disabled = !isStopped;
        resetBtn.setAttribute('aria-disabled', isStopped ? 'false' : 'true');
        resetBtn.title = isStopped
            ? 'Restore original default videos'
            : 'Sources can only be reset while STOPPED. Click STOP ANALYSIS first.';
        resetBtn.style.opacity = isStopped ? '' : '0.45';
        resetBtn.style.cursor = isStopped ? '' : 'not-allowed';
    }
}

function initUploadControls() {
    updateUploadControlsAvailability(currentRuntimeStatus, currentUploadAllowed, currentStoppedEpoch);

    for (let r = 1; r <= 4; r++) {
        const fileInput = document.getElementById(`file-input-${r}`);
        if (!fileInput) continue;

        const label = document.querySelector(`label[for="file-input-${r}"]`);
        const beginSelectionGuard = (ev) => {
            if (!currentUploadAllowed || currentRuntimeStatus !== 'STOPPED') {
                ev.preventDefault();
                ev.stopPropagation();
                pendingUploadContext[r] = {
                    initiatedWhileStopped: false,
                    stoppedEpoch: 0
                };
                setUploadMessage(
                    `Road ${r}: Uploads are only allowed while STOPPED (current: ${currentRuntimeStatus}). Click STOP ANALYSIS first.`,
                    'error'
                );
                return false;
            }
            pendingUploadContext[r] = {
                initiatedWhileStopped: true,
                stoppedEpoch: currentStoppedEpoch
            };
            return true;
        };

        if (label) {
            label.addEventListener('click', beginSelectionGuard);
        }
        fileInput.addEventListener('click', beginSelectionGuard);

        fileInput.addEventListener('change', async (ev) => {
            const file = ev.target.files[0];
            if (!file) return;

            const ctx = pendingUploadContext[r];
            delete pendingUploadContext[r];

            if (!currentUploadAllowed || currentRuntimeStatus !== 'STOPPED') {
                fileInput.value = '';
                setUploadMessage(
                    `Road ${r}: Uploads are only allowed while STOPPED (current: ${currentRuntimeStatus}). Click STOP ANALYSIS first.`,
                    'error'
                );
                return;
            }

            if (ctx && (!ctx.initiatedWhileStopped || ctx.stoppedEpoch <= 0 || ctx.stoppedEpoch !== currentStoppedEpoch)) {
                fileInput.value = '';
                setUploadMessage(
                    `Road ${r}: Upload initiated while RUNNING or before current STOPPED state was rejected. Select the video again while STOPPED.`,
                    'error'
                );
                return;
            }

            const effectiveEpoch = ctx ? ctx.stoppedEpoch : currentStoppedEpoch;
            if (effectiveEpoch <= 0) {
                fileInput.value = '';
                setUploadMessage(
                    `Road ${r}: Runtime state is not ready for upload. Click STOP ANALYSIS and retry.`,
                    'error'
                );
                return;
            }

            setUploadMessage(`Uploading and validating Road ${r} video (${file.name})...`);

            const formData = new FormData();
            formData.append('file', file);
            formData.append('stopped_epoch', String(effectiveEpoch));

            try {
                const resp = await fetch(`/api/upload/${r}`, {
                    method: 'POST',
                    body: formData
                });
                if (resp.status === 401) {
                    await handleUnauthorizedResponse();
                    return;
                }
                const data = await resp.json().catch(() => ({}));
                if (resp.ok) {
                    setUploadMessage(
                        `Road ${r}: ${data.filename} (${data.resolution} @ ${data.fps}fps) validated & registered. Click START ANALYSIS to begin.`,
                        'success'
                    );
                    addTimelineEvent(`Road ${r} custom video loaded: ${data.filename}`, 'system', Date.now() / 1000);
                    fetchVideoSources();
                } else {
                    setUploadMessage(
                        `Road ${r} rejected: ${data.detail || 'Validation failed'}`,
                        'error'
                    );
                    addTimelineEvent(`Road ${r} upload failed: ${data.detail || resp.status}`, 'system', Date.now() / 1000);
                }
            } catch (err) {
                setUploadMessage(`Upload error: ${err.message}`, 'error');
            } finally {
                fileInput.value = '';
            }
        });
    }

    const resetBtn = document.getElementById('btn-reset-sources');
    if (resetBtn) {
        resetBtn.addEventListener('click', async () => {
            if (!currentUploadAllowed || currentRuntimeStatus !== 'STOPPED') {
                setUploadMessage(
                    `Reset rejected: Sources can only be reset while STOPPED (current: ${currentRuntimeStatus}). Click STOP ANALYSIS first.`,
                    'error'
                );
                return;
            }
            try {
                const resp = await fetch('/api/reset_sources', { method: 'POST' });
                if (resp.status === 401) {
                    await handleUnauthorizedResponse();
                    return;
                }
                const data = await resp.json().catch(() => ({}));
                if (!resp.ok) {
                    setUploadMessage(`Reset rejected: ${data.detail || 'Failed to reset sources'}`, 'error');
                    return;
                }
                setUploadMessage('All road sources reset to default videos. Click START ANALYSIS to run.', 'success');
                addTimelineEvent('All video sources reset to original defaults', 'system', Date.now() / 1000);
                fetchVideoSources();
            } catch (e) {
                console.error('Reset sources error:', e);
                setUploadMessage(`Reset error: ${e.message}`, 'error');
            }
        });
    }
}

function attachVideoStreams() {
    streamsActive = true;
    streamGeneration += 1;
    const ts = `${Date.now()}-${streamGeneration}`;
    for (let r = 1; r <= 4; r++) {
        const img = document.getElementById(`cam-img-${r}`);
        if (img) {
            img.src = `/api/video/${r}?t=${ts}`;
        }
    }
}

function detachVideoStreams() {
    streamsActive = false;
    for (let r = 1; r <= 4; r++) {
        const img = document.getElementById(`cam-img-${r}`);
        if (img) {
            img.src = idleCameraPlaceholder(r);
        }
    }
}

function initStreamReconnect() {
    for (let r = 1; r <= 4; r++) {
        const img = document.getElementById(`cam-img-${r}`);
        if (!img) continue;
        img.onerror = () => {
            if (!streamsActive) return;
            setTimeout(async () => {
                if (!streamsActive) return;
                const expired = await handleUnauthorizedResponse();
                if (!expired && streamsActive) {
                    img.src = `/api/video/${r}?t=${Date.now()}`;
                }
            }, 1000);
        };
    }
}

function initAuthControls() {
    const form = document.getElementById('login-form');
    const userInput = document.getElementById('login-username');
    const passInput = document.getElementById('login-password');
    const toggleBtn = document.getElementById('toggle-password');
    const loginBtn = document.getElementById('btn-login');
    const errorEl = document.getElementById('login-error');

    if (toggleBtn && passInput) {
        toggleBtn.addEventListener('click', () => {
            const isHidden = passInput.type === 'password';
            passInput.type = isHidden ? 'text' : 'password';
            toggleBtn.innerText = isHidden ? 'Hide' : 'Show';
        });
    }

    if (form) {
        form.addEventListener('submit', async (ev) => {
            ev.preventDefault();
            const username = userInput ? userInput.value.trim() : '';
            const password = passInput ? passInput.value : '';

            if (!username || !password) {
                if (errorEl) errorEl.innerText = 'Username and password are required.';
                return;
            }

            if (errorEl) errorEl.innerText = '';
            if (loginBtn) {
                loginBtn.disabled = true;
                loginBtn.innerText = 'Logging in...';
            }

            try {
                const resp = await fetch('/api/auth/login', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ username, password }),
                });
                const data = await resp.json().catch(() => ({}));
                if (resp.ok && data.authenticated) {
                    if (passInput) passInput.value = '';
                    showDashboardShell();
                } else {
                    if (errorEl) errorEl.innerText = data.detail || 'Authentication failed.';
                }
            } catch (err) {
                if (errorEl) errorEl.innerText = `Login error: ${err.message}`;
            } finally {
                if (loginBtn) {
                    loginBtn.disabled = false;
                    loginBtn.innerText = 'Login';
                }
            }
        });
    }

    const logoutBtn = document.getElementById('btn-logout');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', async () => {
            // Close all 4 MJPEG sockets and SSE BEFORE logging out so HTTP/1.1 pool is free
            detachVideoStreams();
            closeSSE();
            try {
                await fetch('/api/auth/logout', { method: 'POST', keepalive: true });
            } catch (_) {}
            if (passInput) passInput.value = '';
            showLoginScreen();
        });
    }
}

async function checkSessionAndInit() {
    initAuthControls();
    initUploadControls();
    initStreamReconnect();

    try {
        const resp = await fetch('/api/auth/session');
        if (resp.ok) {
            const data = await resp.json();
            if (data.authenticated) {
                showDashboardShell();
                return;
            }
        }
    } catch (_) {}
    showLoginScreen();
}

// Init
window.addEventListener('load', () => {
    checkSessionAndInit();
});

window.addEventListener('beforeunload', () => {
    detachVideoStreams();
    closeSSE();
});

document.getElementById('btn-start').addEventListener('click', async () => {
    const btnStart = document.getElementById('btn-start');
    const origText = btnStart ? btnStart.innerText : '';
    if (btnStart) {
        btnStart.disabled = true;
        btnStart.innerText = '⏳ STARTING...';
    }
    try {
        if (streamsActive) {
            detachVideoStreams();
        }
        const resp = await fetch('/api/start', { method: 'POST' });
        if (resp.status === 401) {
            await handleUnauthorizedResponse();
            return;
        }
        const data = await resp.json();
        if (!resp.ok || data.status === 'error') {
            updateUploadControlsAvailability(data.runtime_status || 'ERROR', false, 0);
            setUploadMessage(`Start failed: ${data.detail || 'Unknown error'}`, 'error');
            addTimelineEvent(`Start failed: ${data.detail || 'Unknown error'}`, 'system', Date.now() / 1000);
            return;
        }
        updateUploadControlsAvailability('RUNNING', false, 0);
        addTimelineEvent(`Analysis ${data.status} (${data.runtime_status || 'RUNNING'})`, 'system', Date.now() / 1000);
        attachVideoStreams();
    } catch (err) {
        addTimelineEvent(`Start request failed: ${err.message}`, 'system', Date.now() / 1000);
    } finally {
        if (btnStart) {
            btnStart.disabled = false;
            btnStart.innerText = origText || '▶ START ANALYSIS';
        }
    }
});

document.getElementById('btn-stop').addEventListener('click', async () => {
    const btnStop = document.getElementById('btn-stop');
    const origText = btnStop ? btnStop.innerText : '';
    // Detach all 4 MJPEG sockets BEFORE sending /api/stop so HTTP/1.1 pool is free immediately
    detachVideoStreams();
    if (btnStop) {
        btnStop.disabled = true;
        btnStop.innerText = '⏳ STOPPING...';
    }
    try {
        const resp = await fetch('/api/stop', { method: 'POST', keepalive: true });
        if (resp.status === 401) {
            await handleUnauthorizedResponse();
            return;
        }
        const data = await resp.json();
        updateUploadControlsAvailability(
            data.runtime_status || 'STOPPED',
            data.upload_allowed !== undefined ? data.upload_allowed : true,
            data.stopped_epoch
        );
        addTimelineEvent(`Analysis ${data.status || 'stopped'} (${data.runtime_status || 'STOPPED'})`, 'system', Date.now() / 1000);
    } catch (err) {
        addTimelineEvent(`Stop request failed: ${err.message}`, 'system', Date.now() / 1000);
    } finally {
        if (btnStop) {
            btnStop.disabled = false;
            btnStop.innerText = origText || '■ STOP ANALYSIS';
        }
    }
});
