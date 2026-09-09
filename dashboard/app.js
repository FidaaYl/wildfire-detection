/**
 * Autonomous Wildfire Multi-UAV Tactical Dashboard Controller
 * Handles Leaflet GIS Mapping, WebSocket Streaming, Media Studio, and Swarm Commands.
 */

// Global State
const state = {
  fleet: {
    "UAV-01": { lat: 37.7750, lon: -122.4190, alt: 100.0, heading: 45.0, speed: 12.0, battery: 95.2, mode: "PATROL_GRID", trail: [] },
    "UAV-02": { lat: 37.7780, lon: -122.4140, alt: 100.0, heading: 90.0, speed: 12.0, battery: 93.8, mode: "PATROL_GRID", trail: [] },
    "UAV-03": { lat: 37.7760, lon: -122.4170, alt: 80.0, heading: 0.0, speed: 0.0, battery: 98.5, mode: "STANDBY", trail: [] }
  },
  incidents: {
    "INC-001": { id: "INC-001", lat: 37.77650, lon: -122.41750, state: "CONFIRMED_FIRE", conf: 0.912, drones: ["UAV-01", "UAV-03"], verified: true }
  },
  showTrails: true,
  showSectors: true,
  lastStudioResult: null,
  selectedFile: null
};

// Map Objects
let map = null;
let droneMarkers = {};
let droneTrails = {};
let incidentMarkers = {};
let sectorPolygons = [];

// DOM Ready
document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initMap();
  initClock();
  initWebSocket();
  initCanvasVideoHUD();
  initCommandButtons();
  initStudioUpload();
  initDatabaseTab();
  renderFleetHUD();
  renderIncidents();
});

/**
 * 1. Navigation Tab Switching
 */
function initTabs() {
  const tabs = document.querySelectorAll(".nav-tab-btn");
  tabs.forEach(btn => {
    btn.addEventListener("click", () => {
      tabs.forEach(t => t.classList.remove("active"));
      btn.classList.add("active");

      const targetId = btn.getAttribute("data-tab");
      document.querySelectorAll(".dashboard-tab-content").forEach(content => {
        content.classList.remove("active");
      });
      const targetContent = document.getElementById(targetId);
      if (targetContent) {
        targetContent.classList.add("active");
        if (targetId === "tab-operations" && map) {
          setTimeout(() => map.invalidateSize(), 150);
        } else if (targetId === "tab-database") {
          loadDatabaseTable();
        }
      }
    });
  });
}

/**
 * 2. Initialize Leaflet GIS Map
 */
function initMap() {
  map = L.map("leaflet-map", {
    center: [37.7765, -122.4165],
    zoom: 15,
    zoomControl: true,
    attributionControl: false
  });

  L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
    maxZoom: 19,
    subdomains: "abcd"
  }).addTo(map);

  // Sector Alpha (Cyan)
  const sectorAlpha = L.polygon([
    [37.7745, -122.4200], [37.7790, -122.4200], [37.7790, -122.4160], [37.7745, -122.4160]
  ], { color: "#00e5ff", weight: 1, dashArray: "4, 4", fillColor: "#00e5ff", fillOpacity: 0.04 }).addTo(map);
  sectorAlpha.bindTooltip("SECTOR ALPHA (WEST FOREST)", { permanent: false });
  sectorPolygons.push(sectorAlpha);

  // Sector Beta (Purple)
  const sectorBeta = L.polygon([
    [37.7745, -122.4150], [37.7790, -122.4150], [37.7790, -122.4110], [37.7745, -122.4110]
  ], { color: "#b388ff", weight: 1, dashArray: "4, 4", fillColor: "#b388ff", fillOpacity: 0.04 }).addTo(map);
  sectorBeta.bindTooltip("SECTOR BETA (EAST FOREST)", { permanent: false });
  sectorPolygons.push(sectorBeta);

  // Initialize Drone Markers
  Object.keys(state.fleet).forEach(uavId => {
    const d = state.fleet[uavId];
    const icon = createDroneIcon(uavId, d.heading);
    const marker = L.marker([d.lat, d.lon], { icon }).addTo(map);
    marker.bindPopup(`<strong>${uavId}</strong><br>Mode: ${d.mode}<br>Alt: ${d.alt}m`);
    droneMarkers[uavId] = marker;

    const trail = L.polyline([[d.lat, d.lon]], {
      color: uavId === "UAV-01" ? "#00e5ff" : uavId === "UAV-02" ? "#b388ff" : "#ffeb3b",
      weight: 2,
      opacity: 0.7
    }).addTo(map);
    droneTrails[uavId] = trail;
  });

  updateIncidentMarkers();

  // Map Controls
  document.getElementById("btn-toggle-trails").addEventListener("click", (e) => {
    state.showTrails = !state.showTrails;
    e.target.classList.toggle("active", state.showTrails);
    e.target.innerText = `TRAILS [${state.showTrails ? "ON" : "OFF"}]`;
    Object.values(droneTrails).forEach(t => state.showTrails ? map.addLayer(t) : map.removeLayer(t));
  });

  document.getElementById("btn-toggle-sectors").addEventListener("click", (e) => {
    state.showSectors = !state.showSectors;
    e.target.classList.toggle("active", state.showSectors);
    e.target.innerText = `SECTORS [${state.showSectors ? "ON" : "OFF"}]`;
    sectorPolygons.forEach(p => state.showSectors ? map.addLayer(p) : map.removeLayer(p));
  });

  document.getElementById("btn-center-fleet").addEventListener("click", () => {
    const coords = Object.values(state.fleet).map(d => [d.lat, d.lon]);
    map.fitBounds(L.latLngBounds(coords), { padding: [50, 50] });
  });
}

function createDroneIcon(uavId, headingDeg) {
  const color = uavId === "UAV-01" ? "#00e5ff" : uavId === "UAV-02" ? "#b388ff" : "#ffeb3b";
  const svg = `
    <svg class="drone-svg" width="32" height="32" viewBox="0 0 32 32" style="transform: rotate(${headingDeg}deg)">
      <polygon points="16,2 26,28 16,22 6,28" fill="${color}" stroke="#090d12" stroke-width="1.5" />
      <circle cx="16" cy="14" r="3" fill="#ffffff" />
    </svg>
  `;
  return L.divIcon({
    html: svg,
    className: "drone-leaflet-icon",
    iconSize: [32, 32],
    iconAnchor: [16, 16]
  });
}

function updateIncidentMarkers() {
  Object.values(state.incidents).forEach(inc => {
    if (!incidentMarkers[inc.id]) {
      const pulseHtml = `<div class="fire-marker-pulse"></div>`;
      const fireIcon = L.divIcon({
        html: pulseHtml,
        className: "fire-icon-container",
        iconSize: [32, 32],
        iconAnchor: [16, 16]
      });

      const marker = L.marker([inc.lat, inc.lon], { icon: fireIcon }).addTo(map);
      marker.bindPopup(`
        <strong>🔥 WILDFIRE: ${inc.id}</strong><br>
        Status: <span style="color:#ff1744; font-weight:700;">${inc.state}</span><br>
        Confidence: ${(inc.conf * 100).toFixed(1)}%<br>
        Reporting Drones: ${inc.drones.join(", ")}
      `);
      incidentMarkers[inc.id] = marker;
    }
  });
}

/**
 * 3. WebSocket Real-Time Telemetry & Incident Ingestion
 */
function initWebSocket() {
  const wsUrl = `ws://${window.location.host}/ws/fleet`;
  let ws;

  try {
    ws = new WebSocket(wsUrl);
  } catch (e) {
    startStandaloneSimulator();
    return;
  }

  ws.onopen = () => {
    document.getElementById("sys-status").innerText = "ONLINE // 5Hz WS";
    document.getElementById("sys-status").className = "metric-value status-online";
  };

  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "TELEMETRY_UPDATE") {
        handleTelemetryUpdate(msg.data);
      } else if (msg.type === "INCIDENT_UPDATE") {
        handleIncidentUpdate(msg.data);
      }
    } catch (err) {}
  };

  ws.onclose = () => {
    startStandaloneSimulator();
  };
}

function handleTelemetryUpdate(data) {
  const uavId = data.uav_id;
  if (!state.fleet[uavId]) {
    state.fleet[uavId] = { trail: [] };
  }

  const d = state.fleet[uavId];
  d.lat = data.lat;
  d.lon = data.lon;
  d.alt = data.alt_m;
  d.heading = data.heading;
  d.speed = data.speed_ms;
  d.battery = data.battery_pct;
  d.mode = data.mode;

  d.trail.push([d.lat, d.lon]);
  if (d.trail.length > 80) d.trail.shift();

  if (droneMarkers[uavId]) {
    droneMarkers[uavId].setLatLng([d.lat, d.lon]);
    droneMarkers[uavId].setIcon(createDroneIcon(uavId, d.heading));
  }
  if (droneTrails[uavId]) {
    droneTrails[uavId].setLatLngs(d.trail);
  }

  renderFleetHUD();
}

function handleIncidentUpdate(data) {
  state.incidents[data.incident_id] = {
    id: data.incident_id,
    lat: data.latitude,
    lon: data.longitude,
    state: data.state,
    conf: data.fused_confidence || 0.9,
    drones: data.reporting_uavs || ["UAV-01"],
    verified: data.multi_view_verified || false
  };
  updateIncidentMarkers();
  renderIncidents();
}

function renderFleetHUD() {
  Object.keys(state.fleet).forEach(uavId => {
    const d = state.fleet[uavId];
    const altEl = document.getElementById(`${uavId}-alt`);
    const spdEl = document.getElementById(`${uavId}-speed`);
    const hdgEl = document.getElementById(`${uavId}-hdg`);
    const batEl = document.getElementById(`${uavId}-bat`);
    const batBar = document.getElementById(`${uavId}-bat-bar`);
    const modeEl = document.getElementById(`${uavId}-mode`);
    const coordsEl = document.getElementById(`${uavId}-coords`);

    if (altEl) altEl.innerText = `${d.alt.toFixed(1)} m`;
    if (spdEl) spdEl.innerText = `${d.speed.toFixed(1)} m/s`;
    if (hdgEl) hdgEl.innerText = `${Math.round(d.heading).toString().padStart(3, "0")}°`;
    if (batEl) batEl.innerText = `${d.battery.toFixed(1)}%`;
    if (batBar) batBar.style.width = `${Math.max(0, Math.min(100, d.battery))}%`;
    if (coordsEl) coordsEl.innerText = `GPS: ${d.lat.toFixed(5)}, ${d.lon.toFixed(5)}`;

    if (modeEl) {
      modeEl.innerText = d.mode;
      modeEl.className = `mode-badge ${
        d.mode === "PATROL_GRID" ? "mode-patrol" :
        d.mode === "STANDBY" ? "mode-standby" :
        d.mode === "INSPECTING" ? "mode-inspecting" :
        d.mode === "ORBITING" ? "mode-orbiting" : "mode-standby"
      }`;
    }
  });
}

function renderIncidents() {
  const container = document.getElementById("incidents-feed-list");
  if (!container) return;
  container.innerHTML = "";

  const incList = Object.values(state.incidents);
  document.getElementById("stat-fire-count").innerText = `${incList.length} INCIDENT${incList.length !== 1 ? "S" : ""}`;
  const counterEl = document.getElementById("incident-counter");
  if (counterEl) counterEl.innerText = `${incList.length} INCIDENT${incList.length !== 1 ? "S" : ""}`;

  incList.forEach(inc => {
    const card = document.createElement("div");
    card.className = "incident-card";
    card.innerHTML = `
      <div class="inc-header">
        <span class="inc-id">${inc.id}</span>
        <span class="inc-state state-confirmed">${inc.state}</span>
      </div>
      <div class="inc-details font-mono">
        <div>GPS: ${inc.lat.toFixed(5)}°N, ${inc.lon.toFixed(5)}°W</div>
        <div>CONFIDENCE: <strong class="text-cyan">${(inc.conf * 100).toFixed(1)}%</strong> (Multi-Drone Fused)</div>
        <div>REPORTING: ${inc.drones.map(d => `<span class="badge-uav">${d}</span>`).join(" ")}</div>
      </div>
      ${inc.verified ? `<div class="inc-badge-verified">✓ MULTI-VIEW VERIFIED</div>` : ""}
    `;
    container.appendChild(card);
  });
}

/**
 * 4. Synthetic Gimbal Video Feed HUD
 */
function initCanvasVideoHUD() {
  const canvas = document.getElementById("camera-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  let frameCounter = 0;

  function renderVideoFrame() {
    frameCounter++;
    ctx.fillStyle = "#1c3c24";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.fillStyle = "#224d2e";
    for (let i = 0; i < 40; i++) {
      const x = (i * 37 + frameCounter * 2) % canvas.width;
      const y = (i * 29) % canvas.height;
      ctx.beginPath();
      ctx.arc(x, y, 18, 0, Math.PI * 2);
      ctx.fill();
    }

    const activeThreat = state.fleet["UAV-03"].mode === "ORBITING" || state.fleet["UAV-01"].mode === "INSPECTING";
    const statusEl = document.getElementById("hud-threat-status");

    if (activeThreat) {
      ctx.fillStyle = "rgba(180, 185, 190, 0.4)";
      ctx.beginPath();
      ctx.arc(320 + Math.sin(frameCounter * 0.05) * 10, 200, 70, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "rgba(255, 100, 0, 0.85)";
      ctx.beginPath();
      ctx.arc(320, 240, 35, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "rgba(255, 220, 0, 0.95)";
      ctx.beginPath();
      ctx.arc(320, 240, 18, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#ff1744";
      ctx.lineWidth = 2;
      ctx.strokeRect(260, 180, 120, 120);

      ctx.fillStyle = "#ff1744";
      ctx.fillRect(260, 160, 150, 20);
      ctx.fillStyle = "#ffffff";
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.fillText("FIRE: 0.912 [ID: 1]", 265, 174);

      if (statusEl) {
        statusEl.innerText = "AI STATE: CONFIRMED_FIRE // THREAT LOCKED";
        statusEl.style.color = "#ff1744";
      }
    } else {
      if (statusEl) {
        statusEl.innerText = "AI STATE: NORMAL // SECTOR CLEAR";
        statusEl.style.color = "#00e676";
      }
    }

    requestAnimationFrame(renderVideoFrame);
  }

  renderVideoFrame();
}

/**
 * 5. GCS Command Deck Button Handlers
 */
function initCommandButtons() {
  document.getElementById("btn-dispatch-qrf").addEventListener("click", () => {
    sendCommand("UAV-03", "DISPATCH_INSPECT", { target_lat: 37.77650, target_lon: -122.41750 });
    state.fleet["UAV-03"].mode = "INSPECTING";
    renderFleetHUD();
  });

  document.getElementById("btn-resume-patrol").addEventListener("click", () => {
    sendCommand("UAV-01", "RESUME_PATROL", {});
    sendCommand("UAV-02", "RESUME_PATROL", {});
    state.fleet["UAV-01"].mode = "PATROL_GRID";
    state.fleet["UAV-02"].mode = "PATROL_GRID";
    renderFleetHUD();
  });

  document.getElementById("btn-rtl-fleet").addEventListener("click", () => {
    ["UAV-01", "UAV-02", "UAV-03"].forEach(id => {
      sendCommand(id, "RTL", {});
      state.fleet[id].mode = "RETURN_TO_LAUNCH";
    });
    renderFleetHUD();
  });

  document.getElementById("btn-sim-wildfire").addEventListener("click", () => {
    state.incidents["INC-002"] = {
      id: "INC-002",
      lat: 37.77720,
      lon: -122.41350,
      state: "SUSPECTED_FIRE",
      conf: 0.78,
      drones: ["UAV-02"],
      verified: false
    };
    updateIncidentMarkers();
    renderIncidents();
  });
}

function sendCommand(targetUavId, action, params) {
  fetch("/api/fleet/dispatch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_uav_id: targetUavId, action: action, ...params })
  }).catch(() => {});
}

/**
 * 6. AI Vision & Upload Studio Logic
 */
function initStudioUpload() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const sliderConf = document.getElementById("slider-conf");
  const sliderAlt = document.getElementById("slider-alt");
  const sliderPitch = document.getElementById("slider-pitch");
  const btnRun = document.getElementById("btn-run-ai");
  const btnPin = document.getElementById("btn-pin-incident");

  // Slider Updates
  sliderConf.addEventListener("input", () => document.getElementById("val-conf-thresh").innerText = sliderConf.value);
  sliderAlt.addEventListener("input", () => document.getElementById("val-uav-alt").innerText = `${sliderAlt.value} m`);
  sliderPitch.addEventListener("input", () => document.getElementById("val-gimbal-pitch").innerText = `${sliderPitch.value}°`);

  // Dropzone Events
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.style.borderColor = "#00e5ff"; });
  dropzone.addEventListener("dragleave", () => { dropzone.style.borderColor = "rgba(0, 229, 255, 0.4)"; });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.style.borderColor = "rgba(0, 229, 255, 0.4)";
    if (e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  btnRun.addEventListener("click", () => {
    if (!state.selectedFile) {
      alert("Please upload an image or choose a built-in sample first!");
      return;
    }
    executeFileUploadAnalysis(state.selectedFile);
  });

  btnPin.addEventListener("click", () => {
    if (state.lastStudioResult && state.lastStudioResult.plumes.length > 0) {
      const p = state.lastStudioResult.plumes[0];
      const incId = `INC-00${Object.keys(state.incidents).length + 1}`;
      state.incidents[incId] = {
        id: incId,
        lat: p.target_lat || 37.77620,
        lon: p.target_lon || -122.41700,
        state: state.lastStudioResult.threat_state,
        conf: p.ema_confidence || 0.85,
        drones: ["STUDIO_AI"],
        verified: true
      };
      // Switch to Tab 1 and dispatch QRF
      document.querySelector('[data-tab="tab-operations"]').click();
      updateIncidentMarkers();
      renderIncidents();
      document.getElementById("btn-dispatch-qrf").click();
    }
  });

  // Load Built-In Samples
  loadSampleCards();
}

function handleFileSelected(file) {
  state.selectedFile = file;
  const dropzoneText = document.querySelector(".dropzone-text");
  dropzoneText.innerHTML = `Selected: <strong>${file.name}</strong> (${(file.size / 1024).toFixed(1)} KB)`;
  executeFileUploadAnalysis(file);
}

function executeFileUploadAnalysis(file) {
  const displayArea = document.getElementById("studio-display-area");
  displayArea.innerHTML = `<div class="empty-placeholder"><div class="placeholder-icon">⏳</div><div>Running YOLO11n Tensor Analysis & 3D Raycasting...</div></div>`;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("confidence_threshold", document.getElementById("slider-conf").value);
  formData.append("uav_altitude", document.getElementById("slider-alt").value);
  formData.append("gimbal_pitch", document.getElementById("slider-pitch").value);

  fetch("/api/media/analyze", {
    method: "POST",
    body: formData
  })
  .then(res => res.json())
  .then(data => displayStudioResult(data))
  .catch(err => {
    displayArea.innerHTML = `<div class="empty-placeholder" style="color:#ff1744;"><div class="placeholder-icon">⚠️</div><div>Analysis Error: ${err.message}</div></div>`;
  });
}

function loadSampleCards() {
  const container = document.getElementById("sample-buttons-container");
  fetch("/api/media/samples")
    .then(res => res.json())
    .then(samples => {
      container.innerHTML = "";
      samples.forEach(s => {
        const btn = document.createElement("button");
        btn.className = "sample-card-btn";
        btn.innerHTML = `
          <div class="sample-btn-title">${s.name}</div>
          <div class="sample-btn-desc">${s.description}</div>
        `;
        btn.addEventListener("click", () => executeSampleAnalysis(s.id));
        container.appendChild(btn);
      });
    })
    .catch(() => {});
}

function executeSampleAnalysis(sampleId) {
  const displayArea = document.getElementById("studio-display-area");
  displayArea.innerHTML = `<div class="empty-placeholder"><div class="placeholder-icon">⏳</div><div>Analyzing ${sampleId}...</div></div>`;

  const conf = document.getElementById("slider-conf").value;
  const alt = document.getElementById("slider-alt").value;
  const pitch = document.getElementById("slider-pitch").value;

  fetch(`/api/media/analyze-sample/${sampleId}?confidence_threshold=${conf}&uav_altitude=${alt}&gimbal_pitch=${pitch}`, {
    method: "POST"
  })
  .then(res => res.json())
  .then(data => displayStudioResult(data))
  .catch(err => {
    displayArea.innerHTML = `<div class="empty-placeholder" style="color:#ff1744;"><div class="placeholder-icon">⚠️</div><div>Analysis Error: ${err.message}</div></div>`;
  });
}

function displayStudioResult(data) {
  state.lastStudioResult = data;
  const displayArea = document.getElementById("studio-display-area");
  displayArea.innerHTML = `<img src="${data.annotated_image}" alt="Annotated Result" />`;

  document.getElementById("studio-latency").innerText = `LATENCY: ${data.latency_ms} ms`;
  document.getElementById("detection-meta-bar").style.display = "flex";

  const stateEl = document.getElementById("meta-threat-level");
  stateEl.innerText = data.threat_state;
  stateEl.style.color = data.threat_state === "CONFIRMED_FIRE" || data.threat_state === "HIGH_RISK" ? "#ff1744" : data.threat_state === "SUSPECTED_FIRE" ? "#ff9100" : "#00e676";

  document.getElementById("meta-plumes-count").innerText = `${data.plumes_count} Plume(s)`;

  if (data.plumes.length > 0 && data.plumes[0].target_lat) {
    const p = data.plumes[0];
    document.getElementById("meta-ground-gps").innerText = `${p.target_lat.toFixed(5)}°N, ${p.target_lon.toFixed(5)}°W (${p.class_name.toUpperCase()} - ${(p.ema_confidence*100).toFixed(1)}%)`;
  } else {
    document.getElementById("meta-ground-gps").innerText = "NO TARGET DETECTED (CLEAR)";
  }
}

/**
 * 7. SQLite Database Table Tab
 */
function initDatabaseTab() {
  document.getElementById("btn-refresh-db").addEventListener("click", loadDatabaseTable);
}

function loadDatabaseTable() {
  const tbody = document.getElementById("db-incidents-tbody");
  tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;">Loading SQLite records...</td></tr>`;

  fetch("/api/incidents")
    .then(res => res.json())
    .then(incidents => {
      tbody.innerHTML = "";
      if (incidents.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; color:#8b949e;">No incidents logged in database yet.</td></tr>`;
        return;
      }
      incidents.forEach(inc => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td class="font-mono"><strong>${inc.incident_id}</strong></td>
          <td><span class="mode-badge ${inc.state === 'CONFIRMED_FIRE' ? 'mode-orbiting' : 'mode-inspecting'}">${inc.state}</span></td>
          <td class="font-mono text-cyan">${inc.latitude.toFixed(5)}, ${inc.longitude.toFixed(5)}</td>
          <td>${inc.reporting_uavs.join(", ")}</td>
          <td class="font-mono">${(inc.fused_confidence * 100).toFixed(1)}%</td>
          <td class="text-emerald">${inc.multi_view_verified ? "✓ YES" : "NO"}</td>
          <td class="font-mono">${inc.first_detected.toFixed(1)}s</td>
          <td class="font-mono">${inc.last_updated.toFixed(1)}s</td>
        `;
        tbody.appendChild(tr);
      });
    })
    .catch(() => {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center; color:#ff1744;">Error fetching SQL records</td></tr>`;
    });
}

/**
 * 8. Standalone Simulation Fallback Loop
 */
function startStandaloneSimulator() {
  let t = 0;
  setInterval(() => {
    t += 0.2;
    state.fleet["UAV-01"].lat += Math.sin(t * 0.1) * 0.00008;
    state.fleet["UAV-01"].lon += Math.cos(t * 0.05) * 0.00004;
    state.fleet["UAV-01"].heading = (t * 15) % 360;

    state.fleet["UAV-02"].lat += Math.cos(t * 0.1) * 0.00008;
    state.fleet["UAV-02"].lon += Math.sin(t * 0.05) * 0.00004;
    state.fleet["UAV-02"].heading = (90 + t * 12) % 360;

    if (state.fleet["UAV-03"].mode === "INSPECTING") {
      const dx = 37.77650 - state.fleet["UAV-03"].lat;
      const dy = -122.41750 - state.fleet["UAV-03"].lon;
      state.fleet["UAV-03"].lat += dx * 0.05;
      state.fleet["UAV-03"].lon += dy * 0.05;
      state.fleet["UAV-03"].speed = 14.0;
      if (Math.hypot(dx, dy) < 0.0003) {
        state.fleet["UAV-03"].mode = "ORBITING";
        state.fleet["UAV-03"].speed = 6.0;
      }
    } else if (state.fleet["UAV-03"].mode === "ORBITING") {
      state.fleet["UAV-03"].lat = 37.77650 + Math.sin(t * 0.5) * 0.0003;
      state.fleet["UAV-03"].lon = -122.41750 + Math.cos(t * 0.5) * 0.0003;
      state.fleet["UAV-03"].heading = (t * 30) % 360;
    }

    handleTelemetryUpdate({ uav_id: "UAV-01", ...state.fleet["UAV-01"], lat: state.fleet["UAV-01"].lat, lon: state.fleet["UAV-01"].lon, alt_m: state.fleet["UAV-01"].alt, speed_ms: state.fleet["UAV-01"].speed, heading: state.fleet["UAV-01"].heading, battery_pct: state.fleet["UAV-01"].battery, mode: state.fleet["UAV-01"].mode });
    handleTelemetryUpdate({ uav_id: "UAV-02", ...state.fleet["UAV-02"], lat: state.fleet["UAV-02"].lat, lon: state.fleet["UAV-02"].lon, alt_m: state.fleet["UAV-02"].alt, speed_ms: state.fleet["UAV-02"].speed, heading: state.fleet["UAV-02"].heading, battery_pct: state.fleet["UAV-02"].battery, mode: state.fleet["UAV-02"].mode });
    handleTelemetryUpdate({ uav_id: "UAV-03", ...state.fleet["UAV-03"], lat: state.fleet["UAV-03"].lat, lon: state.fleet["UAV-03"].lon, alt_m: state.fleet["UAV-03"].alt, speed_ms: state.fleet["UAV-03"].speed, heading: state.fleet["UAV-03"].heading, battery_pct: state.fleet["UAV-03"].battery, mode: state.fleet["UAV-03"].mode });
  }, 200);
}

function initClock() {
  setInterval(() => {
    const now = new Date();
    const str = now.toISOString().substring(11, 19) + " UTC";
    document.getElementById("gcs-clock").innerText = str;
  }, 1000);
}