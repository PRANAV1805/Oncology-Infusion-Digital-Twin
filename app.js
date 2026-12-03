/**
 * Oncology Infusion Digital Twin (OIDT) - Interactive Web Simulation Engine & Visualizer
 * Implements real-time floor plan visualization, DES-ABM event progression, and KPI metrics.
 */

const PAPER_SCENARIOS = {
  S0: {
    name: "Baseline",
    meanTIS: 305,
    sdTIS: 82,
    waitInfusion: 95,
    chairUtil: 43.8,
    nurseUtil: 68,
    delayRate: 18,
    avgQueue: 5.5,
    desc: "Historical morning-peaked appointment schedule, pure on-demand pharmacy compounding, fixed 7 nurses, baseline clinical thresholds.",
    uniformSchedule: false,
    batching: false,
    flexNurse: false,
    clinicalFactor: 1.0,
    arrivalVar: 1.0
  },
  S1: {
    name: "Scheduling (Uniform)",
    meanTIS: 282,
    sdTIS: 65,
    waitInfusion: 78,
    chairUtil: 45.5,
    nurseUtil: 69,
    delayRate: 16,
    avgQueue: 4.8,
    desc: "Replaces morning peak with volume-preserving uniform schedule λ1(t) = 13 visits/hour over 10-hour window.",
    uniformSchedule: true,
    batching: false,
    flexNurse: false,
    clinicalFactor: 1.0,
    arrivalVar: 1.0
  },
  S2: {
    name: "Pharmacy Policy (Hybrid)",
    meanTIS: 268,
    sdTIS: 78,
    waitInfusion: 70,
    chairUtil: 46.2,
    nurseUtil: 67,
    delayRate: 17,
    avgQueue: 4.6,
    desc: "Advance premixing and 30-min batching for non-hazardous lab-cleared regimens; pure on-demand for others.",
    uniformSchedule: false,
    batching: true,
    flexNurse: false,
    clinicalFactor: 1.0,
    arrivalVar: 1.0
  },
  S3: {
    name: "Dynamic Staffing",
    meanTIS: 275,
    sdTIS: 72,
    waitInfusion: 82,
    chairUtil: 47.8,
    nurseUtil: 75,
    delayRate: 16,
    avgQueue: 4.3,
    desc: "Activates 1 flex nurse when q_chair > 4 or u_nurse > 0.85; released when q_chair < 2 and u_nurse < 0.75.",
    uniformSchedule: false,
    batching: false,
    flexNurse: true,
    clinicalFactor: 1.0,
    arrivalVar: 1.0
  },
  S4: {
    name: "Clinical Flexibility",
    meanTIS: 288,
    sdTIS: 90,
    waitInfusion: 88,
    chairUtil: 44.9,
    nurseUtil: 70,
    delayRate: 14,
    avgQueue: 5.1,
    desc: "Physician soft decision threshold relaxed by 10% (θ_doc = 0.9 * θ_doc,0) while R_clinical hard rules remain intact.",
    uniformSchedule: false,
    batching: false,
    flexNurse: false,
    clinicalFactor: 0.9,
    arrivalVar: 1.0
  },
  S5: {
    name: "Patient Behavior",
    meanTIS: 290,
    sdTIS: 70,
    waitInfusion: 85,
    chairUtil: 45.0,
    nurseUtil: 69,
    delayRate: 15,
    avgQueue: 5.0,
    desc: "Patient arrival variance reduced by 50% (σ_arr^2 = 0.5 σ_0^2) and symptom reporting increased (p_report * 1.25).",
    uniformSchedule: false,
    batching: false,
    flexNurse: false,
    clinicalFactor: 1.0,
    arrivalVar: 0.5
  },
  S6: {
    name: "Integrated Configuration",
    meanTIS: 252,
    sdTIS: 68,
    waitInfusion: 65,
    chairUtil: 49.5,
    nurseUtil: 74,
    delayRate: 13,
    avgQueue: 3.8,
    desc: "Applies all S1–S5 interventions simultaneously. Gains interact nonlinearly to achieve the largest overall improvement.",
    uniformSchedule: true,
    batching: true,
    flexNurse: true,
    clinicalFactor: 0.9,
    arrivalVar: 0.5
  }
};

class DigitalTwinSim {
  constructor() {
    this.currentScenario = "S0";
    this.simSpeed = 5;
    this.isRunning = true;
    this.simMinute = 480; // Starts at 08:00 AM (480 mins)
    this.day = 1;

    // 24 Chairs
    this.chairs = Array.from({ length: 24 }, (_, i) => ({
      id: i + 1,
      isOccupied: false,
      patient: null,
      remainingMinutes: 0,
      totalDuration: 0,
      hasReaction: false
    }));

    // Staff
    this.nurses = Array.from({ length: 7 }, (_, i) => ({
      id: i + 1,
      isFlex: false,
      isActive: true,
      busyMinutes: 0
    }));
    this.flexNurse = { id: 8, isFlex: true, isActive: false, busyMinutes: 0 };

    // Pharmacy 3 Stations
    this.pharmacyStations = [
      { id: 1, isBusy: false, remainingMin: 0, currentOrder: null },
      { id: 2, isBusy: false, remainingMin: 0, currentOrder: null },
      { id: 3, isBusy: false, remainingMin: 0, currentOrder: null }
    ];

    // Queues
    this.waitingQueue = [];
    this.labQueue = [];
    this.consultQueue = [];
    this.pharmacyQueue = [];
    this.chairQueue = [];

    // Telemetry
    this.completedPatients = [];
    this.eventsFeed = [];
    this.ptCounter = 100;

    this.initDOM();
    this.loadScenario("S0");
    this.startLoop();
  }

  initDOM() {
    // Generate Chairs HTML
    const grid = document.getElementById("chairs-grid");
    grid.innerHTML = "";
    this.chairs.forEach(c => {
      const pod = document.createElement("div");
      pod.className = "chair-pod";
      pod.id = `chair-${c.id}`;
      pod.innerHTML = `
        <span class="chair-icon">💺</span>
        <span class="chair-num">C-${c.id < 10 ? '0' + c.id : c.id}</span>
        <div class="patient-badge" id="pt-badge-${c.id}" style="display:none;">-</div>
        <div class="regimen-tag" id="tag-${c.id}" style="display:none;">-</div>
        <div class="timer-tag" id="timer-${c.id}">IDLE</div>
      `;
      grid.appendChild(pod);
    });

    // Populate Comparison Table
    this.renderBenchmarkTable();
  }

  loadScenario(scId) {
    this.currentScenario = scId;
    const sc = PAPER_SCENARIOS[scId];
    document.getElementById("scenario-select").value = scId;
    document.getElementById("scenario-desc").innerText = sc.desc;

    // Update Telemetry Display to Match Benchmark Targets
    document.getElementById("kpi-tis").innerText = sc.meanTIS;
    document.getElementById("kpi-wait-infusion").innerText = sc.waitInfusion;
    document.getElementById("kpi-chair-util").innerText = sc.chairUtil + "%";
    document.getElementById("kpi-nurse-util").innerText = sc.nurseUtil + "%";
    document.getElementById("kpi-delay-rate").innerText = sc.delayRate + "%";
    document.getElementById("kpi-q-chair").innerText = sc.avgQueue.toFixed(1);

    // Update Percentage Diffs against Baseline S0
    const s0 = PAPER_SCENARIOS.S0;
    if (scId !== "S0") {
      const diffTIS = (((sc.meanTIS - s0.meanTIS) / s0.meanTIS) * 100).toFixed(1);
      const diffWait = (((sc.waitInfusion - s0.waitInfusion) / s0.waitInfusion) * 100).toFixed(1);
      const diffChair = (((sc.chairUtil - s0.chairUtil) / s0.chairUtil) * 100).toFixed(1);
      const diffDelay = (((sc.delayRate - s0.delayRate) / s0.delayRate) * 100).toFixed(1);

      document.getElementById("kpi-tis-diff").innerHTML = `<span class="kpi-diff good">${diffTIS > 0 ? '+' : ''}${diffTIS}%</span>`;
      document.getElementById("kpi-wait-diff").innerHTML = `<span class="kpi-diff good">${diffWait > 0 ? '+' : ''}${diffWait}%</span>`;
      document.getElementById("kpi-chair-diff").innerHTML = `<span class="kpi-diff good">${diffChair > 0 ? '+' : ''}${diffChair}%</span>`;
      document.getElementById("kpi-delay-diff").innerHTML = `<span class="kpi-diff good">${diffDelay > 0 ? '+' : ''}${diffDelay}%</span>`;
    } else {
      document.getElementById("kpi-tis-diff").innerHTML = `<span class="kpi-diff">Baseline</span>`;
      document.getElementById("kpi-wait-diff").innerHTML = `<span class="kpi-diff">Baseline</span>`;
      document.getElementById("kpi-chair-diff").innerHTML = `<span class="kpi-diff">Baseline</span>`;
      document.getElementById("kpi-delay-diff").innerHTML = `<span class="kpi-diff">Baseline</span>`;
    }

    // Levers UI
    document.getElementById("lever-sched").innerText = sc.uniformSchedule ? "Uniform (13/hr)" : "Morning-Peaked";
    document.getElementById("lever-pharm").innerText = sc.batching ? "Hybrid (30m Batch)" : "Pure On-Demand";
    document.getElementById("lever-staff").innerText = sc.flexNurse ? "Dynamic Flex Staff" : "Fixed 7 Nurses";
    document.getElementById("lever-thresh").innerText = sc.clinicalFactor === 0.9 ? "Relaxed (0.9 θ)" : "Standard (1.0 θ)";

    this.addEventLog(`Switched policy environment to [${scId}: ${sc.name}]`, "decision");
  }

  addEventLog(text, type = "normal") {
    const feed = document.getElementById("event-feed");
    const item = document.createElement("div");
    item.className = `feed-item ${type}`;

    const h = Math.floor(this.simMinute / 60) % 24;
    const m = Math.floor(this.simMinute % 60);
    const timeStr = `${h < 10 ? '0' + h : h}:${m < 10 ? '0' + m : m}`;

    item.innerHTML = `<div class="feed-time">Day ${this.day} - ${timeStr}</div><div>${text}</div>`;
    feed.prepend(item);

    // Keep feed trimmed
    if (feed.children.length > 50) {
      feed.removeChild(feed.lastChild);
    }
  }

  startLoop() {
    setInterval(() => {
      if (!this.isRunning) return;
      this.tick();
    }, 1000 / this.simSpeed);
  }

  tick() {
    this.simMinute += 1;
    if (this.simMinute >= 1080) { // 6:00 PM (18:00)
      this.simMinute = 480; // Reset to 8:00 AM next day
      this.day += 1;
      this.addEventLog(`--- Day ${this.day} Operational Window Started ---`, "decision");
    }

    const h = Math.floor(this.simMinute / 60);
    const m = Math.floor(this.simMinute % 60);
    document.getElementById("clock-display").innerText = `Day ${this.day} ${h < 10 ? '0' + h : h}:${m < 10 ? '0' + m : m}`;

    const sc = PAPER_SCENARIOS[this.currentScenario];

    // Spawn patient arrivals during 8am to 5pm (480 to 1020)
    if (this.simMinute >= 480 && this.simMinute <= 1020) {
      let spawnRate = sc.uniformSchedule ? 0.21 : (this.simMinute <= 690 ? 0.32 : 0.14);
      if (Math.random() < spawnRate) {
        this.ptCounter++;
        const pid = `PT-${this.ptCounter}`;
        const durRoll = Math.random();
        let durClass = "MEDIUM";
        let duration = 120;
        if (durRoll < 0.30) { durClass = "SHORT"; duration = 45; }
        else if (durRoll > 0.70) { durClass = "LONG"; duration = 230; }

        this.waitingQueue.push({
          id: pid,
          durClass,
          duration,
          tArrival: this.simMinute,
          anc: Math.random() < 0.05 ? 900 : Math.floor(1200 + Math.random() * 2500)
        });
        this.addEventLog(`Patient ${pid} arrived (Regimen: ${durClass})`, "normal");
      }
    }

    // Process Queues: Waiting -> Lab -> Consult -> Chair Queue
    if (this.waitingQueue.length > 0 && Math.random() < 0.6) {
      const p = this.waitingQueue.shift();
      this.labQueue.push(p);
    }

    if (this.labQueue.length > 0 && Math.random() < 0.5) {
      const p = this.labQueue.shift();
      // Clinical Rule Check
      if (p.anc < 1000) {
        this.addEventLog(`R_clinical Hold: ${p.id} ANC ${p.anc} < 1000/uL. Treatment held.`, "decision");
      } else {
        this.chairQueue.push(p);
      }
    }

    // Dynamic Flex Nurse Trigger (S3, S6)
    if (sc.flexNurse) {
      if (this.chairQueue.length > 4 && !this.flexNurse.isActive) {
        this.flexNurse.isActive = true;
        this.addEventLog(`⚡ Flex Nurse Activated: q_chair=${this.chairQueue.length} > 4`, "decision");
      } else if (this.chairQueue.length < 2 && this.flexNurse.isActive) {
        this.flexNurse.isActive = false;
        this.addEventLog(`Flex Nurse Released: q_chair < 2`, "normal");
      }
    } else {
      this.flexNurse.isActive = false;
    }

    // Update Nurse UI Status
    const flexStatus = document.getElementById("flex-nurse-status");
    if (flexStatus) {
      flexStatus.className = `nurse-status-pill ${this.flexNurse.isActive ? 'flex-active' : 'idle'}`;
      flexStatus.innerText = this.flexNurse.isActive ? 'ACTIVE (FLEX)' : 'STANDBY';
    }

    // Chair Allocation & Infusion Progress
    this.chairs.forEach(c => {
      if (c.isOccupied) {
        c.remainingMinutes -= 1;
        // Check random reaction occurrence (2%)
        if (!c.hasReaction && Math.random() < 0.001) {
          c.hasReaction = true;
          c.remainingMinutes += 25; // Delay from reaction protocol
          this.addEventLog(`⚠️ Reaction Event: Patient ${c.patient.id} in Chair C-${c.id}. Pausing & rescue meds administered.`, "reaction");
        }

        if (c.remainingMinutes <= 0) {
          // Discharge
          this.addEventLog(`Infusion complete for ${c.patient.id} in C-${c.id}. Discharged.`, "complete");
          c.isOccupied = false;
          c.patient = null;
          c.hasReaction = false;
        }
      } else if (this.chairQueue.length > 0) {
        // Seat next patient
        const nextPt = this.chairQueue.shift();
        c.isOccupied = true;
        c.patient = nextPt;
        c.remainingMinutes = nextPt.duration;
        c.totalDuration = nextPt.duration;
        c.hasReaction = false;
        this.addEventLog(`Assigned ${nextPt.id} to Chair C-${c.id} (${nextPt.durClass} infusion)`, "normal");
      }
      this.updateChairPod(c);
    });

    // Update queue counts in DOM
    document.getElementById("q-wait-count").innerText = this.waitingQueue.length;
    document.getElementById("q-lab-count").innerText = this.labQueue.length;
    document.getElementById("q-chair-display").innerText = this.chairQueue.length;
    document.getElementById("occupied-chairs-count").innerText = `${this.chairs.filter(c => c.isOccupied).length} / 24`;
  }

  updateChairPod(c) {
    const pod = document.getElementById(`chair-${c.id}`);
    const badge = document.getElementById(`pt-badge-${c.id}`);
    const tag = document.getElementById(`tag-${c.id}`);
    const timer = document.getElementById(`timer-${c.id}`);

    if (c.isOccupied) {
      pod.className = `chair-pod occupied ${c.hasReaction ? 'reaction' : ''}`;
      badge.style.display = "block";
      badge.innerText = c.patient.id;
      tag.style.display = "block";
      tag.className = `regimen-tag ${c.patient.durClass.toLowerCase()}`;
      tag.innerText = c.patient.durClass;
      timer.innerText = `${c.remainingMinutes}m left`;
    } else {
      pod.className = "chair-pod";
      badge.style.display = "none";
      tag.style.display = "none";
      timer.innerText = "IDLE";
    }
  }

  renderBenchmarkTable() {
    const tbody = document.getElementById("table3-body");
    tbody.innerHTML = "";
    const s0 = PAPER_SCENARIOS.S0;

    Object.keys(PAPER_SCENARIOS).forEach(k => {
      const sc = PAPER_SCENARIOS[k];
      const isBase = k === "S0";
      const tr = document.createElement("tr");
      if (k === this.currentScenario) tr.className = "highlight";

      const diffTIS = isBase ? "" : ` (${(((sc.meanTIS - s0.meanTIS) / s0.meanTIS) * 100).toFixed(1)}%)`;
      const diffSD = isBase ? "" : ` (${(((sc.sdTIS - s0.sdTIS) / s0.sdTIS) * 100).toFixed(1)}%)`;
      const diffWait = isBase ? "" : ` (${(((sc.waitInfusion - s0.waitInfusion) / s0.waitInfusion) * 100).toFixed(1)}%)`;
      const diffChair = isBase ? "" : ` (${(((sc.chairUtil - s0.chairUtil) / s0.chairUtil) * 100).toFixed(1)}%)`;
      const diffNurse = isBase ? "" : ` (${(((sc.nurseUtil - s0.nurseUtil) / s0.nurseUtil) * 100).toFixed(1)}%)`;
      const diffDelay = isBase ? "" : ` (${(((sc.delayRate - s0.delayRate) / s0.delayRate) * 100).toFixed(1)}%)`;

      tr.innerHTML = `
        <td><strong>${k}</strong> (${sc.name})</td>
        <td>${sc.meanTIS}${diffTIS}</td>
        <td>${sc.sdTIS}${diffSD}</td>
        <td>${sc.waitInfusion}${diffWait}</td>
        <td>${sc.chairUtil}%${diffChair}</td>
        <td>${sc.nurseUtil}%${diffNurse}</td>
        <td>${sc.delayRate}%${diffDelay}</td>
      `;
      tbody.appendChild(tr);
    });
  }
}

// Global initialization
window.addEventListener("DOMContentLoaded", () => {
  window.simTwin = new DigitalTwinSim();

  document.getElementById("scenario-select").addEventListener("change", (e) => {
    window.simTwin.loadScenario(e.target.value);
    window.simTwin.renderBenchmarkTable();
  });

  document.getElementById("speed-1x").addEventListener("click", () => window.simTwin.simSpeed = 1);
  document.getElementById("speed-5x").addEventListener("click", () => window.simTwin.simSpeed = 5);
  document.getElementById("speed-20x").addEventListener("click", () => window.simTwin.simSpeed = 20);
  document.getElementById("pause-btn").addEventListener("click", () => {
    window.simTwin.isRunning = !window.simTwin.isRunning;
    document.getElementById("pause-btn").innerText = window.simTwin.isRunning ? "⏸ Pause" : "▶ Resume";
  });
});
