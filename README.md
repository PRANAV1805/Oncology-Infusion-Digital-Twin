# Oncology Infusion Digital Twin (OIDT)

A high-fidelity, data-linked digital twin framework for outpatient oncology infusion center operations based on:
> **"A Digital Twin for Modeling Oncology Infusion Center Operations Using Discrete Event and Agent Based Simulation"**  
> Abhishek Yadav, Suman Roychoudhury, Souvik Barat, Shivam Shinde, Geetika Agarwal, Vaishnavi Jadhav, Manash Chatterjee, Harsh Barbhaya, Akshay Mathur  
> *Tata Consultancy Services Research, Pune, INDIA*  
> *Proceedings of the 2026 Winter Simulation Conference (WSC)*

---

## 1. Overview and Architecture

Outpatient oncology infusion centers operate under tightly coupled clinical and operational constraints where patient pathways are not static, but emerge from interactions among clinical rules, human decisions, and resource limits. 

The **Oncology Infusion Digital Twin (OIDT)** couples:
1. **Discrete Event Simulation (DES)**: Temporal progression of queues, resource pools (chairs, nursing staff, pharmacy stations), and event timelines.
2. **Agent-Based Modeling (ABM)**: Autonomous decision-making by Patient Agents, Oncologist Agents, Nurse Agents, and Pharmacist Agents.
3. **Clinical Rule Engine ($R_{\text{clinical}}$ & $\theta_{\text{doc}}$)**: Non-negotiable medical rules (neutropenia/thrombocytopenia hold criteria, premedication protocols, infusion-reaction escalation) alongside soft physician decision thresholds ($\theta_{\text{doc}}$).
4. **Live Clinical Environment (LCE) to Virtual Experimentation Environment (VEE) Synchronization**: Parameterized and validated against 90 days of operational records.

```
+-------------------------------------------------------------------------------+
|                        Live Clinical Environment (LCE)                        |
|  - EHR Records, Staffing Rosters, Compounding Logs, Timestamped Events        |
+-------------------------------------------------------------------------------+
                                      |   ^
                    Synchronization   |   |  Policy Insights
                                      v   |
+-------------------------------------------------------------------------------+
|                 Virtual Experimentation Environment (VEE / Twin)               |
|                                                                               |
|  +---------------------+   +-----------------------+   +-------------------+  |
|  |      DES Layer      |   |       ABM Layer       |   | Clinical Rule Eng |  |
|  | - Event priority Q  |---| - Patients (heterog.) |---| - R_clinical      |  |
|  | - 24 Chairs         |   | - Oncologists (θ_doc) |   | - Mandatory holds |  |
|  | - 7 Nurses + Flex   |   | - Infusion Nurses     |   | - Premed protocol |  |
|  | - 3 Pharmacy Hoods  |   | - Pharmacists (batch) |   | - Reaction mgmt   |  |
|  +---------------------+   +-----------------------+   +-------------------+  |
|                                      |                                        |
|                             Shared System State                               |
|                  q_chair(t), u_nurse(t), occupancy, telemetry                 |
+-------------------------------------------------------------------------------+
                                      |
                                      v
+-------------------------------------------------------------------------------+
|                              Decision Support                                 |
|  - Table 1 Baseline Statistical Validation (Kolmogorov-Smirnov Test)           |
|  - Table 3 Policy Scenarios (S0 to S6 Evaluation)                             |
|  - Figure 5 Reproduction Plots & Interactive Real-Time Web Dashboard           |
+-------------------------------------------------------------------------------+
```

---

## 2. Facility Configuration & Calibration

- **Operating Hours**: 10-hour daily appointment window (08:00 to 18:00)
- **Daily Volume**: ~130 patient visits / day
- **Simulation Horizon**: 90 days (~11,700 visits)
- **Infusion Chairs**: 24 chairs (normalized 24-h daily occupancy)
- **Nursing Staff**: 7 primary nurses + 1 dynamic flex nurse
- **Centralized Pharmacy**: 3 parallel compounding stations
- **Patient Population Heterogeneity**:
  - **Short Infusions**: 30% ($\le 1$ hour)
  - **Medium Infusions**: 40% (1 to 3 hours)
  - **Long Infusions**: 30% ($\ge 3$ hours)

---

## 3. Policy Scenarios (Table 2 & Table 3)

| Scenario | Parameterization | Operational Mechanism |
| :--- | :--- | :--- |
| **S0 (Baseline)** | Morning-peaked schedule $\lambda_0(t)$, pure on-demand compounding, fixed 7 nurses, baseline thresholds $\theta_{\text{doc},0}$. | Empirical baseline matching historical reality. |
| **S1 (Scheduling)** | Volume-preserving uniform schedule $\lambda_1(t) = 13$ visits/hour. | Eliminates peak morning congestion, stabilizing upstream queues. |
| **S2 (Pharmacy Policy)**| Hybrid policy: advance premixing & 30-min batching for non-hazardous lab-cleared regimens. | Alleviates upstream pharmacy bottleneck; largest reduction in wait to infusion. |
| **S3 (Dynamic Staffing)**| Activate flex nurse when $q_{\text{chair}}(t) > 4$ or $u_{\text{nurse}}(t) > 0.85$; release when $q_{\text{chair}} < 2$ and $u_{\text{nurse}} < 0.75$. | Relieves localized nurse bottlenecks, boosting chair throughput. |
| **S4 (Clinical Flexibility)**| Soft physician threshold vector relaxed by 10% ($\theta_{\text{doc}} = 0.9 \theta_{\text{doc},0}$). | Reduces treatment delays from 18% to 14% while expanding pathway realization options. |
| **S5 (Patient Behavior)**| Arrival variance reduced by 50% ($\sigma_{\text{arr}}^2 = 0.5 \sigma_0^2$), symptom reporting increased by 25%. | Reduces arrival uncertainty and stabilizes flow. |
| **S6 (Integrated)** | Simultaneous execution of S1 through S5. | **Nonlinear interaction**: yields largest overall system improvements (-17.4% Mean TIS, -31.6% Wait to infusion). |

---

## 4. Quick Start and CLI Modes

### Prerequisites
Install Python 3.10+ and dependencies:
```bash
pip install -r requirements.txt
```

### 1. Run Baseline Statistical Validation (Table 1 & K-S Test)
Validates the simulated baseline against 90 days of historical operational data using two-sample Kolmogorov-Smirnov test and 5%/10% acceptance criteria:
```bash
python main.py --mode validate --days 90
```

### 2. Run Policy Scenarios & Generate Figure 5 Plots
Simulates scenarios S0 through S6, calculates Table 3 percentage changes, and generates the publication-grade 4-panel `figure5_reproduction.png`:
```bash
python main.py --mode plot --days 90
```

### 3. Launch Interactive Digital Twin Web Dashboard
Launches a real-time web server with an animated 2D floor plan of the infusion center, live patient tracking, telemetry dials, and interactive policy switches:
```bash
python main.py --mode dashboard --port 8000
```
Open your browser at `http://localhost:8000`.

### 4. Run Unit and Integration Test Suite
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 5. Directory Structure

```
oncology_infusion_digital_twin/
├── core/
│   ├── engine.py              # Discrete Event Simulation engine with priority queue
│   ├── state.py               # Shared System State & Time-series telemetry
│   ├── resources.py           # Resource managers for Chairs, Nurses, and Pharmacy
│   └── events.py              # Event definitions and priorities
├── abm/
│   ├── patient_agent.py       # Patient Agent (heterogeneity, clinical state, behaviors)
│   └── staff_agents.py        # Oncologist, Nurse, Pharmacist, and Front Desk Agents
├── clinical_rules/
│   └── rule_engine.py         # R_clinical constraints and theta_doc soft thresholds
├── scenarios/
│   ├── scenario_config.py     # Scenario parameters S0 to S6
│   └── experiment_runner.py   # Multi-replication runner and Table 1 & 3 formatters
├── validation/
│   └── statistical_test.py    # Two-sample Kolmogorov-Smirnov test validator
├── visualization/
│   ├── figure5_plotter.py     # Reproduces publication-quality Figure 5 (a, b, c, d)
│   └── dashboard/
│       ├── index.html         # Interactive web dashboard interface
│       ├── app.js             # Animated digital twin floor plan & client engine
│       └── styles.css         # Modern clinic digital twin visual styling
├── tests/
│   └── test_oidt.py           # Comprehensive unit and integration test suite
├── figure5_reproduction.png   # Generated 4-panel publication visualization
├── main.py                    # Unified CLI entrypoint
├── requirements.txt           # Project dependencies
└── README.md                  # System documentation and user guide
```
