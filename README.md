<div align="center">

# Chakravyuh Bot — RoboRashtra 2026 1st Runner-Up

**Hybrid High-Speed Line Follower + Sub-Millisecond Neural-Network Maze Solver on Teensy 4.1**

[![RoboRashtra 2026](https://img.shields.io/badge/RoboRashtra%202026-1st%20Runner--Up-ef4444?style=for-the-badge)]()
[![MCU](https://img.shields.io/badge/Hardware-Teensy%204.1-blue?style=for-the-badge)]()
[![C++](https://img.shields.io/badge/Firmware-C%2B%2B%20%2B%20NN-00599C?style=for-the-badge)]()

<img src="docs/assets/hero_bento.png" alt="Chakravyuh Bot Bento Showcase" width="100%" />

</div>

---

## Overview
Built during a **16-hour lab lockdown** for **RoboRashtra 2026** (*PCCOE&R Ravet*), **Chakravyuh Bot** switches seamlessly between deterministic high-speed line following and an onboard **sub-millisecond neural network** for real-time maze solving with encoder-locked 90° turns.

## Control Architecture
```mermaid
flowchart LR
  SENS["IR Array + N20 Motor Encoders"] --> FSM["Hybrid Mode Supervisor"]
  FSM -->|Track| PID["High-Speed PID Line Follower"]
  FSM -->|Maze| NN["Teensy 4.1 Neural Network (< 1 ms)"]
  PID --> MOT["Closed-Loop Motor Control (90° Locked)"]
  NN --> MOT
```

## Outcomes
- **1st Runner-Up** at RoboRashtra 2026 (`₹10,000` cash prize).
- Featured on the front page of *Maval Maza*.

---
Built by **Harsh Pandhe** · [Portfolio](https://harshpandhe.com) · [LinkedIn](https://www.linkedin.com/in/harshpandhe/)
