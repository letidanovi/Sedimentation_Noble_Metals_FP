# Sedimentation of Noble Metal Particles in an Airlift Reactor

**MSc Thesis — Letizia Danovi**  
TU Delft / Reactor Institute Delft  
ENDURANCE Project (EU Molten Salt Reactor research)

## Reason

This repository contains the data analysis scripts developed for the
experimental study of noble metal particle transport and sedimentation
in a laboratory-scale airlift column, used as a surrogate system for
Molten Salt Reactor (MSR) conditions.

This work investigates helium
bubbling as a removal strategy, using nickel particles
(ρ = 8900 kg/m³, d = 0.5–10 µm) in an air–water column as surrogates.

Three research questions are addressed:
1. **Flow characterisation** — hydrodynamic properties of the bubble column
2. **Particle removal** — flotation efficiency in the airlift system
3. **Surface deposition** — fraction of particle inventory adhering to internal surfaces

## Repository structure## Scripts

| File | Description |
|------|-------------|
| `LDA.py` | Parses DXEX v5 `.txt` files; computes mean axial velocity U(z), turbulence intensity TI(r), and cycle time τ across downcomer height levels |
| `bubble_tracking.py` | Processes video frames to detect and track bubbles; outputs equivalent diameter and rise velocity distributions (scale: 0.31 mm/px) |
| `particle_analysis.ipynb` | Analyses on recovery and sedimentation particles' data |

## Requirements

```bash
pip install numpy pandas matplotlib
```

## Usage

Place raw `.txt` (LDA) or image files in the working directory, then run:

```bash
python LDA.py
python bubble_tracking.py
```

Outputs (`.csv`, `.pdf`, `.png`) are saved in the working directory.
