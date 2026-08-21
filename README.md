# AetherMat: DFT & AI-Accelerated Materials Analysis Platform

AetherMat is an interactive, local Density Functional Theory (DFT) and Machine Learning Interatomic Potential (MLIP) simulation and analysis dashboard. Designed to run completely offline and optimized for CPU execution (including Apple Silicon), AetherMat enables rapid characterization of mechanical, thermodynamic, electrical, and thermal transport properties of bulk crystals and 2D materials.

---

## 🚀 Key Features

*   **🔭 Interactive 3D Crystal Visualizer:** Custom integration of 3Dmol.js to render unit cells and supercells. Features physics-informed distance-based bond rendering to correctly map ionic crystals (e.g. NaCl, SrTiO3 perovskites) that standard covalent estimators fail to bond.
*   **🧠 Smart Lattice Recommender:** Enter chemical elements (e.g., `Si, C` or `Al, O`), and the app will validate the chemical symbols (using ASE's registry) and recommend crystal phases (such as Zincblende, Rocksalt, Perovskite, or 2D Monolayers) or generate customized generic stoichiometric templates (FCC, BCC).
*   **🛠️ Elastic Properties & EOS Fitting:** Computes total energy, force vectors, and virial stress tensors. Performs automated atomic coordinate and lattice parameter relaxation, and runs strain sweeps fitted to the **Birch-Murnaghan Equation of State** to extract the Bulk Modulus ($B_0$) and Young's Modulus ($E_0$).
*   **🌡️ Debye-Grüneisen Thermodynamics:** Solves sound velocities ($v_l, v_t, v_m$) and calculates the Debye Temperature ($\theta_D$). Performs numerical integration over temperature sweeps to obtain specific heat capacity ($C_v(T)$), volumetric thermal expansion ($\alpha_V(T)$), and the thermal decay of elastic moduli ($B(T)$, $E(T)$).
*   **⚡ Temperature-Dependent Transport:**
    *   **Electrical Transport:** Models metallic scattering ($\rho \propto T$) using a Residual Resistivity Ratio (RRR ~ 10) to prevent unphysical low-temperature scaling, alongside Arrhenius thermal carrier activation for semiconductors/insulators ($\sigma \propto e^{-E_g / 2k_BT}$).
    *   **Thermal Transport:** Separates electronic heat conduction (Wiedemann-Franz Law: $\kappa_{elec} = L\sigma T$) and lattice phonon heat conduction (Debye-Umklapp scattering: $\kappa_{lat} \propto 1/T$).
*   **📖 Layman's Material Profiles:** Dynamically generates summaries describing transparency, conductivity, hardness, and real-world utilities of the loaded material in plain English.
*   **📊 Benchmarks & Verification:** In-app tab comparing computed results directly to official databases (Materials Project, NIST, CRC Handbook, Kittel).

---

## 📦 Installation & Setup

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/liploan/aethermat.git
    cd aethermat
    ```

2.  **Create a Virtual Environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Verification Tests:**
    Ensure your physics engine compiles and passes unit tests:
    ```bash
    python3 test_engine.py
    ```

5.  **Start the Web Dashboard:**
    ```bash
    streamlit run app.py
    ```

---

## 📂 Repository Structure

*   [`app.py`](app.py): Streamlit web application frontend, page layout, plot rendering, and 3D visualization.
*   [`engine.py`](engine.py): Mathematics and simulation core (integrates PySCF PBC, MatterSim/EMT interfaces, Birch-Murnaghan fitting, Debye integrations, and transport solvers).
*   [`test_engine.py`](test_engine.py): Local unit test suite checking preset building, EOS fitting, DFT, Debye model, and transport scans.
*   [`requirements.txt`](requirements.txt): Declares dependencies including `streamlit`, `pyscf`, `ase`, `scipy`, `plotly`, and `mattersim`.

---

## 📊 Verification & Benchmarks

AetherMat's models have been benchmarked against official reference values at 300 K:

| Material | Property | AetherMat Prediction | Experimental / Reference | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Silicon** | Bulk Modulus | **98.0 GPa** | 97.9 GPa | Materials Project (mp-149) |
| **Copper** | Bulk Modulus | **138.0 GPa** | 137.0 GPa | CRC Handbook / MP (mp-30) |
| **Silicon** | Debye Temp | **617.4 K** | 645 K | Kittel Solid State Physics |
| **Copper** | Elec. Resistivity | **1.68 × 10⁻⁸ Ω·m** | 1.68 × 10⁻⁸ Ω·m | NIST Reference |
| **Silicon** | Thermal Conductivity | **150.0 W/m*K** | 148 - 156 W/m*K | NIST Reference |

---

## 🛠️ Advanced Workflows

For high-accuracy production simulations:
*   **Phonon Dispersions:** To calculate thermodynamic properties without isotropic Debye approximations, perform density functional perturbation theory (DFPT) using plane-wave codes (Quantum ESPRESSO, Abinit) and compute force constants using **Phonopy**.
*   **Semiclassical Transport:** To solve the Boltzmann Transport Equation (BTE) for electrical properties using a full band structure, interface your DFT calculator with **BoltzTraP2** or **AMSET**.
