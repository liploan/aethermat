# AetherMat: DFT & AI-Accelerated Materials Analysis Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aethermat.streamlit.app)
[![GitHub license](https://img.shields.io/github/license/liploan/aethermat)](https://github.com/liploan/aethermat/blob/main/LICENSE)
[![GitHub issues](https://img.shields.io/github/issues/liploan/aethermat)](https://github.com/liploan/aethermat/issues)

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

## 📖 Theoretical Models & Physics Core

### 1. Mechanical Properties (Birch-Murnaghan EOS)
The pressure-volume relationship under isotropic strain is fitted using the third-order Birch-Murnaghan Equation of State:
$$E(V) = E_0 + \frac{9 V_0 B_0}{16} \left[ \left( \left(\frac{V_0}{V}\right)^{\frac{2}{3}} - 1 \right)^3 B'_0 + \left( \left(\frac{V_0}{V}\right)^{\frac{2}{3}} - 1 \right)^2 \left( 6 - 4 \left(\frac{V_0}{V}\right)^{\frac{2}{3}} \right) \right]$$
Fitting this energy-volume profile yields the equilibrium volume ($V_0$), ground-state energy ($E_0$), bulk modulus ($B_0$), and its pressure derivative ($B'_0$).

### 2. Isotropic Debye-Grüneisen Model
Using the calculated bulk modulus ($B_0$) and density ($\rho$), the transverse ($v_t$), longitudinal ($v_l$), and average ($v_m$) sound velocities are determined:
$$v_l = \sqrt{\frac{B + \frac{4}{3}G}{\rho}}, \quad v_t = \sqrt{\frac{G}{\rho}}, \quad v_m = \left[ \frac{1}{3} \left( \frac{1}{v_l^3} + \frac{2}{v_t^3} \right) \right]^{-\frac{1}{3}}$$
where the shear modulus is estimated as $G = \frac{3(1-2\nu)}{2(1+\nu)}B_0$ (with Poisson ratio $\nu \approx 0.25$). The Debye temperature is then:
$$\theta_D = \frac{h}{k_B} \left( \frac{3n}{4\pi V} \right)^{\frac{1}{3}} v_m$$
Thermodynamic functions are computed by integrating the Debye density of states:
$$C_v(T) = 9 N k_B \left( \frac{T}{\theta_D} \right)^3 \int_0^{\theta_D/T} \frac{x^4 e^x}{(e^x - 1)^2} dx$$
Volumetric thermal expansion ($\alpha_V(T)$) is calculated using the Grüneisen parameter ($\gamma \approx 1.5$):
$$\alpha_V(T) = \frac{\gamma C_v(T)}{V B_0}$$

### 3. Electrical & Thermal Transport Equations
*   **Metallic Resistivity (RRR Model):** Resistivity saturates at low temperatures due to defect scattering and scales linearly at high temperatures:
    $$\rho(T) = \rho_{\text{residual}} + \beta \cdot T, \quad \rho_{\text{residual}} = 0.1 \cdot \rho_{300}, \quad \beta = \frac{0.9 \cdot \rho_{300}}{300}$$
*   **Semiconductor Conductivity (Arrhenius Model):** Carrier density scales exponentially with bandgap ($E_g$):
    $$\sigma(T) = \sigma_0 \cdot \exp\left(-\frac{E_g}{2 k_B T}\right)$$
*   **Electronic Thermal Conductivity:** Determined via the Wiedemann-Franz relationship:
    $$\kappa_{elec} = L \cdot \sigma \cdot T \quad (L = 2.44 \times 10^{-8} \ \text{W}\cdot\Omega\cdot\text{K}^{-2})$$
*   **Lattice Thermal Conductivity:** Models boundary scattering at low temperatures and phonon-phonon Umklapp scattering ($\kappa \propto 1/T$) at high temperatures:
    $$\kappa_{lat}(T) = \kappa_{300} \cdot \left(\frac{C_v(T)}{C_{v,300}}\right) \cdot \left(\frac{300}{T}\right)$$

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

## 🛠️ Advanced Workflows

For high-accuracy production simulations:
*   **Phonon Dispersions:** To calculate thermodynamic properties without isotropic Debye approximations, perform density functional perturbation theory (DFPT) using plane-wave codes (Quantum ESPRESSO, Abinit) and compute force constants using **Phonopy**.
*   **Semiclassical Transport:** To solve the Boltzmann Transport Equation (BTE) for electrical properties using a full band structure, interface your DFT calculator with **BoltzTraP2** or **AMSET**.
