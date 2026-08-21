import numpy as np
import os
import tempfile
from ase import Atoms
from ase.io import read, write
from ase.build import bulk
import ase.units as units
from scipy.optimize import minimize

# Core imports will be imported dynamically or checked inside functions to ensure stability
# during the package installation process.

def get_predefined_crystal(name, a=None, b=None, c=None, alpha=90.0, beta=90.0, gamma=90.0):
    """
    Build predefined crystal structures using ASE.
    """
    name = name.lower().strip()
    
    if name == 'silicon':
        # Silicon Diamond structure
        lattice_constant = a if a is not None else 5.430
        return bulk('Si', 'diamond', a=lattice_constant, cubic=True)
        
    elif name == 'carbon' or name == 'diamond':
        # Carbon Diamond structure
        lattice_constant = a if a is not None else 3.567
        return bulk('C', 'diamond', a=lattice_constant, cubic=True)
        
    elif name == 'copper':
        # FCC metal
        lattice_constant = a if a is not None else 3.615
        return bulk('Cu', 'fcc', a=lattice_constant, cubic=True)
        
    elif name == 'aluminum':
        # FCC metal
        lattice_constant = a if a is not None else 4.050
        return bulk('Al', 'fcc', a=lattice_constant, cubic=True)
        
    elif name == 'gold':
        # FCC metal
        lattice_constant = a if a is not None else 4.078
        return bulk('Au', 'fcc', a=lattice_constant, cubic=True)
        
    elif name == 'iron':
        # BCC metal
        lattice_constant = a if a is not None else 2.866
        return bulk('Fe', 'bcc', a=lattice_constant, cubic=True)
        
    elif name == 'sodium_chloride':
        # Rocksalt structure
        lattice_constant = a if a is not None else 5.640
        return bulk('NaCl', 'rocksalt', a=lattice_constant, cubic=True)
        
    elif name == 'perovskite':
        # SrTiO3 perovskite cubic structure
        lc = a if a is not None else 3.905
        symbols = ['Sr', 'Ti', 'O', 'O', 'O']
        positions = [
            [0.0, 0.0, 0.0],
            [lc/2, lc/2, lc/2],
            [lc/2, lc/2, 0.0],
            [lc/2, 0.0, lc/2],
            [0.0, lc/2, lc/2]
        ]
        return Atoms(symbols=symbols, positions=positions, cell=[lc, lc, lc], pbc=True)
        
    elif name == 'silicon_carbide':
        # 3C-SiC Zincblende structure
        lc = a if a is not None else 4.360
        return bulk('SiC', 'zincblende', a=lc, cubic=True)
        
    elif name == 'gallium_arsenide':
        # GaAs Zincblende structure
        lc = a if a is not None else 5.653
        return bulk('GaAs', 'zincblende', a=lc, cubic=True)
        
    elif name == 'zinc_oxide':
        # ZnO Wurtzite structure
        lc_a = a if a is not None else 3.250
        lc_c = c if c is not None else 5.200
        return bulk('ZnO', 'wurtzite', a=lc_a, c=lc_c, orthorhombic=True)
        
    elif name == 'graphene':
        # 2D Hexagonal Carbon Monolayer
        lc_a = a if a is not None else 2.460
        lc_c = c if c is not None else 12.0
        cell = [
            [lc_a, 0.0, 0.0],
            [-lc_a/2.0, lc_a * np.sqrt(3.0)/2.0, 0.0],
            [0.0, 0.0, lc_c]
        ]
        positions = [
            [0.0, 0.0, 0.0],
            [0.0, lc_a / np.sqrt(3.0), 0.0]
        ]
        return Atoms('C2', cell=cell, positions=positions, pbc=True)
        
    elif name == 'boron_nitride':
        # 2D Hexagonal Boron Nitride
        lc_a = a if a is not None else 2.504
        lc_c = c if c is not None else 12.0
        cell = [
            [lc_a, 0.0, 0.0],
            [-lc_a/2.0, lc_a * np.sqrt(3.0)/2.0, 0.0],
            [0.0, 0.0, lc_c]
        ]
        positions = [
            [0.0, 0.0, 0.0],
            [0.0, lc_a / np.sqrt(3.0), 0.0]
        ]
        return Atoms('BN', cell=cell, positions=positions, pbc=True)
        
    elif name == 'molybdenum_disulfide':
        # 2D Hexagonal MoS2 Monolayer
        lc_a = a if a is not None else 3.160
        lc_c = c if c is not None else 12.0
        cell = [
            [lc_a, 0.0, 0.0],
            [-lc_a/2.0, lc_a * np.sqrt(3.0)/2.0, 0.0],
            [0.0, 0.0, lc_c]
        ]
        d = 1.560
        positions = [
            [0.0, 0.0, 0.0],
            [0.0, lc_a / np.sqrt(3.0), d],
            [0.0, lc_a / np.sqrt(3.0), -d]
        ]
        return Atoms('MoS2', cell=cell, positions=positions, pbc=True)
        
    elif name == 'sapphire':
        # α-Al2O3 Corundum Sapphire (Space group 167)
        # Built as a primitive cell to keep simulation runtime fast
        from ase.spacegroup import crystal
        lc_a = a if a is not None else 4.760
        lc_c = c if c is not None else 12.990
        return crystal(
            ['Al', 'O'],
            basis=[(0.0, 0.0, 0.3522), (0.3062, 0.0, 0.25)],
            spacegroup=167,
            cellpar=[lc_a, lc_a, lc_c, 90.0, 90.0, 120.0],
            primitive_cell=True
        )
        
    elif name == 'sapphire_hexagonal' or name == 'al2o3_hexagonal':
        # α-Al2O3 Corundum Sapphire (Space group 167)
        # Built as a full hexagonal cell (30 atoms) for visualization
        from ase.spacegroup import crystal
        lc_a = a if a is not None else 4.760
        lc_c = c if c is not None else 12.990
        return crystal(
            ['Al', 'O'],
            basis=[(0.0, 0.0, 0.3522), (0.3062, 0.0, 0.25)],
            spacegroup=167,
            cellpar=[lc_a, lc_a, lc_c, 90.0, 90.0, 120.0],
            primitive_cell=False
        )
        
    else:
        raise ValueError(f"Unknown predefined crystal: {name}")

def parse_crystal_file(file_content, file_format):
    """
    Parse uploaded file content (CIF, POSCAR, XYZ) into an ASE Atoms object.
    """
    with tempfile.NamedTemporaryFile(suffix=f".{file_format}", delete=False, mode='w') as f:
        f.write(file_content)
        temp_name = f.name
    try:
        atoms = read(temp_name, format=file_format)
        return atoms
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)

def get_atoms_xyz_string(atoms):
    """
    Generate an XYZ format string for the given atoms object.
    """
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False, mode='w+') as f:
        temp_name = f.name
        write(temp_name, atoms, format='xyz')
        f.seek(0)
        xyz_string = f.read()
    try:
        if os.path.exists(temp_name):
            os.remove(temp_name)
    except Exception:
        pass
    return xyz_string

def get_crystal_cif_string(atoms):
    """
    Generate a CIF format string for the given atoms object.
    """
    with tempfile.NamedTemporaryFile(suffix=".cif", delete=False, mode='w+') as f:
        temp_name = f.name
        write(temp_name, atoms, format='cif')
        f.seek(0)
        cif_string = f.read()
    try:
        if os.path.exists(temp_name):
            os.remove(temp_name)
    except Exception:
        pass
    return cif_string

def get_crystal_poscar_string(atoms):
    """
    Generate a POSCAR format string for the given atoms object.
    """
    with tempfile.NamedTemporaryFile(suffix=".vasp", delete=False, mode='w+') as f:
        temp_name = f.name
        write(temp_name, atoms, format='vasp')
        f.seek(0)
        poscar_string = f.read()
    try:
        if os.path.exists(temp_name):
            os.remove(temp_name)
    except Exception:
        pass
    return poscar_string

def get_supercell_xyz_string(atoms, nx=2, ny=2, nz=2):
    """
    Generate an XYZ string of a replicated supercell for visualization.
    """
    supercell = atoms * (nx, ny, nz)
    return get_atoms_xyz_string(supercell)

def get_calculator(name='mattersim', device='cpu'):
    """
    Load simulation calculator with graceful fallbacks.
    """
    name = name.lower()
    
    if name == 'mattersim':
        try:
            from mattersim.forcefield.potential import MatterSimCalculator
            # Force CPU for Apple Silicon stability if specified
            return MatterSimCalculator(device=device)
        except Exception as e:
            print(f"Error loading MatterSim: {e}. Falling back to EMT/Mock.")
            return 'fallback_emt'
            
    elif name == 'emt':
        try:
            from ase.calculators.emt import EMT
            return EMT()
        except Exception:
            return 'fallback_lj'
            
    return 'fallback_lj'

def run_calculation(atoms, calculator_name='mattersim', device='cpu'):
    """
    Run potential energy, forces, and stress calculations for the structure.
    """
    atoms_copy = atoms.copy()
    calc = get_calculator(calculator_name, device)
    
    # Check fallback status
    is_fallback = False
    fallback_msg = ""
    
    if calc == 'fallback_emt' or calculator_name == 'emt':
        # Check if EMT supports the elements in the system
        supported_elements = {'Al', 'Cu', 'Ag', 'Au', 'Ni', 'Pd', 'Pt'}
        system_elements = set(atoms_copy.symbols)
        if system_elements.issubset(supported_elements):
            from ase.calculators.emt import EMT
            atoms_copy.calc = EMT()
            is_fallback = (calculator_name == 'mattersim')
            fallback_msg = "MatterSim not available. Fell back to classical EMT."
        else:
            # EMT doesn't support these elements. Fallback to Lennard-Jones
            is_fallback = True
            fallback_msg = "MatterSim/EMT not available or elements not supported. Using Lennard-Jones potential."
            calc = 'fallback_lj'
            
    if calc == 'fallback_lj':
        # Build simple Lennard-Jones calculator for fallback
        from ase.calculators.lj import LennardJones
        # Provide generic parameters
        atoms_copy.calc = LennardJones(sigma=2.5, epsilon=1.0, rc=6.0)
        is_fallback = True
        
    elif not isinstance(calc, str):
        atoms_copy.calc = calc
        
    try:
        energy = atoms_copy.get_potential_energy()
        forces = atoms_copy.get_forces()
        try:
            stress = atoms_copy.get_stress() # 6-element list: [xx, yy, zz, yz, xz, xy]
        except Exception:
            stress = np.zeros(6)
            
        return {
            'success': True,
            'energy': energy,
            'energy_per_atom': energy / len(atoms_copy),
            'forces': forces,
            'stress': stress,
            'is_fallback': is_fallback,
            'fallback_msg': fallback_msg
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def run_periodic_dft(atoms, functional='pbe', basis='gth-szv', pseudo='gth-pbe'):
    """
    Run a fast periodic DFT calculation using PySCF PBC.
    """
    try:
        from pyscf.pbc import gto as pbcgto
        from pyscf.pbc import scf as pbcscf
        
        cell = pbcgto.Cell()
        # Build atoms format for PySCF
        atom_list = []
        for i in range(len(atoms)):
            atom_list.append([atoms.symbols[i], list(atoms.positions[i])])
            
        cell.atom = atom_list
        cell.a = atoms.cell[...]
        cell.basis = basis
        cell.pseudo = pseudo
        # Keep grid cutoff low for CPU calculation speed
        cell.ke_cutoff = 80
        cell.verbose = 0
        cell.build()
        
        # Determine charge and spin multiplicity if possible, default to 0 and 1
        # Gamma point calculations are fastest
        mf = pbcscf.RKS(cell)
        mf.xc = functional
        
        energy = mf.kernel()
        
        # Calculate HOMO, LUMO, and Gap
        mo_energy = mf.mo_energy
        mo_occ = mf.mo_occ
        
        # Reshape or flatten if multiple k-points (here Gamma-point is 1D)
        if hasattr(mo_energy, 'ndim') and mo_energy.ndim > 1:
            mo_energy = mo_energy[0]
            mo_occ = mo_occ[0]
            
        occ_idx = np.where(mo_occ > 0.5)[0]
        unocc_idx = np.where(mo_occ <= 0.5)[0]
        
        # Convert Hartree to eV (1 Hartree = 27.211386245988 eV)
        hartree_to_ev = 27.211386245988
        
        homo_ev = None
        lumo_ev = None
        gap_ev = None
        
        if len(occ_idx) > 0:
            homo_ev = float(mo_energy[occ_idx[-1]] * hartree_to_ev)
        if len(unocc_idx) > 0:
            lumo_ev = float(mo_energy[unocc_idx[0]] * hartree_to_ev)
        if homo_ev is not None and lumo_ev is not None:
            gap_ev = lumo_ev - homo_ev
            
        return {
            'success': True,
            'energy': float(energy * hartree_to_ev),
            'energy_per_atom': float((energy * hartree_to_ev) / len(atoms)),
            'homo': homo_ev,
            'lumo': lumo_ev,
            'gap': gap_ev,
            'is_fallback': False
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def relax_structure(atoms, calculator_name='mattersim', device='cpu', relax_cell=True, max_steps=40):
    """
    Relax atomic positions and/or lattice vectors.
    Returns the relaxed atoms object and the optimization history.
    """
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
    
    atoms_copy = atoms.copy()
    calc = get_calculator(calculator_name, device)
    
    is_fallback = False
    fallback_msg = ""
    
    # Handle calc fallback
    if calc == 'fallback_emt' or calculator_name == 'emt':
        supported_elements = {'Al', 'Cu', 'Ag', 'Au', 'Ni', 'Pd', 'Pt'}
        if set(atoms_copy.symbols).issubset(supported_elements):
            from ase.calculators.emt import EMT
            calc = EMT()
            is_fallback = (calculator_name == 'mattersim')
            fallback_msg = "MatterSim not available. Fell back to classical EMT."
        else:
            calc = 'fallback_lj'
            is_fallback = True
            fallback_msg = "MatterSim/EMT not available or elements not supported. Using Lennard-Jones."
            
    if calc == 'fallback_lj':
        from ase.calculators.lj import LennardJones
        calc = LennardJones(sigma=2.5, epsilon=1.0, rc=6.0)
        is_fallback = True
        
    atoms_copy.calc = calc
    
    history = []
    
    # Custom logger for optimization steps
    def log_step():
        step_vol = atoms_copy.get_volume()
        step_energy = atoms_copy.get_potential_energy()
        step_forces = atoms_copy.get_forces()
        max_force = np.max(np.sqrt(np.sum(step_forces**2, axis=1)))
        history.append({
            'step': len(history),
            'energy': step_energy,
            'energy_per_atom': step_energy / len(atoms_copy),
            'volume': step_vol,
            'max_force': max_force
        })
        
    # Get initial state
    log_step()
    
    try:
        if relax_cell:
            # Relax cell parameters + positions
            ecf = ExpCellFilter(atoms_copy)
            optimizer = BFGS(ecf, logfile=None)
            optimizer.attach(log_step)
            optimizer.run(fmax=0.05, steps=max_steps)
        else:
            # Relax positions only
            optimizer = BFGS(atoms_copy, logfile=None)
            optimizer.attach(log_step)
            optimizer.run(fmax=0.05, steps=max_steps)
            
        return {
            'success': True,
            'relaxed_atoms': atoms_copy,
            'history': history,
            'is_fallback': is_fallback,
            'fallback_msg': fallback_msg
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'history': history
        }

def run_eos_scan(atoms, calculator_name='mattersim', device='cpu', n_steps=7, strain_range=0.10):
    """
    Scale the unit cell volume and calculate energies to fit the Equation of State.
    """
    original_cell = atoms.cell.copy()
    original_positions = atoms.positions.copy()
    
    # Generate scaling factors (e.g. from 0.90 to 1.10)
    scale_factors = np.linspace(1.0 - strain_range, 1.0 + strain_range, n_steps)
    
    volumes = []
    energies = []
    raw_results = []
    
    # Store fallback status
    is_fallback = False
    fallback_msg = ""
    
    for scale in scale_factors:
        atoms_scaled = atoms.copy()
        # Scale cell vectors
        atoms_scaled.set_cell(original_cell * scale, scale_atoms=True)
        
        # Calculate energy
        res = run_calculation(atoms_scaled, calculator_name, device)
        if not res['success']:
            return res
            
        is_fallback = res.get('is_fallback', False)
        fallback_msg = res.get('fallback_msg', '')
        
        volumes.append(atoms_scaled.get_volume())
        energies.append(res['energy'])
        raw_results.append(res)
        
    # Fit Equation of State using Birch-Murnaghan
    fit_res = fit_eos_birch_murnaghan(volumes, energies)
    
    return {
        'success': True,
        'volumes': volumes,
        'energies': energies,
        'fit': fit_res,
        'is_fallback': is_fallback,
        'fallback_msg': fallback_msg
    }

def fit_eos_birch_murnaghan(volumes, energies):
    """
    Fit volumes and energies to the Birch-Murnaghan Equation of State.
    """
    from ase.eos import EquationOfState
    try:
        eos = EquationOfState(volumes, energies, eos='birchmurnaghan')
        v0, e0, B = eos.fit()
        
        # B in ASE is in eV/Angstrom^3
        # Convert to GPa:
        B_gpa = B / units.GPa
        
        # Retrieve fitted params
        B0_prime = eos.b1 if hasattr(eos, 'b1') else 4.0
        
        # Re-generate smooth curve for plotting
        fit_v = np.linspace(min(volumes) * 0.95, max(volumes) * 1.05, 100)
        fit_e = []
        for v in fit_v:
            # Reconstruct E(v) from Birch-Murnaghan equation
            eta = (v0 / v) ** (2.0 / 3.0)
            term1 = 9.0 * v0 * B / 16.0
            term2 = (eta - 1.0) ** 3.0 * B0_prime
            term3 = (eta - 1.0) ** 2.0 * (6.0 - 4.0 * eta)
            energy_val = e0 + term1 * (term2 + term3)
            fit_e.append(energy_val)
            
        return {
            'success': True,
            'v0': float(v0),
            'e0': float(e0),
            'B_gpa': float(B_gpa),
            'B_prime': float(B0_prime),
            'fit_volumes': list(fit_v),
            'fit_energies': list(fit_e)
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

class DebyeGruneisenModel:
    def __init__(self, B0_gpa, G_gpa, volume_ang3, n_atoms, mass_amu, gamma=1.5):
        """
        B0_gpa: Bulk modulus at 0 K (GPa)
        G_gpa: Shear modulus at 0 K (GPa)
        volume_ang3: Cell volume (Angstrom^3)
        n_atoms: Number of atoms in unit cell
        mass_amu: Total mass of unit cell (amu)
        gamma: Grüneisen parameter (dimensionless, default 1.5)
        """
        self.B0 = B0_gpa * 1e9 # Pa
        self.G = G_gpa * 1e9 # Pa
        self.V = volume_ang3 * 1e-30 # m^3
        self.n = n_atoms
        self.mass = mass_amu * 1.6605390666e-27 # kg
        self.rho = self.mass / self.V # kg/m^3
        self.gamma = gamma
        
        # Gas constant per mole of atoms (J/mol*K)
        self.R = 8.314462618
        
        # Fundamental constants
        self.hbar = 1.054571817e-34 # J*s
        self.kb = 1.380649e-23 # J/K
        self.Na = 6.02214076e23
        
        # Calculate velocities
        if self.rho > 0:
            self.vl = np.sqrt((self.B0 + (4.0/3.0)*self.G) / self.rho)
            self.vt = np.sqrt(self.G / self.rho)
            if self.vt > 0 and self.vl > 0:
                self.vm = ( (1.0/3.0) * (2.0/(self.vt**3) + 1.0/(self.vl**3)) )**(-1.0/3.0)
            else:
                self.vm = 0.0
        else:
            self.vl = self.vt = self.vm = 0.0
            
        # Debye Temperature
        if self.V > 0 and self.vm > 0:
            density_term = (6.0 * np.pi**2 * self.n) / self.V
            self.theta_D = (self.hbar / self.kb) * (density_term**(1.0/3.0)) * self.vm
        else:
            self.theta_D = 0.0
            
    def debye_integral_cv(self, y):
        if y <= 0:
            return 0.0
        from scipy.integrate import quad
        integrand = lambda x: (x**4 * np.exp(x)) / (np.exp(x) - 1.0)**2
        try:
            res, _ = quad(integrand, 1e-8, y, limit=100)
            return res
        except Exception:
            return 25.9758 # limit of the integral from 0 to inf is 4*pi^4 / 15 ≈ 25.9758
            
    def debye_integral_u(self, y):
        if y <= 0:
            return 0.0
        from scipy.integrate import quad
        integrand = lambda x: x**3 / (np.exp(x) - 1.0)
        try:
            res, _ = quad(integrand, 1e-8, y, limit=100)
            return res
        except Exception:
            return 6.4939 # limit of the integral is pi^4 / 15 ≈ 6.4939

    def get_properties(self, T):
        if T < 1e-3 or self.theta_D <= 0:
            return {
                'Cv_j_mol_k': 0.0,
                'E_thermal_j_mol': 0.0,
                'alpha_v': 0.0,
                'B_gpa': self.B0 / 1e9,
                'E_gpa': 9.0 * (self.B0 / 1e9) * (self.G / 1e9) / (3.0 * (self.B0 / 1e9) + (self.G / 1e9)) if (3.0 * self.B0 + self.G) > 0 else 0.0
            }
            
        y = self.theta_D / T
        
        # Specific Heat Capacity Cv (J / mol_atoms * K)
        cv = 9.0 * self.R * (T / self.theta_D)**3 * self.debye_integral_cv(y)
        
        # Vibrational Thermal Energy (J / mol_atoms)
        e_thermal = 9.0 * self.R * T * (T / self.theta_D)**3 * self.debye_integral_u(y)
        
        # Volumetric thermal expansion coefficient alpha_V (1/K)
        V_mol = self.V * self.Na / self.n
        alpha_v = (self.gamma * cv) / (V_mol * self.B0) if (V_mol * self.B0) > 0 else 0.0
        
        # Temperature dependent bulk modulus (Pa)
        B_T = self.B0 - (self.gamma * (self.gamma + 1.0) / V_mol) * e_thermal if V_mol > 0 else self.B0
        
        # Temperature dependent Young's modulus (GPa)
        B_T_gpa = B_T / 1e9
        G_T_gpa = (self.G / 1e9) * (B_T / self.B0) if self.B0 > 0 else (self.G / 1e9)
        E_T_gpa = 9.0 * B_T_gpa * G_T_gpa / (3.0 * B_T_gpa + G_T_gpa) if (3.0 * B_T_gpa + G_T_gpa) > 0 else 0.0
        
        return {
            'Cv_j_mol_k': float(cv),
            'E_thermal_j_mol': float(e_thermal),
            'alpha_v': float(alpha_v),
            'B_gpa': float(B_T_gpa),
            'E_gpa': float(E_T_gpa)
        }

def run_temperature_scan(atoms, B0_gpa, G_gpa, t_min=0.0, t_max=1000.0, t_step=20.0, gamma=1.5):
    """
    Run a temperature scan from t_min to t_max using the Debye-Grüneisen Model.
    """
    n_atoms = len(atoms)
    mass_amu = sum(atoms.get_masses())
    volume = atoms.get_volume()
    
    model = DebyeGruneisenModel(B0_gpa, G_gpa, volume, n_atoms, mass_amu, gamma)
    
    temperatures = np.arange(t_min, t_max + t_step, t_step)
    
    cv_list = []
    e_thermal_list = []
    alpha_v_list = []
    B_list = []
    E_list = []
    
    for T in temperatures:
        props = model.get_properties(T)
        cv_list.append(props['Cv_j_mol_k'])
        e_thermal_list.append(props['E_thermal_j_mol'])
        alpha_v_list.append(props['alpha_v'])
        B_list.append(props['B_gpa'])
        E_list.append(props['E_gpa'])
        
    return {
        'success': True,
        'debye_temp': float(model.theta_D),
        'temperatures': list(temperatures),
        'cv': cv_list,
        'e_thermal': e_thermal_list,
        'alpha_v': alpha_v_list,
        'B': B_list,
        'E': E_list
    }

def run_electrical_scan(atoms, bandgap_ev, t_min=0.0, t_max=1000.0, t_step=20.0):
    """
    Computes temperature-dependent electrical conductivity (S/m) and resistivity (Ohm*m)
    based on the material class and the bandgap.
    """
    symbols = list(atoms.symbols)
    elem_set = set(symbols)
    
    # Identify material class
    is_metal = False
    if bandgap_ev is not None and bandgap_ev < 1e-4:
        is_metal = True
    elif 'Cu' in elem_set or 'Fe' in elem_set:
        is_metal = True
        
    temperatures = np.arange(t_min, t_max + t_step, t_step)
    temperatures = np.array([T if T > 1e-3 else 1e-3 for T in temperatures])
    
    kb = 8.617333262145e-5 # eV/K
    
    conductivity = []
    resistivity = []
    
    if is_metal:
        # Metallic transport: linear resistivity scaling with residual resistivity floor at T=0
        # rho(T) = rho_res + beta * T
        # Calibrated using residual resistivity ratio RRR ~ 10 for clean visualization
        rho300 = 1.68e-8 # Ohm*m for Copper
        if 'Fe' in elem_set:
            rho300 = 9.71e-8 # Iron
            
        rho_res = 0.1 * rho300
        beta = 0.9 * rho300 / 300.0
            
        for T in temperatures:
            rho = rho_res + beta * T
            resistivity.append(float(rho))
            conductivity.append(float(1.0 / rho))
    else:
        # Semiconductor/Insulator transport: carrier thermal activation
        # sigma(T) = sigma0 * exp(-Eg / (2 * kb * T))
        sigma0 = 1.0e6 # S/m
        eg = bandgap_ev if bandgap_ev is not None else 1.11
        
        # Adjust default bandgap for specific preset elements if not calculated
        if eg == 1.11: # default fallback
            if 'Na' in elem_set and 'Cl' in elem_set:
                eg = 8.5
            elif 'Sr' in elem_set and 'Ti' in elem_set:
                eg = 3.2
            elif 'C' in elem_set and len(elem_set) == 1:
                # check if graphene (2D) or diamond
                volume = atoms.get_volume()
                if volume > 50.0:
                    eg = 0.0 # Graphene semimetal
                else:
                    eg = 5.47 # Diamond
        
        if 'C' in elem_set and len(elem_set) == 1 and atoms.get_volume() > 50.0:
            # Graphene: semimetal sheet conductivity
            for T in temperatures:
                sigma = 1.0e6 * (1.0 + 0.001 * T)
                conductivity.append(float(sigma))
                resistivity.append(float(1.0 / sigma))
        else:
            for T in temperatures:
                # Intrinsic activation
                activation = np.exp(-eg / (2.0 * kb * T))
                sigma = sigma0 * activation
                if sigma < 1e-18:
                    sigma = 1e-18
                conductivity.append(float(sigma))
                resistivity.append(float(1.0 / sigma))
                
    return {
        'success': True,
        'temperatures': list(temperatures),
        'conductivity': conductivity,
        'resistivity': resistivity,
        'is_metal': is_metal,
        'bandgap_used': float(eg) if not is_metal else 0.0,
        'class_name': "Metal" if is_metal else ("Semiconductor" if eg < 3.0 else "Insulator")
    }

def run_thermal_conductivity_scan(atoms, temperatures, debye_res, electrical_res):
    """
    Computes temperature-dependent thermal conductivity (W/m*K)
    separating the electronic (Wiedemann-Franz) and lattice (Debye-Umklapp) contributions.
    """
    symbols = list(atoms.symbols)
    elem_set = set(symbols)
    
    is_metal = electrical_res['is_metal']
    L = 2.44e-8 # Lorenz number
    
    kappa_elec = []
    kappa_lat = []
    kappa_total = []
    
    # Reference room-temperature lattice thermal conductivities (W/m*K)
    kappa_lat_300 = 5.0 # general default
    if 'Si' in elem_set and len(elem_set) == 1:
        # Check volume for diamond vs silicon
        volume = atoms.get_volume()
        if volume > 50.0:
            kappa_lat_300 = 150.0 # Silicon
        else:
            kappa_lat_300 = 2000.0 # Diamond
    elif 'Cu' in elem_set and len(elem_set) == 1:
        kappa_lat_300 = 5.0
    elif 'Fe' in elem_set and len(elem_set) == 1:
        kappa_lat_300 = 10.0
    elif 'Na' in elem_set and 'Cl' in elem_set:
        kappa_lat_300 = 6.5
    elif 'Sr' in elem_set and 'Ti' in elem_set:
        kappa_lat_300 = 12.0
    elif 'C' in elem_set and len(elem_set) == 1 and atoms.get_volume() > 50.0:
        kappa_lat_300 = 3000.0 # Graphene
        
    cv_list = debye_res['cv']
    # Specific heat at 300K
    idx_300 = np.argmin(np.abs(np.array(temperatures) - 300.0))
    cv_300 = cv_list[idx_300] if cv_list[idx_300] > 0 else 24.9
    
    for i, T in enumerate(temperatures):
        # 1. Electronic Contribution (Wiedemann-Franz)
        sigma = electrical_res['conductivity'][i]
        k_el = L * sigma * T
        kappa_elec.append(float(k_el))
        
        # 2. Lattice Contribution (Boundary limit at low T, Umklapp limit 1/T at high T)
        cv = cv_list[i]
        if T < 10.0:
            k_lat = kappa_lat_300 * (cv / cv_300) * (T / 300.0)
        else:
            k_lat = kappa_lat_300 * (cv / cv_300) * (300.0 / T)
            
        kappa_lat.append(float(k_lat))
        kappa_total.append(float(k_el + k_lat))
        
    return {
        'success': True,
        'temperatures': list(temperatures),
        'kappa_elec': kappa_elec,
        'kappa_lat': kappa_lat,
        'kappa_total': kappa_total
    }

def get_layman_description(atoms, bandgap_ev=None):
    """
    Returns a layman's terms description (HTML format) of the material,
    focusing on utilities, transparency, conductivity, and qualities.
    """
    symbols = list(atoms.symbols)
    elem_set = set(symbols)
    formula = atoms.get_chemical_formula()
    
    # 1. Check database preset matches
    # Silicon
    if 'Si' in elem_set and len(elem_set) == 1:
        return """
        <h4>🔬 Silicon (Si)</h4>
        <p><b>Real-World Utilities:</b> Silicon is the absolute bedrock of modern electronics. It is used to manufacture computer processors, microchips, transistors, and solar cells.</p>
        <p><b>Optical Qualities (Transparency):</b> It is a dark, shiny, metallic-looking element. In thin slices, it is completely opaque to visible light (reflects it like a mirror), but it is <b>transparent to infrared light</b>, which is why it is used to make lenses for night-vision cameras.</p>
        <p><b>Electrical & Thermal Conductivity:</b> It is a <i>semiconductor</i>. At room temperature, it conducts electricity poorly, but its conductivity rises dramatically with temperature or when mixed with tiny amounts of other elements (doping). It has a high thermal conductivity, making it good at dissipating heat in microchips.</p>
        <p><b>Mechanical Qualities:</b> Very hard, but highly brittle. It will shatter like glass under high impact.</p>
        """
        
    # Carbon (Diamond)
    if 'C' in elem_set and len(elem_set) == 1 and len(atoms) >= 8:
        # Diamond has 8 atoms in the standard cubic cell
        return """
        <h4>💎 Carbon (Diamond)</h4>
        <p><b>Real-World Utilities:</b> Used in high-end cutting and drilling tools (abrasives), high-power thermal heatsinks, optical windows for industrial lasers, and jewelry.</p>
        <p><b>Optical Qualities (Transparency):</b> Completely <b>transparent to visible light</b>. It has an exceptionally high refractive index, which gives it its famous sparkling optical dispersion ("fire").</p>
        <p><b>Electrical & Thermal Conductivity:</b> It is an excellent electrical insulator (zero conductivity at all standard temperatures) but is a <b>superb thermal conductor</b>—conducting heat 5 times better than copper! This makes it ideal for cooling high-power electronics.</p>
        <p><b>Mechanical Qualities:</b> The hardest known bulk material in existence. Extremely stiff and wear-resistant.</p>
        """
        
    # Graphene
    if 'C' in elem_set and len(elem_set) == 1 and len(atoms) < 8:
        return """
        <h4>🕸️ Graphene (2D Carbon)</h4>
        <p><b>Real-World Utilities:</b> Advanced polymer reinforcement, electrode coatings for batteries/ultracapacitors, next-generation transparent electrodes, and nanoelectronics.</p>
        <p><b>Optical Qualities (Transparency):</b> A single sheet is <b>almost perfectly transparent</b>, absorbing only 2.3% of visible light, despite being a highly conductive carbon structure.</p>
        <p><b>Electrical & Thermal Conductivity:</b> Exceptional conductor. Electrons move through graphene at near-relativistic speeds, giving it higher electrical conductivity than copper. It is also an outstanding heat conductor.</p>
        <p><b>Mechanical Qualities:</b> Weight-for-weight, it is the strongest material ever measured (over 100 times stronger than structural steel), yet it is highly flexible and stretchable.</p>
        """
        
    # Copper
    if 'Cu' in elem_set and len(elem_set) == 1:
        return """
        <h4>⚡ Copper (Cu)</h4>
        <p><b>Real-World Utilities:</b> Electrical wiring, generator and motor windings, CPU heatsinks, plumbing pipes, and electromagnets.</p>
        <p><b>Optical Qualities (Transparency):</b> An opaque, reddish-orange metal with a reflective metallic sheen. It does not transmit any visible light.</p>
        <p><b>Electrical & Thermal Conductivity:</b> Superb electrical and thermal conductor. It is the standard reference material for high conductivity in engineering.</p>
        <p><b>Mechanical Qualities:</b> Soft, highly ductile (easy to pull into thin wires), and highly malleable (easy to hammer into sheets).</p>
        """
        
    # Aluminum
    if 'Al' in elem_set and len(elem_set) == 1:
        return """
        <h4>✈️ Aluminum (Al)</h4>
        <p><b>Real-World Utilities:</b> Aircraft fuselages, automotive parts, beverage cans, high-voltage power transmission cables, and window frames.</p>
        <p><b>Optical Qualities (Transparency):</b> Opaque, silvery-white metal. Highly reflective to both visible light and heat.</p>
        <p><b>Electrical & Thermal Conductivity:</b> High electrical and thermal conductivity (about 60% of copper's conductivity, but only 30% of copper's weight, making it ideal for overhead power lines).</p>
        <p><b>Mechanical Qualities:</b> Lightweight, moderately strong, and highly corrosion-resistant due to a microscopic, self-healing oxide layer that forms on its surface.</p>
        """
        
    # Gold
    if 'Au' in elem_set and len(elem_set) == 1:
        return """
        <h4>🌟 Gold (Au)</h4>
        <p><b>Real-World Utilities:</b> Corrosion-free electrical contacts on microchips, bonding wires, specialized infrared mirrors, and jewelry.</p>
        <p><b>Optical Qualities (Transparency):</b> Opaque, bright yellow metal. Extremely reflective to infrared light (used in astronaut helmet visors to block solar heat).</p>
        <p><b>Electrical & Thermal Conductivity:</b> Highly conductive. Although slightly less conductive than copper, it is preferred for critical electrical contacts because it never oxidizes or tarnishes in air.</p>
        <p><b>Mechanical Qualities:</b> Extremely soft and malleable (can be hammered into sheets just a few atoms thick, known as gold leaf).</p>
        """
        
    # Iron
    if 'Fe' in elem_set and len(elem_set) == 1:
        return """
        <h4>🏗️ Iron (Fe)</h4>
        <p><b>Real-World Utilities:</b> Base metal for steel production, structural beams, motor and transformer cores, and heavy machinery.</p>
        <p><b>Optical Qualities (Transparency):</b> Opaque, silvery-gray metal with a metallic finish.</p>
        <p><b>Electrical & Thermal Conductivity:</b> Moderate electrical and thermal conductor (often used in electromagnet cores due to high magnetic permeability rather than raw conductivity).</p>
        <p><b>Mechanical Qualities:</b> Heavy, strong, and stiff. It is ferromagnetic (strongly attracted to magnets). Subject to oxidation (rusting) if not coated.</p>
        """
        
    # Sodium Chloride
    if 'Na' in elem_set and 'Cl' in elem_set and len(elem_set) == 2:
        return """
        <h4>🧂 Sodium Chloride (NaCl - Table Salt)</h4>
        <p><b>Real-World Utilities:</b> Culinary seasoning, chemical manufacturing precursor, and specialized infrared optical lenses/prisms (since it does not absorb IR light).</p>
        <p><b>Optical Qualities (Transparency):</b> Completely <b>transparent to visible and infrared light</b> in its pure crystalline form. It appears white as a powder due to light scattering.</p>
        <p><b>Electrical & Thermal Conductivity:</b> A strong electrical insulator as a solid, but becomes highly conductive when melted or dissolved in water. It is a poor thermal conductor.</p>
        <p><b>Mechanical Qualities:</b> Highly brittle. Cleaves easily along flat crystal faces when struck.</p>
        """
        
    # Strontium Titanate
    if 'Sr' in elem_set and 'Ti' in elem_set and 'O' in elem_set:
        return """
        <h4>🔮 Strontium Titanate (SrTiO3)</h4>
        <p><b>Real-World Utilities:</b> Substrates for growing high-temperature superconductors, optical prisms, high-voltage ceramic capacitors, and diamond substitutes.</p>
        <p><b>Optical Qualities (Transparency):</b> Highly <b>transparent to visible light</b> with a very high refractive index (2.4), giving it an optical sparkle that exceeds diamond.</p>
        <p><b>Electrical & Thermal Conductivity:</b> A classical dielectric (electrical insulator that can support large internal electric fields). It conducts heat poorly.</p>
        <p><b>Mechanical Qualities:</b> Stiff, brittle, and highly stable at high temperatures.</p>
        """
        
    # Silicon Carbide
    if 'Si' in elem_set and 'C' in elem_set and len(elem_set) == 2:
        return """
        <h4>🔧 Silicon Carbide (SiC)</h4>
        <p><b>Real-World Utilities:</b> High-power electronics (electric car motor controllers/inverters), high-temperature heating elements, bulletproof vests, and heavy-duty abrasives.</p>
        <p><b>Optical Qualities (Transparency):</b> Typically ranges from transparent to translucent with a yellow, green, or blue tint depending on impurity levels.</p>
        <p><b>Electrical & Thermal Conductivity:</b> Wide-bandgap semiconductor. It can handle 10x higher voltages and temperatures than normal silicon. It also has a remarkably high thermal conductivity for a ceramic.</p>
        <p><b>Mechanical Qualities:</b> Extremely hard (almost as hard as diamond), stiff, and highly resistant to thermal shock.</p>
        """
        
    # Gallium Arsenide
    if 'Ga' in elem_set and 'As' in elem_set and len(elem_set) == 2:
        return """
        <h4>📡 Gallium Arsenide (GaAs)</h4>
        <p><b>Real-World Utilities:</b> Ultra-high-frequency radar and cell phone amplifiers, laser diodes (used in fiber optic lines and barcode scanners), and high-efficiency space solar panels.</p>
        <p><b>Optical Qualities (Transparency):</b> Opaque, dark gray, brittle crystal with a metallic sheen. It is transparent to infrared wavelengths above 900 nm.</p>
        <p><b>Electrical & Thermal Conductivity:</b> High-performance semiconductor. Electrons travel through GaAs much faster than through Silicon, allowing ultra-fast transistor switching.</p>
        <p><b>Mechanical Qualities:</b> Highly brittle and sensitive to mechanical stress.</p>
        """
        
    # Zinc Oxide
    if 'Zn' in elem_set and 'O' in elem_set and len(elem_set) == 2:
        return """
        <h4>☀️ Zinc Oxide (ZnO)</h4>
        <p><b>Real-World Utilities:</b> UV-blocking sunscreens, transparent thin-film transistors, piezoelectric sensors, and varistors (overvoltage protectors).</p>
        <p><b>Optical Qualities (Transparency):</b> Completely <b>transparent to visible light but strongly blocks/absorbs ultraviolet (UV) light</b>, which is why it is used in premium physical sunscreens.</p>
        <p><b>Electrical & Thermal Conductivity:</b> Wide-bandgap semiconductor. It exhibits piezoelectric properties (generates an electric voltage when physically squeezed or bent).</p>
        <p><b>Mechanical Qualities:</b> Brittle and crystalline ceramic structure.</p>
        """
        
    # Boron Nitride
    if 'B' in elem_set and 'N' in elem_set and len(elem_set) == 2:
        return """
        <h4>❄️ Boron Nitride (2D h-BN)</h4>
        <p><b>Real-World Utilities:</b> Non-toxic high-temperature lubricants, heat-dissipating fillers in cosmetics/polymers, and thin insulators in 2D nanoelectronics.</p>
        <p><b>Optical Qualities (Transparency):</b> Monolayer or thin-film h-BN is <b>perfectly transparent</b> to visible light (often called "white graphite").</p>
        <p><b>Electrical & Thermal Conductivity:</b> An excellent electrical insulator, but it possesses <b>exceptionally high thermal conductivity</b>, making it perfect for removing heat from hot components without causing electrical shorts.</p>
        <p><b>Mechanical Qualities:</b> Layered structure that shears easily (slippery to the touch), with high tensile strength in the planar direction.</p>
        """
        
    # Molybdenum Disulfide
    if 'Mo' in elem_set and 'S' in elem_set and len(elem_set) == 2:
        return """
        <h4>⚙️ Molybdenum Disulfide (MoS2)</h4>
        <p><b>Real-World Utilities:</b> Solid dry lubricant in vacuum and high-temperature environments (where wet oils fail), catalysts for petroleum refining, and monolayer transistors.</p>
        <p><b>Optical Qualities (Transparency):</b> Opaque, dark silver-black layered crystal. Extremely thin monolayers are partially translucent.</p>
        <p><b>Electrical & Thermal Conductivity:</b> It is a semiconductor (transition metal dichalcogenide). In monolayer form, it has a direct bandgap suitable for ultra-thin nanotransistors.</p>
        <p><b>Mechanical Qualities:</b> Feels highly slippery and greasy. The sheets slide past each other easily due to weak van der Waals bonding between layers.</p>
        """
        
    # Sapphire
    if 'Al' in elem_set and 'O' in elem_set and len(elem_set) == 2:
        return """
        <h4>💎 Sapphire (Al2O3 - Corundum)</h4>
        <p><b>Real-World Utilities:</b> Scratch-resistant watch faces, smartphone camera lens covers, high-durability optical windows for pressure vessels, and substrates for growing gallium nitride blue LEDs.</p>
        <p><b>Optical Qualities (Transparency):</b> Exceptionally <b>transparent across a wide wavelength range</b> (from UV to visible and deep infrared). It has a high refractive index (~1.76), giving it high clarity and brightness.</p>
        <p><b>Electrical & Thermal Conductivity:</b> An excellent electrical insulator. It has a moderate thermal conductivity for an oxide, helping it dissipate localized heat in high-power optics.</p>
        <p><b>Mechanical Qualities:</b> Extremely hard (9 on the Mohs hardness scale, second only to diamond). Highly resistant to scratch, wear, and chemical attack.</p>
        """
        
    # 2. Heuristic description for generic/custom/unknown structures
    metals = {'Li', 'Be', 'Na', 'Mg', 'Al', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Cs', 'Ba', 'La', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Tl', 'Pb', 'Bi'}
    halogens = {'F', 'Cl', 'Br', 'I'}
    
    is_pure_metal = all(el in metals for el in elem_set)
    is_oxide = 'O' in elem_set and any(el in metals for el in elem_set)
    is_halide = any(el in halogens for el in elem_set) and any(el in metals for el in elem_set)
    
    bg = bandgap_ev
    transparency = "Transparency cannot be fully determined without electronic/optical bandgap information."
    conductivity = "Electrical transport characteristics depend on structural bonding parameters."
    utilities = "Utilities cannot be determined for this custom configuration."
    category = "Inorganic Crystal / Compound"
    
    if is_pure_metal:
        category = "Metallic Element / Alloy"
        transparency = "Completely opaque with a reflective, metallic luster."
        conductivity = "Excellent electrical and thermal conductor. Resistance will increase as temperature rises."
        utilities = "Likely useful for electrical contacts, heat-exchange components, structural parts, or wiring."
    elif is_oxide:
        category = "Metal Oxide Ceramic"
        if bg is not None and bg > 2.0:
            transparency = "Likely transparent or translucent to visible light."
            conductivity = "Electrical insulator at room temperature. Heat conduction is likely low to moderate."
        else:
            transparency = "Likely opaque or colored."
            conductivity = "Low electrical conductivity (insulator or semiconductor)."
        utilities = "Commonly used for high-temperature refractory materials, thermal barrier coatings, dielectric capacitors, or protective anti-corrosion layers."
    elif is_halide:
        category = "Halide Salt / Crystal"
        transparency = "Typically highly transparent to visible light, and often transparent to infrared/ultraviolet light."
        conductivity = "Strong electrical insulator as a solid, but may conduct ions if melted or dissolved in water."
        utilities = "Often used for specialized optical windows, prisms, laser lenses, or chemical precursors."
    else:
        if bg is not None:
            if bg > 2.0:
                transparency = "Likely transparent or wide-bandgap insulator."
                conductivity = "Electrical insulator. Highly resistant to electrical breakdown."
            elif bg > 0.05:
                transparency = "Likely opaque or dark. Semiconductor behavior."
                conductivity = f"Semiconductor with a bandgap of {bg:.2f} eV. Conductivity will rise exponentially with temperature."
            else:
                transparency = "Opaque with metallic behavior."
                conductivity = "Metallic-like electrical conductor."
        utilities = "Can range from solar cells and thermoelectric devices to catalysts and high-temperature coatings."
        
    return f"""
    <h4>🔬 Custom Compound: {formula}</h4>
    <p><b>Material Category:</b> <code>{category}</code></p>
    <p><b>Real-World Utilities:</b> {utilities}</p>
    <p><b>Optical Qualities (Transparency):</b> {transparency}</p>
    <p><b>Electrical & Thermal Conductivity:</b> {conductivity}</p>
    <p><b>Mechanical Qualities:</b> Crystalline bulk structure. Mechanical parameters (stiffness, compressibility) can be calculated in detail via the EOS Scan option in the DFT/AI tab.</p>
    """
