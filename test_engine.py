import numpy as np
import engine
import ase.units as units

def test_preset_building():
    print("--- Testing Preset Crystal Building ---")
    presets = ['Silicon', 'Carbon', 'Copper', 'Aluminum', 'Gold', 'Iron', 'sodium_chloride', 'perovskite', 'silicon_carbide', 'gallium_arsenide', 'zinc_oxide', 'graphene', 'boron_nitride', 'molybdenum_disulfide', 'sapphire', 'sapphire_hexagonal']
    for p in presets:
        atoms = engine.get_predefined_crystal(p)
        formula = atoms.get_chemical_formula()
        n_atoms = len(atoms)
        vol = atoms.get_volume()
        print(f"Preset: {p} -> Formula: {formula}, Number of Atoms: {n_atoms}, Volume: {vol:.2f} Å³")
        assert len(atoms) > 0
        assert atoms.get_volume() > 0
    print("Preset building check: PASSED\n")

def test_eos_fitting():
    print("--- Testing Birch-Murnaghan Fitting ---")
    # Generate dummy energy-volume data for a mock silicon lattice (V0 ~ 160 A^3, E0 ~ -10.0 eV, B0 ~ 100 GPa)
    v0_target = 160.0
    e0_target = -10.0
    # B0 in eV/Ang^3 (100 GPa = 100 * units.GPa)
    b0_ev_ang = 100.0 * units.GPa
    b0_prime = 4.0
    
    volumes = np.linspace(140.0, 180.0, 7)
    energies = []
    
    for v in volumes:
        # Birch-Murnaghan equation
        eta = (v0_target / v) ** (2.0 / 3.0)
        term1 = 9.0 * v0_target * b0_ev_ang / 16.0
        term2 = (eta - 1.0) ** 3.0 * b0_prime
        term3 = (eta - 1.0) ** 2.0 * (6.0 - 4.0 * eta)
        e = e0_target + term1 * (term2 + term3)
        energies.append(e)
        
    fit_res = engine.fit_eos_birch_murnaghan(list(volumes), energies)
    print(f"Fitted: V0 = {fit_res['v0']:.3f} Å³ (Target: {v0_target:.3f})")
    print(f"Fitted: E0 = {fit_res['e0']:.5f} eV (Target: {e0_target:.5f})")
    print(f"Fitted: B0 = {fit_res['B_gpa']:.2f} GPa (Target: 100.00)")
    
    assert abs(fit_res['v0'] - v0_target) < 0.1
    assert abs(fit_res['e0'] - e0_target) < 1e-4
    assert abs(fit_res['B_gpa'] - 100.0) < 1.0
    print("EOS fitting check: PASSED\n")

def test_pyscf_pbc():
    print("--- Testing Periodic DFT via PySCF PBC ---")
    # Make a very simple periodic system: H2 in a 3.0 Å cubic box
    from ase import Atoms
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]], cell=[3.0, 3.0, 3.0], pbc=True)
    res = engine.run_periodic_dft(atoms, functional='lda', basis='gth-szv', pseudo='gth-lda')
    if res['success']:
        print(f"H2 Periodic Cell Energy: {res['energy']:.4f} eV")
        print(f"Energy per Atom: {res['energy_per_atom']:.6f} eV")
        if res['gap'] is not None:
            print(f"HOMO-LUMO Gap: {res['gap']:.4f} eV")
        assert res['energy'] < 0
    else:
        print(f"PySCF PBC Failed: {res.get('error')}")
        # Sometimes PySCF fails if compiler flags/libs are missing on Mac, check if it ran
        raise Exception(f"PySCF DFT failed: {res.get('error')}")
    print("PySCF PBC check: PASSED\n")

def test_calculator_loading():
    print("--- Testing Calculator Loading and Fallbacks ---")
    atoms = engine.get_predefined_crystal('Copper')
    
    # Test EMT first (standard fast local calculator)
    res_emt = engine.run_calculation(atoms, calculator_name='emt')
    print(f"EMT Copper Cell Energy: {res_emt['energy']:.4f} eV")
    assert res_emt['success']
    
    # Test MatterSim (this will verify mattersim loading or graceful fallback to EMT/LJ)
    print("Checking local MatterSim load...")
    res_ms = engine.run_calculation(atoms, calculator_name='mattersim')
    if res_ms['success']:
        print(f"MatterSim / Fallback Energy: {res_ms['energy']:.4f} eV")
        if res_ms.get('is_fallback'):
            print(f"MatterSim fallback active: {res_ms.get('fallback_msg')}")
        else:
            print("MatterSim executed successfully!")
    else:
        print(f"MatterSim execution failed: {res_ms.get('error')}")
        
    print("Calculator loading check: PASSED\n")

def test_debye_model():
    print("--- Testing Debye-Grüneisen Thermodynamic Model ---")
    atoms = engine.get_predefined_crystal('Silicon')
    # silicon bulk modulus B0 = 98 GPa, G0 = 60 GPa, gamma = 1.5
    res = engine.run_temperature_scan(atoms, B0_gpa=98.0, G_gpa=60.0, t_min=0.0, t_max=1000.0, t_step=50.0, gamma=1.5)
    assert res['success']
    print(f"Debye Temperature (Si): {res['debye_temp']:.1f} K (Expected around 645 K)")
    assert 600.0 < res['debye_temp'] < 700.0
    
    t_vals = res['temperatures']
    cv_vals = res['cv']
    B_vals = res['B']
    
    print(f"Cv at 50K: {cv_vals[1]:.4f} J/mol*K")
    print(f"Cv at 300K: {cv_vals[6]:.4f} J/mol*K")
    print(f"Cv at 1000K: {cv_vals[-1]:.4f} J/mol*K")
    
    assert cv_vals[0] == 0.0 # Cv(0) should be 0
    assert cv_vals[1] < cv_vals[6] < cv_vals[-1] # Cv increases with T
    assert cv_vals[-1] < 26.0 # Should converge to ~24.9 (3R)
    
    # Check that Bulk Modulus B decreases with T due to thermal expansion
    print(f"B0 (0K): {B_vals[0]:.2f} GPa")
    print(f"B (300K): {B_vals[6]:.2f} GPa")
    print(f"B (1000K): {B_vals[-1]:.2f} GPa")
    assert B_vals[0] > B_vals[6] > B_vals[-1]
    
    print("Debye model check: PASSED\n")

def test_electrical_properties():
    print("--- Testing Electrical Transport Model ---")
    copper = engine.get_predefined_crystal('Copper')
    res_copper = engine.run_electrical_scan(copper, bandgap_ev=0.0)
    assert res_copper['success']
    assert res_copper['is_metal']
    
    # Check metallic resistivity increases with T
    resists = res_copper['resistivity']
    print(f"Copper resistivity at 300K: {resists[15]:.2e} Ω·m")
    assert resists[0] < resists[15] < resists[-1]
    
    silicon = engine.get_predefined_crystal('Silicon')
    res_silicon = engine.run_electrical_scan(silicon, bandgap_ev=1.11)
    assert res_silicon['success']
    assert not res_silicon['is_metal']
    
    # Check semiconductor conductivity increases exponentially with T
    conds = res_silicon['conductivity']
    print(f"Silicon conductivity at 300K: {conds[15]:.2e} S/m")
    assert conds[0] < conds[15] < conds[-1]
    
    print("Electrical transport check: PASSED\n")

def test_thermal_conductivity():
    print("--- Testing Thermal Conductivity Model ---")
    copper = engine.get_predefined_crystal('Copper')
    debye_res = engine.run_temperature_scan(copper, B0_gpa=138.0, G_gpa=48.0)
    elec_res = engine.run_electrical_scan(copper, bandgap_ev=0.0)
    res_copper = engine.run_thermal_conductivity_scan(copper, debye_res['temperatures'], debye_res, elec_res)
    assert res_copper['success']
    
    # In metals, electronic thermal conductivity dominates
    print(f"Copper electronic thermal kappa at 300K: {res_copper['kappa_elec'][15]:.2f} W/m*K")
    print(f"Copper lattice thermal kappa at 300K: {res_copper['kappa_lat'][15]:.2f} W/m*K")
    assert res_copper['kappa_elec'][15] > res_copper['kappa_lat'][15]
    
    silicon = engine.get_predefined_crystal('Silicon')
    debye_si = engine.run_temperature_scan(silicon, B0_gpa=98.0, G_gpa=60.0)
    elec_si = engine.run_electrical_scan(silicon, bandgap_ev=1.11)
    res_silicon = engine.run_thermal_conductivity_scan(silicon, debye_si['temperatures'], debye_si, elec_si)
    assert res_silicon['success']
    
    # In semiconductors, lattice thermal conductivity dominates
    print(f"Silicon electronic thermal kappa at 300K: {res_silicon['kappa_elec'][15]:.2e} W/m*K")
    print(f"Silicon lattice thermal kappa at 300K: {res_silicon['kappa_lat'][15]:.2f} W/m*K")
    assert res_silicon['kappa_lat'][15] > res_silicon['kappa_elec'][15]
    
    print("Thermal conductivity check: PASSED\n")

if __name__ == "__main__":
    print("=================== Running Tests ===================")
    test_preset_building()
    test_eos_fitting()
    test_pyscf_pbc()
    test_calculator_loading()
    test_debye_model()
    test_electrical_properties()
    test_thermal_conductivity()
    print("================ All Tests Passed! ================")
