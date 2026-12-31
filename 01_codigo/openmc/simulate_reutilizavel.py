#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SIMULATE_REUTILIZAVEL.PY – Módulo reutilizável + executor standalone para OpenMC
================================================================================
Funcionalidades:
  - Execução standalone (via argparse) para DOE ou testes.
  - Importação como módulo (fornece evaluate_batch, run_simulation, build_model).
  - Geração opcional de plots de geometria (--plots).
  - Paralelismo em lote (evaluate_batch com ProcessPoolExecutor).
  - Features enriquecidas para uso no Active Learning.
================================================================================
Teste: !python simulate_reutilizavel.py --config-id 1 --batches 5 --inactive 2 --particles 50000
Modo inspeção para validação visual (os plots são salvos com .png): !python simulate_reutilizavel.py --config-id 1 --plots --batches 5 --inactive 1 --particles 50000
================================================================================
Uso standalone:
    !python simulate_reutilizavel.py --batches 100 --particles 500000 --max-configs 2

Importação:
    from simulate_reutilizavel import evaluate_batch, build_enriched_features
    results = evaluate_batch(configs, output_base, parallel=True)
================================================================================
"""
import os
# Default conservador; --threads substitui este valor no modo standalone.
os.environ.setdefault("OMP_NUM_THREADS", "6")

import openmc
import pandas as pd
import numpy as np

import glob
import time
import logging
import sys
import re
from functools import reduce
from datetime import datetime
import shutil
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

# -------------------- CONFIGURAÇÃO DO LOGGER --------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# -------------------- PARÂMETROS GLOBAIS (PADRÃO) --------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG_CSV = os.path.join(PROJECT_ROOT, "02_dados", "doe_inicial", "doe_Sobol_scrambled.csv")
OUTPUT_BASE = f"/home/jovyan/work/openmc_runs_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
RESULT_CSV = os.path.join(OUTPUT_BASE, "openmc_results_complete.csv")
PROGRESS_FILE = os.path.join(OUTPUT_BASE, "processed.txt")

# Parâmetros padrão (podem ser sobrescritos via argparse ou argumentos de função)
BATCHES = 100
INACTIVE = 20
PARTICLES = 1000000
THREADS = 6

# Dicionários e constantes
DENSITY_MAP = {
    "WB4": 12.2, "Tungsten": 19.25, "B4C": 2.52,
    "UHMWPE": 0.94, "SiC": 3.21, "HDPE-BN-Gd2O3": 1.12
}
MATERIAL_NAMES = list(DENSITY_MAP.keys())
LOWER_BOUND = np.ones(6) * 1.0
UPPER_BOUND = np.ones(6) * 30.0
Lx, Ly, Lz = 1203.0, 235.0, 239.0
CRIT_PPM = 16957.03125
FISS_PER_SEC = 2.2e7 / 3.2e-11  # fissões/s para 22 MWt
# OpenMC ICRP-116 dose coefficients are in pSv cm2.  One mSv is 1e9 pSv.
PSV_PER_MSV = 1e9
# Fonte inicial do ciclo de potência (protocolo v1.6). "default" mantém o
# comportamento histórico (nenhum settings.source: o OpenMC parte da fonte
# pontual na origem, na face -x do núcleo); "uniform" distribui a fonte inicial
# uniformemente nas regiões físseis da caixa do núcleo.
SOURCE_MODE = "default"
CORE_SOURCE_LL, CORE_SOURCE_UR = (0.0, -80.0, -80.0), (390.0, 80.0, 80.0)

# Propriedades dos materiais para features enriquecidas
MATERIAL_PROPERTIES = {
    "WB4": {
        "density": 12.2,
        "sigma_n_rap": 0.45,
        "sigma_a_thermal": 0.80,
        "mu_rho_1MeV": 0.052,
        "Z_eff": 7.2,
    },
    "Tungsten": {
        "density": 19.25,
        "sigma_n_rap": 0.38,
        "sigma_a_thermal": 0.02,
        "mu_rho_1MeV": 0.054,
        "Z_eff": 74.0,
    },
    "B4C": {
        "density": 2.52,
        "sigma_n_rap": 0.55,
        "sigma_a_thermal": 0.90,
        "mu_rho_1MeV": 0.035,
        "Z_eff": 5.6,
    },
    "UHMWPE": {
        "density": 0.94,
        "sigma_n_rap": 0.60,
        "sigma_a_thermal": 0.01,
        "mu_rho_1MeV": 0.045,
        "Z_eff": 4.8,
    },
    "SiC": {
        "density": 3.21,
        "sigma_n_rap": 0.40,
        "sigma_a_thermal": 0.03,
        "mu_rho_1MeV": 0.048,
        "Z_eff": 10.2,
    },
    "HDPE-BN-Gd2O3": {
        "density": 1.12,
        "sigma_n_rap": 0.58,
        "sigma_a_thermal": 0.85,
        "mu_rho_1MeV": 0.040,
        "Z_eff": 6.5,
    }
}

# ============================================================================
# FUNÇÕES AUXILIARES (validação, extração, peso/volume, features)
# ============================================================================
def validate_input(thicknesses, materials_idx):
    if len(thicknesses) != 6 or len(materials_idx) != 6:
        raise ValueError("São necessárias 6 espessuras e 6 índices.")
    if np.any(thicknesses < LOWER_BOUND) or np.any(thicknesses > UPPER_BOUND):
        raise ValueError(f"Espessura fora dos limites [{LOWER_BOUND[0]}, {UPPER_BOUND[0]}]")
    if np.any(materials_idx < 0) or np.any(materials_idx >= len(MATERIAL_NAMES)):
        raise ValueError(f"Índice de material fora do intervalo [0, {len(MATERIAL_NAMES)-1}]")

def extract_doses_from_statepoint(statepoint_path):
    """Extrai doses das esferas (nêutrons + fótons) e seus desvios."""
    sp = openmc.StatePoint(statepoint_path)
    try:
        dose_lat_n = sp.get_tally(name='dose_lateral_n').mean.ravel()[0]
        dose_lat_n_std = sp.get_tally(name='dose_lateral_n').std_dev.ravel()[0]
        dose_lat_p = sp.get_tally(name='dose_lateral_p').mean.ravel()[0]
        dose_lat_p_std = sp.get_tally(name='dose_lateral_p').std_dev.ravel()[0]
        dose_ext_n = sp.get_tally(name='dose_extremidade_n').mean.ravel()[0]
        dose_ext_n_std = sp.get_tally(name='dose_extremidade_n').std_dev.ravel()[0]
        dose_ext_p = sp.get_tally(name='dose_extremidade_p').mean.ravel()[0]
        dose_ext_p_std = sp.get_tally(name='dose_extremidade_p').std_dev.ravel()[0]
    except Exception as e:
        raise ValueError(f"Erro ao ler tallies de dose esférica: {e}")

    dose_radial = (dose_lat_n + dose_lat_p) * FISS_PER_SEC / PSV_PER_MSV
    dose_axial   = (dose_ext_n + dose_ext_p) * FISS_PER_SEC / PSV_PER_MSV
    dose_radial_std = np.sqrt(dose_lat_n_std**2 + dose_lat_p_std**2) * FISS_PER_SEC / PSV_PER_MSV
    dose_axial_std   = np.sqrt(dose_ext_n_std**2 + dose_ext_p_std**2) * FISS_PER_SEC / PSV_PER_MSV
    return dose_radial, dose_axial, dose_radial_std, dose_axial_std

def compute_weight_volume(thicknesses, materials_idx):
    t_acum = 0.0
    peso_kg = 0.0
    volume_m3 = 0.0
    for t, mat_idx in zip(thicknesses, materials_idx):
        rho = DENSITY_MAP[MATERIAL_NAMES[mat_idx]]
        Lx_ext = Lx + 2*t_acum
        Ly_ext = Ly + 2*t_acum
        Lz_ext = Lz + 2*t_acum
        area = 2*(Lx_ext*Ly_ext + Lx_ext*Lz_ext + Ly_ext*Lz_ext)
        volume_cm3 = area * t
        peso_kg += rho * volume_cm3 / 1000.0
        volume_m3 += volume_cm3 / 1e6
        t_acum += t
    return peso_kg, volume_m3

def build_enriched_features(thicknesses, materials_idx):
    """
    Constrói features enriquecidas (36) para uma configuração.
    Usado no Active Learning (ablação).
    """
    features = []
    for t, idx in zip(thicknesses, materials_idx):
        mat_name = MATERIAL_NAMES[idx]
        props = MATERIAL_PROPERTIES[mat_name]
        features.extend([
            props["density"],
            props["sigma_n_rap"],
            props["sigma_a_thermal"],
            props["mu_rho_1MeV"],
            props["Z_eff"],
            t,
        ])
    return np.array(features, dtype=np.float64)

def features_to_config(features):
    """
    Reconstrói espessuras e materiais a partir de features enriquecidas.
    (Útil para interpretação)
    """
    thicknesses = [features[6*j + 5] for j in range(6)]
    materials_idx = []
    for j in range(6):
        camada_features = features[6*j:6*j+5]
        best_dist = float('inf')
        best_idx = 0
        for idx, mat_name in enumerate(MATERIAL_NAMES):
            props = MATERIAL_PROPERTIES[mat_name]
            mat_vec = np.array([
                props["density"],
                props["sigma_n_rap"],
                props["sigma_a_thermal"],
                props["mu_rho_1MeV"],
                props["Z_eff"]
            ])
            dist = np.linalg.norm(camada_features - mat_vec)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        materials_idx.append(best_idx)
    return np.array(thicknesses), np.array(materials_idx, dtype=int)

# ============================================================================
# CONSTRUÇÃO DO MODELO (com geração opcional de plots)
# ============================================================================
# ---------------------------------------------------------------------------
# Correção das composições (revisão técnica de 2026-11-12)
# ---------------------------------------------------------------------------
# As campanhas v1.4 e v1.6 chamaram add_nuclide sem percent_type, então as
# frações (pensadas em massa) foram lidas como ATÔMICAS ('ao', padrão do
# OpenMC 0.15.3), e o Gd do compósito foi modelado só como Gd-152.
# ARTICLE1_MATERIAL_FIX escolhe o modelo de materiais:
#   "none"      -> exatamente o modelo executado na v1.6 (padrão, reprodutível)
#   "composite" -> só o HDPE-BN-Gd2O3 corrigido: frações em massa, B natural
#                  e Gd natural (todos os isótopos estáveis)
#   "all"       -> "composite" + WB4, B4C, UHMWPE e SiC em frações de massa
# O refletor ("BeO" com só Be-9) NÃO é alterado em nenhum modo: mudar o
# refletor muda a fonte de fissão de todos os projetos.
MATERIAL_FIX = os.environ.get("ARTICLE1_MATERIAL_FIX", "none").strip().lower()
MATERIAL_FIX_MODES = ("none", "composite", "all")

# Abundâncias atômicas naturais (IUPAC) e massas atômicas (u)
_GD_NAT = {"Gd152": (0.0020, 151.919791), "Gd154": (0.0218, 153.920866),
           "Gd155": (0.1480, 154.922622), "Gd156": (0.2047, 155.922123),
           "Gd157": (0.1565, 156.923960), "Gd158": (0.2484, 157.924104),
           "Gd160": (0.2186, 159.927054)}
_B_NAT = {"B10": (0.199, 10.012937), "B11": (0.801, 11.009305)}


def _split_by_mass(element_wo, isotopes):
    """Divide a fração em massa de um elemento entre seus isótopos naturais."""
    tot = sum(a * m for a, m in isotopes.values())
    return [(nuc, element_wo * a * m / tot) for nuc, (a, m) in isotopes.items()]


def composite_corrected_wo():
    """HDPE-BN-Gd2O3 pretendido, em frações de MASSA (soma 1)."""
    comp = [("H1", 0.1144), ("C0", 0.6856), ("N14", 0.0564), ("O16", 0.0132)]
    comp += _split_by_mass(0.0436, _B_NAT)   # B natural, 4,36 % em massa
    comp += _split_by_mass(0.0868, _GD_NAT)  # Gd natural, 8,68 % em massa
    return comp


def _check_material_fix():
    if MATERIAL_FIX not in MATERIAL_FIX_MODES:
        raise ValueError(f"ARTICLE1_MATERIAL_FIX={MATERIAL_FIX!r}; use um de {MATERIAL_FIX_MODES}")


def build_model(thicknesses, materials_idx, ppm_boron=CRIT_PPM,
                batches=None, particles=None, inactive=None,
                generate_plots=False, verbose=False, threads=None, random_seed=None,
                source_mode=None):
    """
    Constrói o modelo OpenMC.
    Se generate_plots=True, salva 4 imagens de corte da geometria.
    """
    if batches is None:
        batches = BATCHES
    if particles is None:
        particles = PARTICLES
    if inactive is None:
        inactive = INACTIVE
    if threads is None:
        threads = THREADS
    if threads < 1:
        raise ValueError("threads deve ser pelo menos 1")

    print(f"🔧 build_model: batches={batches}, particles={particles}, inactive={inactive}", flush=True)

    thicknesses = np.asarray(thicknesses)
    materials_idx = np.asarray(materials_idx, dtype=int)
    boron_frac = ppm_boron * 1e-6

    # --- Materiais fixos ---
    core = openmc.Material(name='Core')
    core.set_density('g/cm3', 4.5)
    core.add_nuclide('U235', 0.01995)
    core.add_nuclide('U238', 0.08005)
    core.add_nuclide('B10', boron_frac * 0.199)
    core.add_nuclide('B11', boron_frac * 0.801)
    core.add_nuclide('C0', 0.9 - boron_frac)

    beo = openmc.Material(name='BeO')
    beo.set_density('g/cm3', 1.778)
    beo.add_nuclide('Be9', 1.0)

    zirc = openmc.Material(name='Zircaloy')
    zirc.set_density('g/cm3', 6.489)
    for nuc, wo in [('Zr90',0.49692),('Zr91',0.10957),('Zr92',0.16933),('Zr94',0.17533),('Zr96',0.02885),
                    ('Cr50',0.000417),('Cr52',0.00837),('Cr53',0.000967),('Cr54',0.000245),
                    ('Fe54',0.000565),('Fe56',0.00919),('Fe57',0.000216),('Fe58',2.93e-5)]:
        zirc.add_nuclide(nuc, wo)

    air = openmc.Material(name='Air')
    air.set_density('g/cm3', 0.0012)
    air.add_nuclide('N14', 0.78)
    air.add_nuclide('O16', 0.21)
    air.add_nuclide('Ar40', 0.01)

    steel = openmc.Material(name='Steel')
    steel.set_density('g/cm3', 7.94)
    steel.add_nuclide('Fe56', 0.985)
    steel.add_nuclide('Cr52', 0.01)
    steel.add_nuclide('Ni58', 0.005)

    # --- Materiais de blindagem ---
    _check_material_fix()
    # 'ao' reproduz a v1.6 (padrão do OpenMC); 'wo' aplica a correção.
    pt_other = 'wo' if MATERIAL_FIX == 'all' else 'ao'
    all_materials = {}
    wb4 = openmc.Material(name='WB4'); wb4.set_density('g/cm3', 12.2)
    for nuc, wo in [('W182',0.265),('W183',0.1431),('W184',0.3064),('W186',0.2843),('W180',0.0012),
                    ('B10',0.0379),('B11',0.1525)]:
        wb4.add_nuclide(nuc, wo, pt_other)
    all_materials['WB4'] = wb4

    w = openmc.Material(name='Tungsten'); w.set_density('g/cm3', 19.25)
    for nuc, wo in [('W182',0.265),('W183',0.1431),('W184',0.3064),('W186',0.2843),('W180',0.0012)]:
        w.add_nuclide(nuc, wo)
    all_materials['Tungsten'] = w

    b4c = openmc.Material(name='B4C'); b4c.set_density('g/cm3', 2.52)
    b4c.add_nuclide('B10',0.1558,pt_other); b4c.add_nuclide('B11',0.6272,pt_other); b4c.add_nuclide('C0',0.2170,pt_other)
    all_materials['B4C'] = b4c

    uhmwpe = openmc.Material(name='UHMWPE'); uhmwpe.set_density('g/cm3', 0.94)
    uhmwpe.add_nuclide('C0',0.857,pt_other); uhmwpe.add_nuclide('H1',0.143,pt_other)
    all_materials['UHMWPE'] = uhmwpe

    sic = openmc.Material(name='SiC'); sic.set_density('g/cm3', 3.21)
    sic.add_nuclide('Si28',0.7005,pt_other); sic.add_nuclide('C0',0.2995,pt_other)
    all_materials['SiC'] = sic

    hdpe = openmc.Material(name='HDPE-BN-Gd2O3'); hdpe.set_density('g/cm3', 1.12)
    if MATERIAL_FIX in ('composite', 'all'):
        for nuc, wo in composite_corrected_wo():
            hdpe.add_nuclide(nuc, wo, 'wo')
    else:  # modelo executado na v1.6 (frações lidas como atômicas, só Gd-152)
        for nuc, wo in [('H1',0.1144),('C0',0.6856),('B10',0.00868),('B11',0.03492),
                        ('N14',0.0564),('Gd152',0.0868),('O16',0.0132)]:
            hdpe.add_nuclide(nuc, wo)
    all_materials['HDPE-BN-Gd2O3'] = hdpe

    shield_materials = [all_materials[MATERIAL_NAMES[idx]] for idx in materials_idx]

    # --- Geometria ---
    xmin, xmax = -601.5, 601.5
    ymin, ymax = -117.0, 117.0
    zmin, zmax = -119.5, 119.5
    z_abdomen = -119.5 + 100.0

    detector_in_core = openmc.Sphere(x0=195, y0=0, z0=0, r=10.0)
    cell_in_core = openmc.Cell(name='Detector_in_core', fill=air, region=-detector_in_core)

    detector_lat = openmc.Sphere(x0=195, y0=217, z0=z_abdomen, r=22.9)
    cell_lat = openmc.Cell(name='Detector_lateral', fill=air, region=-detector_lat)
    detector_ext = openmc.Sphere(x0=701.5, y0=0, z0=z_abdomen, r=22.9)
    cell_ext = openmc.Cell(name='Detector_extremidade', fill=air, region=-detector_ext)

    core_region = (-openmc.XCylinder(y0=0.0, z0=0.0, r=80.0) & +openmc.XPlane(0) & -openmc.XPlane(390) & +detector_in_core)
    core_cell = openmc.Cell(fill=core, region=core_region)

    reflector_region = (-openmc.XCylinder(y0=0.0, z0=0.0, r=100.0) & +openmc.XPlane(0) & -openmc.XPlane(390) & ~core_region)
    reflector_cell = openmc.Cell(fill=beo, region=reflector_region)

    vessel_region = (-openmc.XCylinder(y0=0.0, z0=0.0, r=105.0) & +openmc.XPlane(0) & -openmc.XPlane(390) &
                     ~reflector_region & ~core_region)
    vessel_cell = openmc.Cell(fill=zirc, region=vessel_region)

    current = (xmin, xmax, ymin, ymax, zmin, zmax)
    shield_cells = []
    for mat, t in zip(shield_materials, thicknesses):
        nxmin = current[0] - t; nxmax = current[1] + t
        nymin = current[2] - t; nymax = current[3] + t
        nzmin = current[4] - t; nzmax = current[5] + t
        outer_box = (+openmc.XPlane(nxmin) & -openmc.XPlane(nxmax) &
                     +openmc.YPlane(nymin) & -openmc.YPlane(nymax) &
                     +openmc.ZPlane(nzmin) & -openmc.ZPlane(nzmax))
        inner_box = (+openmc.XPlane(current[0]) & -openmc.XPlane(current[1]) &
                     +openmc.YPlane(current[2]) & -openmc.YPlane(current[3]) &
                     +openmc.ZPlane(current[4]) & -openmc.ZPlane(current[5]))
        reg = outer_box & ~inner_box
        shield_cells.append(openmc.Cell(fill=mat, region=reg))
        current = (nxmin, nxmax, nymin, nymax, nzmin, nzmax)

    inner_air_region = (+openmc.XPlane(xmin) & -openmc.XPlane(xmax) &
                        +openmc.YPlane(ymin) & -openmc.YPlane(ymax) &
                        +openmc.ZPlane(zmin) & -openmc.ZPlane(zmax)) & \
                       ~core_region & ~reflector_region & ~vessel_region & \
                       ~reduce(lambda a,b: a|b, [c.region for c in shield_cells]) & \
                       +detector_lat & +detector_ext & +detector_in_core
    air_cell = openmc.Cell(fill=air, region=inner_air_region)

    world_sphere = openmc.Sphere(r=2000.0, boundary_type='vacuum')
    outer_air_region = -world_sphere & ~inner_air_region & \
                       ~core_region & ~reflector_region & ~vessel_region & \
                       ~reduce(lambda a,b: a|b, [c.region for c in shield_cells]) & \
                       +detector_lat & +detector_ext & +detector_in_core
    outer_air_cell = openmc.Cell(fill=air, region=outer_air_region)
    graveyard_cell = openmc.Cell(region=+world_sphere)
    graveyard_cell.importance = {'neutron':0, 'photon':0}

    # Malhas
    mesh_lat = openmc.RegularMesh(); mesh_lat.dimension = [10,10,10]
    mesh_lat.lower_left = [195-20, 217-12.5, z_abdomen-25]
    mesh_lat.upper_right = [195+20, 217+12.5, z_abdomen+25]

    mesh_ext = openmc.RegularMesh(); mesh_ext.dimension = [10,10,10]
    mesh_ext.lower_left = [701.5-12.5, -20, z_abdomen-25]
    mesh_ext.upper_right = [701.5+12.5, 20, z_abdomen+25]

    mesh_diag = openmc.RegularMesh(); mesh_diag.dimension = [10,10,10]
    mesh_diag.lower_left = [530, -100, -100]
    mesh_diag.upper_right = [570, 100, 100]

    mesh_test_400 = openmc.RegularMesh(); mesh_test_400.dimension = [10,10,10]
    mesh_test_400.lower_left = [395,10,-15]; mesh_test_400.upper_right = [405,40,15]
    mesh_test_500 = openmc.RegularMesh(); mesh_test_500.dimension = [10,10,10]
    mesh_test_500.lower_left = [495,10,-15]; mesh_test_500.upper_right = [505,40,15]

    # --- Tallies (nêutrons + fótons) ---
    eb_n, dc_n = openmc.data.dose_coefficients(particle='neutron', geometry='AP')
    dose_filter_n = openmc.EnergyFunctionFilter(eb_n, dc_n)
    eb_p, dc_p = openmc.data.dose_coefficients(particle='photon', geometry='AP')
    dose_filter_p = openmc.EnergyFunctionFilter(eb_p, dc_p)

    tallies = openmc.Tallies()

    # Doses nas esferas
    for name, cell, pf, extra_filter in [
        ('dose_lateral_n', cell_lat, 'neutron', dose_filter_n),
        ('dose_lateral_p', cell_lat, 'photon', dose_filter_p),
        ('dose_extremidade_n', cell_ext, 'neutron', dose_filter_n),
        ('dose_extremidade_p', cell_ext, 'photon', dose_filter_p),
    ]:
        tally = openmc.Tally(name=name)
        tally.filters = [openmc.CellFilter([cell]), extra_filter]
        tally.scores = ['flux']
        tally.particle_filter = [pf]
        tallies += [tally]

    # Fluxo bruto nas esferas (debug)
    for name, cell in [('flux_lateral_debug', cell_lat), ('flux_extremidade_debug', cell_ext)]:
        tally = openmc.Tally(name=name)
        tally.filters = [openmc.CellFilter([cell])]
        tally.scores = ['flux']
        tally.particle_filter = ['neutron']
        tallies += [tally]

    # Fluxo nas malhas principais
    for name, mesh in [('mesh_lateral', mesh_lat), ('mesh_extremidade', mesh_ext)]:
        tally = openmc.Tally(name=name)
        tally.filters = [openmc.MeshFilter(mesh)]
        tally.scores = ['flux']
        tally.particle_filter = ['neutron']
        tallies += [tally]

    # Doses nas malhas (nêutrons e fótons)
    for name, mesh, pf, extra_filter in [
        ('dose_mesh_lateral', mesh_lat, 'neutron', dose_filter_n),
        ('dose_mesh_extremidade', mesh_ext, 'neutron', dose_filter_n),
        ('dose_mesh_lateral_photon', mesh_lat, 'photon', dose_filter_p),
        ('dose_mesh_extremidade_photon', mesh_ext, 'photon', dose_filter_p),
    ]:
        tally = openmc.Tally(name=name)
        tally.filters = [openmc.MeshFilter(mesh), extra_filter]
        tally.scores = ['flux']
        tally.particle_filter = [pf]
        tallies += [tally]

    # Detector interno
    for name, pf in [('flux_in_core', 'neutron'), ('flux_in_core_photon', 'photon')]:
        tally = openmc.Tally(name=name)
        tally.filters = [openmc.CellFilter([cell_in_core])]
        tally.scores = ['flux']
        tally.particle_filter = [pf]
        tallies += [tally]

    # Testes x=400 e x=500
    for mesh, xpos in [(mesh_test_400, 400), (mesh_test_500, 500)]:
        for pf in ['neutron', 'photon']:
            name = f'test_flux_{xpos}_{pf}'
            tally = openmc.Tally(name=name)
            tally.filters = [openmc.MeshFilter(mesh)]
            tally.scores = ['flux']
            tally.particle_filter = [pf]
            tallies += [tally]

    # Malha diagnóstica
    tally_diag = openmc.Tally(name='mesh_diagnostico')
    tally_diag.filters = [openmc.MeshFilter(mesh_diag)]
    tally_diag.scores = ['flux']
    tally_diag.particle_filter = ['neutron']
    tallies += [tally_diag]

    # --- Settings ---
    settings = openmc.Settings()
    settings.run_mode = 'eigenvalue'
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.photon_transport = True
    settings.threads = threads
    if random_seed is not None:
        settings.seed = int(random_seed)
    source_mode = SOURCE_MODE if source_mode is None else source_mode
    if source_mode == "uniform":
        box = openmc.stats.Box(CORE_SOURCE_LL, CORE_SOURCE_UR)
        try:
            settings.source = openmc.IndependentSource(space=box, constraints={"fissionable": True})
        except TypeError:  # API anterior ao 0.15
            settings.source = openmc.IndependentSource(
                space=openmc.stats.Box(CORE_SOURCE_LL, CORE_SOURCE_UR, only_fissionable=True))
    elif source_mode != "default":
        raise ValueError(f"source_mode inválido: {source_mode!r} (use 'default' ou 'uniform')")
    settings.fission_bank_size = int(settings.particles * 50)
    settings.fission_bank_buffer = int(0.2 * settings.fission_bank_size)

    # --- Modelo final ---
    root = openmc.Universe(cells=[
        cell_in_core,
        cell_lat,
        cell_ext,
        core_cell,
        reflector_cell,
        vessel_cell,
        *shield_cells,
        air_cell,
        outer_air_cell,
        graveyard_cell,
    ])
    geometry = openmc.Geometry(root)
    materials_list = [core, beo, zirc, air, steel] + shield_materials

   # Para ver os tallies, é só colocar True na função
    if verbose:
        print("Tallies definidas no modelo:")
        for t in tallies:
            print(f"  {t.name}")

    model = openmc.Model(geometry, materials_list, settings, tallies)

    # --- PLOTS OPCIONAIS ---
    if generate_plots:
        print("🔍 Gerando plots para inspeção visual...", flush=True)
        # Plot 1 – interface yz
        plot_interface = model.geometry.plot(
            basis='yz', origin=(601.5, 0, 0),
            width=(300, 300), pixels=(500, 500),
            color_by='cell'
        )
        plot_interface.figure.savefig('interface_yz.png', dpi=600)

        # Plot 2 – visão geral em xz
        plot_air = model.geometry.plot(
            basis='xz', origin=(0, 0, 0),
            width=(2000, 2000), pixels=(800, 800),
            color_by='cell'
        )
        plot_air.figure.savefig('air_coverage_xz.png', dpi=600)

        # Plot 3 – corte xz com cores por célula
        plot_xz = model.geometry.plot(
            basis='xz', origin=(0, 0, 0),
            width=(2000, 2000), pixels=(800, 800),
            color_by='cell'
        )
        plot_xz.figure.savefig('geometry_xz_cells.png', dpi=600)

        # Plot 4 – corte xy
        plot_xy = model.geometry.plot(
            basis='xy', origin=(0, 0, 0),
            width=(2000, 2000), pixels=(800, 800),
            color_by='cell'
        )
        plot_xy.figure.savefig('geometry_xy_cells.png', dpi=600)

        print("Plots salvos.", flush=True)

    return model

# ============================================================================
# EXECUÇÃO DE UMA SIMULAÇÃO (função individual)
# ============================================================================
def run_simulation(thicknesses, materials_idx, run_dir,
                   batches=None, particles=None, inactive=None,
                   generate_plots=False, threads=None, random_seed=None,
                   source_mode=None):
    """
    Executa uma única simulação OpenMC.
    Retorna (dose_radial, dose_axial, dose_radial_std, dose_axial_std, sp_path).
    """
    if batches is None:
        batches = BATCHES
    if particles is None:
        particles = PARTICLES
    if inactive is None:
        inactive = INACTIVE
    if threads is None:
        threads = THREADS
    if threads < 1:
        raise ValueError("threads deve ser pelo menos 1")

    print(f"🔧 run_simulation: batches={batches}, particles={particles}, inactive={inactive}, threads={threads}, random_seed={random_seed}, source_mode={source_mode or SOURCE_MODE}", flush=True)
    print(f"   📐 Configuração: espessuras={thicknesses}, materiais={materials_idx}", flush=True)

    # Limpeza e criação do diretório
    if os.path.exists(run_dir):
        if os.path.isdir(run_dir):
            for f in glob.glob(os.path.join(run_dir, "*.xml")) + glob.glob(os.path.join(run_dir, "*.h5")):
                os.remove(f)
        else:
            backup = run_dir + ".bak"
            cnt = 1
            while os.path.exists(backup):
                backup = f"{run_dir}.bak{cnt}"; cnt += 1
            os.rename(run_dir, backup)
            logger.warning(f"Arquivo conflitante renomeado para {backup}")
    os.makedirs(run_dir, exist_ok=True)

    start = time.time()
    try:
        model = build_model(thicknesses, materials_idx,
                            batches=batches, particles=particles, inactive=inactive,
                            generate_plots=generate_plots, threads=threads,
                            random_seed=random_seed, source_mode=source_mode)

        # Força os valores no modelo
        model.settings.batches = batches
        model.settings.inactive = inactive
        model.settings.particles = particles
        model.settings.threads = threads
        os.environ["OMP_NUM_THREADS"] = str(threads)
        print(f"🔧 FORÇADO: batches={model.settings.batches}, particles={model.settings.particles}, inactive={model.settings.inactive}", flush=True)

        cwd = os.getcwd()
        os.chdir(run_dir)

        model.export_to_xml()

        # Corrige settings.xml manualmente (garantia)
        with open("settings.xml", "r") as f:
            content = f.read()
        if f"<batches>{batches}</batches>" not in content:
            print(f"⚠️ settings.xml não contém batches={batches}. Corrigindo...", flush=True)
            content = re.sub(r'<batches>\d+</batches>', f'<batches>{batches}</batches>', content)
            with open("settings.xml", "w") as f:
                f.write(content)
            print(f"✅ settings.xml corrigido para batches={batches}", flush=True)

        model.run()
        os.chdir(cwd)

        sp_files = glob.glob(os.path.join(run_dir, "statepoint.*.h5"))
        if not sp_files:
            raise RuntimeError("Nenhum statepoint encontrado.")
        
        # Extrai doses das esferas
        dose_radial, dose_axial, dose_radial_std, dose_axial_std = extract_doses_from_statepoint(sp_files[0])
        
        # ===== NOVO: deletar statepoint após extração =====
        try:
            tamanho_mb = os.path.getsize(sp_files[0]) / (1024 * 1024)
            os.remove(sp_files[0])
            logger.info(f"   🗑️ Statepoint removido ({tamanho_mb:.1f} MB)")
        except Exception as e:
            logger.warning(f"   ⚠️ Não foi possível remover statepoint: {e}")
        # ================================================
        
        logger.info(f"Concluído em {time.time()-start:.1f}s. Doses: radial={dose_radial:.3e}, axial={dose_axial:.3e}")
        return dose_radial, dose_axial, dose_radial_std, dose_axial_std, sp_files[0]
    except Exception as e:
        logger.error(f"Erro na simulação: {e}")
        return np.nan, np.nan, np.nan, np.nan, None

# ============================================================================
# AVALIAÇÃO EM LOTE (para Active Learning)
# ============================================================================
def evaluate_batch(configs, output_base, batches=None, particles=None, inactive=None,
                   generate_plots=False, verbose=True, parallel=True,
                   max_workers=1, openmc_threads=None,
                   random_seeds=None, source_mode=None, return_std=False):
    """
    Avalia um lote de configurações no OpenMC (em paralelo ou série).

    Parâmetros:
        configs : list of tuples (thicknesses, materials_idx)
        output_base : str, diretório base para salvar as simulações
        batches, particles, inactive : parâmetros da simulação
        generate_plots : bool, se True gera plots de geometria (cuidado: muitos arquivos)
        verbose : bool
        parallel : bool, usa ProcessPoolExecutor se True
        max_workers : máximo de simulações OpenMC concorrentes (padrão: 1)
        openmc_threads : threads OpenMC por simulação (padrão: THREADS)
        random_seeds : lista com a seed do OpenMC de cada configuração (None = seed padrão)
        source_mode : "default" ou "uniform" (None = SOURCE_MODE)
        return_std : se True, acrescenta as colunas [dose_radial_std, dose_axial_std]

    Retorna:
        np.ndarray shape (len(configs), 4) com [dose_radial, dose_axial, peso_kg, volume_m3]
        (ou 6 colunas com return_std=True)
    """
    logger.info(f"🔍 [evaluate_batch] Iniciando com {len(configs)} configurações")
    logger.info(f"   output_base: {output_base}")

    # Limpa e recria o diretório base
    if os.path.exists(output_base):
        if os.path.isdir(output_base):
            shutil.rmtree(output_base)
        else:
            os.remove(output_base)
    os.makedirs(output_base, exist_ok=True)

    results = [None] * len(configs)
    if max_workers < 1:
        raise ValueError("max_workers deve ser pelo menos 1")
    if openmc_threads is None:
        openmc_threads = THREADS
    if openmc_threads < 1:
        raise ValueError("openmc_threads deve ser pelo menos 1")
    if random_seeds is None:
        random_seeds = [None] * len(configs)
    if len(random_seeds) != len(configs):
        raise ValueError("random_seeds deve ter um elemento por configuração")
    n_cols = 6 if return_std else 4

    def _row(res, th, mats):
        peso_kg, volume_m3 = compute_weight_volume(th, mats)
        row = (res[0], res[1], peso_kg, volume_m3)
        return row + (res[2], res[3]) if return_std else row

    if parallel:
        worker_count = min(max_workers, len(configs), os.cpu_count() or 4)
        if verbose:
            logger.info(
                f"🔧 Executando {len(configs)} simulações com {worker_count} workers "
                f"× {openmc_threads} threads OpenMC (máximo solicitado: "
                f"{worker_count * openmc_threads} threads)."
            )

        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_idx = {}
            for i, (th, mats) in enumerate(configs):
                run_dir = os.path.join(output_base, f"run_{i:03d}")
                future = executor.submit(
                    run_simulation, th, mats, run_dir,
                    batches=batches, particles=particles, inactive=inactive,
                    generate_plots=generate_plots, threads=openmc_threads,
                    random_seed=random_seeds[i], source_mode=source_mode
                )
                future_to_idx[future] = i

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    res = future.result()  # (dose_rad, dose_ax, std_rad, std_ax, sp_path)
                    # Precisamos de peso e volume também – calculamos aqui
                    th, mats = configs[idx]
                    results[idx] = _row(res, th, mats)
                except Exception as e:
                    logger.error(f"❌ Erro na configuração {idx+1}: {e}")
                    results[idx] = (np.nan,) * n_cols
    else:
        if verbose:
            logger.info(f"🔧 Executando {len(configs)} simulações em série.")
        for i, (th, mats) in enumerate(configs):
            run_dir = os.path.join(output_base, f"run_{i:03d}")
            try:
                res = run_simulation(th, mats, run_dir,
                                     batches=batches, particles=particles, inactive=inactive,
                                     generate_plots=generate_plots,
                                     threads=openmc_threads,
                                     random_seed=random_seeds[i], source_mode=source_mode)
                results[i] = _row(res, th, mats)
            except Exception as e:
                logger.error(f"❌ Erro na configuração {i+1}: {e}")
                results[i] = (np.nan,) * n_cols

    # Garantir que todos os resultados foram preenchidos
    for i, r in enumerate(results):
        if r is None:
            results[i] = (np.nan,) * n_cols

    return np.array(results, dtype=np.float64)

# ============================================================================
# FUNÇÃO PARA IMPRIMIR RESUMO (usada no modo standalone)
# ============================================================================
def print_summary(config_id, metrics, rel_rad, rel_ax):
    print("\n" + "="*70, flush=True)
    print(f"RESULTADOS DA CONFIGURAÇÃO {config_id}", flush=True)
    print("="*70, flush=True)

    k_eff = metrics.get('k_eff', np.nan)
    k_eff_std = metrics.get('k_eff_std', np.nan)
    if not np.isnan(k_eff):
        print(f"k_eff = {k_eff:.5f} ± {k_eff_std:.5f}", flush=True)
    else:
        print("k_eff = N/A", flush=True)

    print("\n--- DOSES EFETIVAS (mSv/s) para 22 MWt ---", flush=True)
    for label, key in [
        ("Esfera lateral (y=217 cm)", "dose_radial_mSv_s"),
        ("Esfera extremidade (x=701.5 cm)", "dose_axial_mSv_s"),
        ("Malha lateral (média)", "dose_mesh_lateral_mSv_s"),
        ("Malha extremidade (média)", "dose_mesh_extremidade_mSv_s"),
    ]:
        val = metrics.get(key, np.nan)
        std_key = key.replace("_mSv_s", "_std_mSv_s")
        std_val = metrics.get(std_key, np.nan)
        if not np.isnan(val):
            print(f"{label:30} : {val:.3e} ± {std_val:.3e}", flush=True)
        else:
            print(f"{label:30} : N/A", flush=True)

    print("="*70, flush=True)

    print("\n--- FLUXOS DE DIAGNÓSTICO (n/cm² per fission) ---", flush=True)
    diag_labels = [
        ("Detector interno (núcleo) n", "flux_core_n"),
        ("Detector interno (núcleo) p", "flux_core_p"),
        ("Teste x=400 n", "flux_test_400_n"),
        ("Teste x=400 p", "flux_test_400_p"),
        ("Teste x=500 n", "flux_test_500_n"),
        ("Teste x=500 p", "flux_test_500_p"),
        ("Fluxo bruto lateral (esfera)", "flux_lat_debug_n"),
        ("Fluxo bruto extremidade (esfera)", "flux_ext_debug_n"),
        ("Malha lateral (média)", "flux_mesh_lat_n"),
        ("Malha extremidade (média)", "flux_mesh_ext_n"),
        ("Malha diagnóstica (x≈550)", "flux_diag_n"),
    ]
    for label, key in diag_labels:
        val = metrics.get(key, np.nan)
        std_key = key + "_std"
        std_val = metrics.get(std_key, np.nan)
        if not np.isnan(val):
            print(f"{label:30} : {val:.3e} ± {std_val:.3e}", flush=True)
        else:
            print(f"{label:30} : N/A", flush=True)

    print("="*70, flush=True)

    print("\n--- ANÁLISE DE SENSIBILIDADE (incertezas relativas) ---", flush=True)
    if not np.isnan(k_eff) and k_eff != 0:
        print(f"Incerteza relativa do k_eff           : {k_eff_std/k_eff*100:.2f}%", flush=True)
    else:
        print("Incerteza relativa do k_eff           : N/A", flush=True)
    if not np.isnan(rel_rad):
        print(f"Incerteza relativa da dose lateral    : {rel_rad:.2f}%", flush=True)
    else:
        print("Incerteza relativa da dose lateral    : N/A", flush=True)
    if not np.isnan(rel_ax):
        print(f"Incerteza relativa da dose extremidade: {rel_ax:.2f}%", flush=True)
    else:
        print("Incerteza relativa da dose extremidade: N/A", flush=True)
    print("="*70 + "\n", flush=True)

# ============================================================================
# MODO STANDALONE (argparse)
# ============================================================================
def main():
    print("🚀 MAIN INICIADA", flush=True)

    parser = argparse.ArgumentParser(description="Simulador OpenMC para DOE e testes")
    parser.add_argument('--config-id', type=int, default=None,
                        help='Processa apenas uma configuração específica (1-indexed)')
    parser.add_argument('--start-config', type=int, default=None,
                        help='Primeira configuração (inclusiva) de uma faixa 1-indexed')
    parser.add_argument('--end-config', type=int, default=None,
                        help='Última configuração (inclusiva) de uma faixa 1-indexed')
    parser.add_argument('--batches', type=int, default=None,
                        help='Número de batches (padrão: 100)')
    parser.add_argument('--particles', type=int, default=None,
                        help='Partículas por batch (padrão: 500000)')
    parser.add_argument('--inactive', type=int, default=None,
                        help='Batches inativos (padrão: 20)')
    parser.add_argument('--threads', type=int, default=None,
                        help='Threads OpenMC por simulação (padrão: 6)')
    parser.add_argument('--random-seed', type=int, default=None,
                        help='Semente base OpenMC; cada config recebe base + config_id - 1')
    parser.add_argument('--output-base', type=str, default=None,
                        help='Diretório base para os resultados')
    parser.add_argument('--config-csv', type=str, default=None,
                        help='CSV de configurações com x1..x6 e mat1..mat6; sobrescreve o DOE padrão')
    parser.add_argument('--force', action='store_true',
                        help='Força reexecução mesmo se já processado')
    parser.add_argument('--max-configs', type=int, default=None,
                        help='Número máximo de configurações a processar')
    parser.add_argument('--plots', action='store_true',
                        help='Gera plots de geometria (interface_yz, air_coverage, etc.)')
    args = parser.parse_args()
    if args.config_id is not None and (args.start_config is not None or args.end_config is not None):
        parser.error('--config-id não pode ser combinado com --start-config/--end-config')
    if args.start_config is not None and args.start_config < 1:
        parser.error('--start-config deve ser pelo menos 1')
    if args.end_config is not None and args.end_config < 1:
        parser.error('--end-config deve ser pelo menos 1')
    if args.random_seed is not None and args.random_seed < 1:
        parser.error('--random-seed deve ser pelo menos 1')
    if (args.start_config is not None and args.end_config is not None
            and args.end_config < args.start_config):
        parser.error('--end-config deve ser maior ou igual a --start-config')

    print("=== SIMULATE_REUTILIZAVEL.PY INICIADO ===", flush=True)
    print(f"🔧 ARGS: {args}", flush=True)

    # Atualiza variáveis globais com os argumentos
    global BATCHES, PARTICLES, INACTIVE, THREADS, OUTPUT_BASE, RESULT_CSV, PROGRESS_FILE
    if args.batches is not None:
        BATCHES = args.batches
    if args.particles is not None:
        PARTICLES = args.particles
    if args.inactive is not None:
        INACTIVE = args.inactive
    if args.threads is not None:
        if args.threads < 1:
            parser.error('--threads deve ser pelo menos 1')
        THREADS = args.threads
        # model.run inicia o executável OpenMC como subprocesso; manter esta
        # variável coerente evita bibliotecas OpenMP criando mais threads que
        # o limite solicitado no settings.xml.
        os.environ["OMP_NUM_THREADS"] = str(THREADS)
    if args.output_base is not None:
        OUTPUT_BASE = args.output_base
        RESULT_CSV = os.path.join(OUTPUT_BASE, "openmc_results_complete.csv")
        PROGRESS_FILE = os.path.join(OUTPUT_BASE, "processed.txt")
    if args.config_csv is not None:
        CONFIG_CSV = args.config_csv

    print(f"🔧 BATCHES FINAL = {BATCHES}", flush=True)
    print(f"🔧 PARTICLES FINAL = {PARTICLES}", flush=True)
    print(f"🔧 INACTIVE FINAL = {INACTIVE}", flush=True)
    print(f"🔧 THREADS FINAL = {THREADS}", flush=True)
    print(f"🔧 OUTPUT_BASE FINAL = {OUTPUT_BASE}", flush=True)

    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # Colunas do CSV final (mesmas do simulate.py)
    COLUMNS = [
        "x1","x2","x3","x4","x5","x6",
        "mat1","mat2","mat3","mat4","mat5","mat6",
        "dose_radial_mSv_s","dose_radial_std_mSv_s","rel_error_radial_pct",
        "dose_axial_mSv_s","dose_axial_std_mSv_s","rel_error_axial_pct",
        "dose_mesh_lateral_mSv_s","dose_mesh_lateral_std_mSv_s","rel_error_mesh_lateral_pct",
        "dose_mesh_extremidade_mSv_s","dose_mesh_extremidade_std_mSv_s","rel_error_mesh_ext_pct",
        "peso_kg","volume_m3",
        "flux_core_n","flux_core_n_std",
        "flux_core_p","flux_core_p_std",
        "flux_test_400_n","flux_test_400_n_std",
        "flux_test_400_p","flux_test_400_p_std",
        "flux_test_500_n","flux_test_500_n_std",
        "flux_test_500_p","flux_test_500_p_std",
        "flux_lat_debug_n","flux_lat_debug_n_std",
        "flux_ext_debug_n","flux_ext_debug_n_std",
        "flux_mesh_lat_n","flux_mesh_lat_n_std",
        "flux_mesh_ext_n","flux_mesh_ext_n_std",
        "flux_diag_n","flux_diag_n_std",
        "k_eff","k_eff_std",
    ]

    if not os.path.exists(CONFIG_CSV):
        raise FileNotFoundError(f"Arquivo não encontrado: {CONFIG_CSV}")

    df_configs = pd.read_csv(CONFIG_CSV)
    X = df_configs[[f"x{i+1}" for i in range(6)]].values
    M = df_configs[[f"mat{i+1}" for i in range(6)]].values.astype(int)
    n_configs = len(X)

    processed = set()
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            processed = {int(line.strip()) for line in f}
        logger.info(f"Progresso recuperado: {len(processed)} já processados.")

    results = []

    for idx in range(n_configs):
        config_id = idx + 1

        if args.start_config is not None and config_id < args.start_config:
            continue
        if args.end_config is not None and config_id > args.end_config:
            break
        if args.max_configs is not None and config_id > args.max_configs:
            logger.info(f"✅ Limite de {args.max_configs} configurações atingido. Encerrando.")
            break

        if args.config_id is not None and config_id != args.config_id:
            continue

        if config_id in processed and not args.force:
            logger.info(f"Configuração {config_id} já processada. Pulando.")
            continue

        thicknesses = X[idx]
        materials_idx = M[idx]
        try:
            validate_input(thicknesses, materials_idx)
        except ValueError as e:
            logger.error(f"Config {config_id} inválida: {e}. Pulando.")
            continue

        run_dir = os.path.join(OUTPUT_BASE, f"run_{config_id:03d}")
        logger.info(f"Configuração {config_id}/{n_configs}: esp={thicknesses}, mat={materials_idx}")

        # Tenta reutilizar statepoint existente
        sp_files = glob.glob(os.path.join(run_dir, "statepoint.*.h5"))
        if sp_files and not args.force:
            try:
                dose_radial, dose_axial, dose_radial_std, dose_axial_std = extract_doses_from_statepoint(sp_files[0])
                logger.info("  Statepoint existente – doses extraídas.")
                sp_path = sp_files[0]
            except Exception as e:
                logger.warning(f"  Erro ao extrair statepoint: {e}. Reexecutando...")
                dose_radial, dose_axial, dose_radial_std, dose_axial_std, sp_path = run_simulation(
                    thicknesses, materials_idx, run_dir,
                    batches=BATCHES, particles=PARTICLES, inactive=INACTIVE,
                    generate_plots=args.plots,
                    random_seed=(args.random_seed + config_id - 1 if args.random_seed is not None else None))
        else:
            dose_radial, dose_axial, dose_radial_std, dose_axial_std, sp_path = run_simulation(
                thicknesses, materials_idx, run_dir,
                batches=BATCHES, particles=PARTICLES, inactive=INACTIVE,
                generate_plots=args.plots,
                random_seed=(args.random_seed + config_id - 1 if args.random_seed is not None else None))

        # Carrega statepoint para extrair todas as métricas
        sp = openmc.StatePoint(sp_path) if sp_path and os.path.exists(sp_path) else None

        metrics = {
            'dose_radial_mSv_s': dose_radial,
            'dose_radial_std_mSv_s': dose_radial_std,
            'dose_axial_mSv_s': dose_axial,
            'dose_axial_std_mSv_s': dose_axial_std,
            'dose_mesh_lateral_mSv_s': np.nan,
            'dose_mesh_lateral_std_mSv_s': np.nan,
            'dose_mesh_extremidade_mSv_s': np.nan,
            'dose_mesh_extremidade_std_mSv_s': np.nan,
            'flux_core_n': np.nan, 'flux_core_n_std': np.nan,
            'flux_core_p': np.nan, 'flux_core_p_std': np.nan,
            'flux_test_400_n': np.nan, 'flux_test_400_n_std': np.nan,
            'flux_test_400_p': np.nan, 'flux_test_400_p_std': np.nan,
            'flux_test_500_n': np.nan, 'flux_test_500_n_std': np.nan,
            'flux_test_500_p': np.nan, 'flux_test_500_p_std': np.nan,
            'flux_lat_debug_n': np.nan, 'flux_lat_debug_n_std': np.nan,
            'flux_ext_debug_n': np.nan, 'flux_ext_debug_n_std': np.nan,
            'flux_mesh_lat_n': np.nan, 'flux_mesh_lat_n_std': np.nan,
            'flux_mesh_ext_n': np.nan, 'flux_mesh_ext_n_std': np.nan,
            'flux_diag_n': np.nan, 'flux_diag_n_std': np.nan,
            'k_eff': np.nan, 'k_eff_std': np.nan,
        }

        if sp:
            metrics['k_eff'] = sp.keff.nominal_value
            metrics['k_eff_std'] = sp.keff.std_dev

            # Doses nas malhas
            try:
                dose_n_mesh_lat = sp.get_tally(name='dose_mesh_lateral').mean.ravel().mean()
                dose_n_mesh_lat_std = sp.get_tally(name='dose_mesh_lateral').std_dev.ravel().mean()
                dose_n_mesh_ext = sp.get_tally(name='dose_mesh_extremidade').mean.ravel().mean()
                dose_n_mesh_ext_std = sp.get_tally(name='dose_mesh_extremidade').std_dev.ravel().mean()
                dose_p_mesh_lat = sp.get_tally(name='dose_mesh_lateral_photon').mean.ravel().mean()
                dose_p_mesh_lat_std = sp.get_tally(name='dose_mesh_lateral_photon').std_dev.ravel().mean()
                dose_p_mesh_ext = sp.get_tally(name='dose_mesh_extremidade_photon').mean.ravel().mean()
                dose_p_mesh_ext_std = sp.get_tally(name='dose_mesh_extremidade_photon').std_dev.ravel().mean()
                dose_mesh_lat = dose_n_mesh_lat + dose_p_mesh_lat
                dose_mesh_ext = dose_n_mesh_ext + dose_p_mesh_ext
                dose_mesh_lat_std = np.sqrt(dose_n_mesh_lat_std**2 + dose_p_mesh_lat_std**2)
                dose_mesh_ext_std = np.sqrt(dose_n_mesh_ext_std**2 + dose_p_mesh_ext_std**2)
                metrics['dose_mesh_lateral_mSv_s'] = dose_mesh_lat * FISS_PER_SEC / 1e12
                metrics['dose_mesh_lateral_std_mSv_s'] = dose_mesh_lat_std * FISS_PER_SEC / 1e12
                metrics['dose_mesh_extremidade_mSv_s'] = dose_mesh_ext * FISS_PER_SEC / 1e12
                metrics['dose_mesh_extremidade_std_mSv_s'] = dose_mesh_ext_std * FISS_PER_SEC / 1e12
            except Exception as e:
                logger.warning(f"Erro ao extrair doses das malhas: {e}")

            # Detector interno
            try:
                metrics['flux_core_n'] = sp.get_tally(name='flux_in_core').mean.ravel()[0]
                metrics['flux_core_n_std'] = sp.get_tally(name='flux_in_core').std_dev.ravel()[0]
                metrics['flux_core_p'] = sp.get_tally(name='flux_in_core_photon').mean.ravel()[0]
                metrics['flux_core_p_std'] = sp.get_tally(name='flux_in_core_photon').std_dev.ravel()[0]
            except Exception as e:
                logger.warning(f"Erro ao extrair fluxo interno: {e}")

            # Testes x=400 e x=500
            for xpos in [400, 500]:
                for pf in ['neutron', 'photon']:
                    name = f'test_flux_{xpos}_{pf}'
                    try:
                        tally = sp.get_tally(name=name)
                        mean = tally.mean.ravel().mean()
                        std = tally.std_dev.ravel().mean()
                        key_mean = f'flux_test_{xpos}_{pf[0]}'
                        key_std = f'flux_test_{xpos}_{pf[0]}_std'
                        metrics[key_mean] = mean
                        metrics[key_std] = std
                    except Exception:
                        pass

            # Fluxo bruto nas esferas
            try:
                metrics['flux_lat_debug_n'] = sp.get_tally(name='flux_lateral_debug').mean.ravel()[0]
                metrics['flux_lat_debug_n_std'] = sp.get_tally(name='flux_lateral_debug').std_dev.ravel()[0]
                metrics['flux_ext_debug_n'] = sp.get_tally(name='flux_extremidade_debug').mean.ravel()[0]
                metrics['flux_ext_debug_n_std'] = sp.get_tally(name='flux_extremidade_debug').std_dev.ravel()[0]
            except Exception as e:
                logger.warning(f"Erro ao extrair fluxo bruto: {e}")

            # Malhas principais
            for name, key_mean, key_std in [
                ('mesh_lateral', 'flux_mesh_lat_n', 'flux_mesh_lat_n_std'),
                ('mesh_extremidade', 'flux_mesh_ext_n', 'flux_mesh_ext_n_std'),
            ]:
                try:
                    tally = sp.get_tally(name=name)
                    metrics[key_mean] = tally.mean.ravel().mean()
                    metrics[key_std] = tally.std_dev.ravel().mean()
                except Exception:
                    pass

            # Malha diagnóstica
            try:
                tally = sp.get_tally(name='mesh_diagnostico')
                metrics['flux_diag_n'] = tally.mean.ravel().mean()
                metrics['flux_diag_n_std'] = tally.std_dev.ravel().mean()
            except Exception:
                pass

        # Erros relativos
        rel_rad = (metrics['dose_radial_std_mSv_s'] / metrics['dose_radial_mSv_s'] * 100) if metrics['dose_radial_mSv_s'] != 0 else np.nan
        rel_ax = (metrics['dose_axial_std_mSv_s'] / metrics['dose_axial_mSv_s'] * 100) if metrics['dose_axial_mSv_s'] != 0 else np.nan
        rel_ml = (metrics['dose_mesh_lateral_std_mSv_s'] / metrics['dose_mesh_lateral_mSv_s'] * 100) if metrics['dose_mesh_lateral_mSv_s'] != 0 else np.nan
        rel_me = (metrics['dose_mesh_extremidade_std_mSv_s'] / metrics['dose_mesh_extremidade_mSv_s'] * 100) if metrics['dose_mesh_extremidade_mSv_s'] != 0 else np.nan

        peso, volume = compute_weight_volume(thicknesses, materials_idx)

        row = list(thicknesses) + list(materials_idx) + [
            metrics['dose_radial_mSv_s'], metrics['dose_radial_std_mSv_s'], rel_rad,
            metrics['dose_axial_mSv_s'], metrics['dose_axial_std_mSv_s'], rel_ax,
            metrics['dose_mesh_lateral_mSv_s'], metrics['dose_mesh_lateral_std_mSv_s'], rel_ml,
            metrics['dose_mesh_extremidade_mSv_s'], metrics['dose_mesh_extremidade_std_mSv_s'], rel_me,
            peso, volume,
            metrics['flux_core_n'], metrics['flux_core_n_std'],
            metrics['flux_core_p'], metrics['flux_core_p_std'],
            metrics['flux_test_400_n'], metrics['flux_test_400_n_std'],
            metrics['flux_test_400_p'], metrics['flux_test_400_p_std'],
            metrics['flux_test_500_n'], metrics['flux_test_500_n_std'],
            metrics['flux_test_500_p'], metrics['flux_test_500_p_std'],
            metrics['flux_lat_debug_n'], metrics['flux_lat_debug_n_std'],
            metrics['flux_ext_debug_n'], metrics['flux_ext_debug_n_std'],
            metrics['flux_mesh_lat_n'], metrics['flux_mesh_lat_n_std'],
            metrics['flux_mesh_ext_n'], metrics['flux_mesh_ext_n_std'],
            metrics['flux_diag_n'], metrics['flux_diag_n_std'],
            metrics['k_eff'], metrics['k_eff_std'],
        ]

        # Salva parcial
        df_partial = pd.DataFrame([row], columns=COLUMNS)
        if os.path.exists(RESULT_CSV):
            df_existing = pd.read_csv(RESULT_CSV)
            df_combined = pd.concat([df_existing, df_partial], ignore_index=True)
        else:
            df_combined = df_partial
        df_combined.to_csv(RESULT_CSV, index=False)

        with open(PROGRESS_FILE, 'a') as f:
            f.write(f"{config_id}\n")

        print_summary(config_id, metrics, rel_rad, rel_ax)
        results.append(row)

    if results:
        # Cada configuração é gravada imediatamente acima. Em uma retomada,
        # ``results`` contém somente os casos desta sessão; regravá-lo aqui
        # apagaria do CSV os casos concluídos antes de uma interrupção.
        # Sempre recarregamos o consolidado persistido para o resumo final.
        df_final = pd.read_csv(RESULT_CSV)
        logger.info(f"✅ Processamento concluído! Resultados salvos em {RESULT_CSV}")
        print("\n" + "="*100, flush=True)
        print("TABELA RESUMO FINAL (TODAS AS CONFIGURAÇÕES PROCESSADAS)", flush=True)
        print("="*100, flush=True)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.float_format', '{:.4e}'.format)
        print(df_final.to_string(index=False), flush=True)
        print("="*100, flush=True)
    else:
        logger.info("⚠️ Nenhuma configuração válida processada.")

if __name__ == "__main__":
    main()
