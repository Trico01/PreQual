# PreQual: Shared Variables
# Leon Cai, Qi Yang, and Praitayini Kanakaraj
# MASI Lab
# Vanderbilt University

# Set Up

import os

# Define class to hold shared variables

class SharedVars():

    def __init__(self):

        # Define necessary directories

        supplemental_dir = '/SUPPLEMENTAL'
        app_dir = '/APPS'
        
        # Define FA atlas variables: one folder per atlas under /SUPPLEMENTAL/atlases (see set_atlas)

        self.ATLASES_DIR = os.path.join(supplemental_dir, 'atlases')

        # Define brain masking variables: BEAST (animal and human brain extraction, own venv) or FSL bet.
        # MASK_METHOD is set by the species preset (apply_species)

        self.BEAST_EXEC_FILE = os.path.join(app_dir, 'beast', 'venv', 'bin', 'beast')

        # Define Synb0-DisCo variables

        self.SYNB0_EXEC_FILE = os.path.join(app_dir, 'synb0', 'synb0.sh')

        # Define Synb0-DisCo variables

        self.GRADTENSOR_EXEC_FILE = os.path.join(app_dir, 'gradtensor', 'gradtensor.sh')

        # Define TARDIS FOV extension variables

        self.TARDIS_EXEC_FILE = os.path.join(app_dir, 'tardis', 'tardis.sh')
        self.TARDIS_QA_COLS = 4 # FA/T1 slice pairs per row on the TARDIS imputed-slice pages
        self.TARDIS_QA_ROWS = 6 # max rows per page; longer selections continue on further pages

        # Define topup variables: TOPUP_CNF_FILE is set by the species preset (apply_species). topup.cnf holds the
        # original human settings, topup_animal.cnf the squirrel monkey ones. Single entries can be overridden per
        # run with --extra_topup_args.

        self.TOPUP_CNF_FILES = {'human': os.path.join(supplemental_dir, 'topup.cnf'),
                                'animal': os.path.join(supplemental_dir, 'topup_animal.cnf')}

        # Define threading variable

        self.NUM_THREADS = 1 # Note: This value must be >= 1. Use 1 for spider on ACCRE. In MRTrix3, nthreads = 0 disables multithreading, so we use NUM_THREADS-1 for MRTrix3 commands

        # Define MD variables: ADC_WATER (mm^2/s, free water diffusivity) is set by the species preset (apply_species)

        # Define N4 bias field correction variable (--correct_bias on): BIAS_SPLINE_DIST, the B-spline mesh resolution
        # in mm passed to dwibiascorrect ants as -ants.b [N,3], is set by the species preset (None = MRtrix default)

        # Define visualization variables

        self.PAGESIZE = (10.5, 8)
        self.TITLE_FONTSIZE = 16
        self.LABEL_FONTSIZE = 12
        self.PDF_DPI = 600
        self.VIS_PERCENTILE_MAX = 99.9
        # GLYPH_FOV (mm, full and zoomed views of the tensor glyph page) is set by the species preset (apply_species)

        # Define species presets (--species). Each sets the defaults that depend on the species: the brain masking
        # method, the atlas, whether the human-trained Synb0-DisCo and TARDIS run, and the settings in millimetres or
        # tied to tissue properties. human = the original PreQual values. squirrel_monkey = prequal-a values derived
        # from a 0.667 mm isotropic in vivo squirrel monkey scan.
        # ATTENTION: the animal values are starting values; tune them here for your species, voxel size and protocol
        # (ADC_WATER must be lowered for ex vivo data). To add a species, copy the squirrel_monkey entry, and add its
        # atlas under /SUPPLEMENTAL/atlases. synb0, tardis, atlas and brain_mask are only defaults: the matching
        # command line options still override them.

        self.SPECIES_PRESETS = {
            'human': {
                'synb0': 'raw', 'tardis': 'on', 'atlas': 'jhu', 'brain_mask': 'bet',
                'topup_cnf': 'human',                 # warpres 20..4 mm, fwhm 8..0 mm
                'bias_spline_dist': None,             # MRtrix default (100 mm)
                'glyph_fov': (160, 80),
                'adc_water': 0.0030377,               # water at 37 C
                'tune_note': False,
            },
            'squirrel_monkey': {
                'synb0': 'off', 'tardis': 'off', 'atlas': 'validate29', 'brain_mask': 'beast',
                'topup_cnf': 'animal',                # warpres and fwhm of the human file / 3 (0.667 mm vs 2 mm voxels)
                'bias_spline_dist': 30,               # mm, smaller than the ~50 mm brain
                'glyph_fov': (60, 30),
                'adc_water': 0.0030377,               # water at 37 C, in vivo. Lower for ex vivo data
                'tune_note': True,
            },
        }
        self.DEFAULT_SPECIES = 'squirrel_monkey'
        self.apply_species(self.DEFAULT_SPECIES)

        # Define versioning and creation date

        self.VERSION = '2.0.0'
        self.CREATION_DATE = 'October 28, 2026'

        # prequal-a-v1: the same code run on the PreQual v1.0.8 image (Ubuntu 18.04, FSL 6.0.4, MRtrix3 3.0.3) with
        # BEAST added (Singularity.v1). That image sets PREQUAL_BASE=v1.0.8. Its Synb0-DisCo and gradient tensor
        # tools are the v1 versions, which this code does not call correctly, and it has no TARDIS, so those
        # stages are refused (run_dtiQA.py).

        self.LEGACY_BASE = os.environ.get('PREQUAL_BASE', '')
        if self.LEGACY_BASE != '':
            self.VERSION = '2.0.0 prequal-a on the PreQual {} image'.format(self.LEGACY_BASE)

    def apply_species(self, species):

        # Set the species-dependent defaults from SPECIES_PRESETS and return the preset (synb0, tardis, atlas and
        # brain_mask are returned for run_dtiQA to use when the matching option is not given)

        if species not in self.SPECIES_PRESETS:
            return None
        preset = self.SPECIES_PRESETS[species]
        self.SPECIES = species
        self.TOPUP_CNF_FILE = self.TOPUP_CNF_FILES[preset['topup_cnf']]
        self.BIAS_SPLINE_DIST = preset['bias_spline_dist']
        self.GLYPH_FOV = tuple(preset['glyph_fov'])
        self.ADC_WATER = preset['adc_water']
        self.MASK_METHOD = preset['brain_mask']
        self.set_atlas(preset['atlas'])
        return preset

    def species_tune_note(self):

        # PDF/log note for presets whose values are starting values, '' otherwise

        preset = self.SPECIES_PRESETS[self.SPECIES]
        if not preset['tune_note']:
            return ''
        return ('The {} preset (--species) set the species-dependent defaults: topup warp resolution and smoothing ({}), N4 spline distance ({} mm, used with --correct_bias on), tensor glyph page field of view ({} mm) and free water diffusivity ({} mm2/s). '
                'These are starting values derived from a 0.667 mm isotropic in vivo squirrel monkey scan and should be tuned for your species, voxel size and protocol (lower the free water diffusivity for ex vivo data). '
                'See "Animal-specific settings to check" in the user guide.').format(
                    self.SPECIES, os.path.basename(self.TOPUP_CNF_FILE), self.BIAS_SPLINE_DIST, ', '.join(['{:g}'.format(v) for v in self.GLYPH_FOV]), self.ADC_WATER)

    def set_atlas(self, atlas_name):

        # Point the atlas variables at /SUPPLEMENTAL/atlases/<atlas_name>. Files are checked when they are used
        # (check_atlas), so that selecting an atlas never fails before the arguments are parsed.

        import json

        atlas_dir = os.path.join(self.ATLASES_DIR, atlas_name)
        self.ATLAS_NAME = atlas_name
        self.ATLAS_DIR = atlas_dir
        self.STANDARD_FA_FILE = os.path.join(atlas_dir, 'template_fa.nii.gz')
        self.STANDARD_T2_FILE = os.path.join(atlas_dir, 'template_b0.nii.gz') # b0 / T2-weighted template for --atlas_reg_type b0
        self.ATLAS_FILE = os.path.join(atlas_dir, 'labels.nii.gz')
        self.ROI_NAMES_FILE = os.path.join(atlas_dir, 'labels.txt') # "<label value> <name>" per line
        self.ATLAS_MASK_FILE = os.path.join(atlas_dir, 'template_mask.nii.gz') # optional, for the axis check in stats.orientation_check

        atlas_info = {}
        atlas_json_file = os.path.join(atlas_dir, 'atlas.json')
        if os.path.exists(atlas_json_file):
            with open(atlas_json_file, 'r') as f:
                atlas_info = json.load(f)
        self.ATLAS_DESCRIPTION = atlas_info.get('description', '{} atlas'.format(atlas_name))
        self.ATLAS_CENTER_LABELS = [int(v) for v in atlas_info.get('center_labels', [])] # labels that center the glyph page
        self.ATLAS_CITATIONS = list(atlas_info.get('citations', []))

    def check_atlas(self, reg_type='FA'):

        # Return the list of atlas files that are required for this run and missing

        required = [self.STANDARD_FA_FILE if reg_type == 'FA' else self.STANDARD_T2_FILE, self.ATLAS_FILE, self.ROI_NAMES_FILE]
        return [f for f in required if not os.path.exists(f)]

# Define instance of SharedVars class that will be accessible to (and editable by) other modules

SHARED_VARS = SharedVars()
