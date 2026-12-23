"""Machine-specific paths, in one place.

Every script in this folder imports these instead of hard-coding locations.
Override with environment variables, or edit the defaults below.

PSICONNECT_ROOT  Project root. It must contain:
                   ds006110-1.2.1/   the PsiConnect BIDS dataset (OpenNeuro ds006110),
                                     including derivatives/tedana-0.0.12-GLM and
                                     derivatives/phenotype
                   hp008/sourcedata/atlases/   XCP-D atlas files (4S356Parcels, fsLR)
                 Results are written under <root>/results_phase_connectome/.
                 Default: the parent of this code/ folder.
ELAPY_PATH       Local clone of https://github.com/okumakito/elapy
NILEARN_DATA     nilearn data directory holding aal_SPM12/ (AAL-90 check only)
EXPORT_ROOT      Where a few scripts write an extra copy of their figures
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.environ.get("PSICONNECT_ROOT", os.path.dirname(_HERE))
ELAPY_PATH = os.environ.get("ELAPY_PATH", os.path.join(os.path.dirname(PROJECT_ROOT), "elapy"))
NILEARN_DATA = os.environ.get("NILEARN_DATA", os.path.expanduser("~/nilearn_data"))
EXPORT_ROOT = os.environ.get("EXPORT_ROOT", os.path.join(PROJECT_ROOT, "exported_figures"))
