Code and data

Python 3.10 or later.

    python -m pip install -r Code/requirements.txt
    python Code/run_selection.py --bank 0 --pool 16000 --samples 200
    python Code/prepare_chemistry.py
    python Code/reproduce_benchmark.py --stage all
    python Code/audit_replay.py
    python Code/strengthen_validation.py --stage calibration
    python Code/strengthen_validation.py --stage chemistry
    python Code/strengthen_validation.py --stage baselines
    python Code/revision_validation.py --stage strong
    python Code/revision_validation.py --stage cost
    python Code/revision_validation.py --stage process
    python Code/revision_validation.py --stage sensitivity
    python Code/revision_validation.py --stage chemistry
    python Code/external_validation.py

Results are written under Data.

Data/LaboratoryRecords contains the available cleaned workbook copies. Original
instrument exports were not supplied. Data/ExternalValidation contains the
Dead Run source data from HydroShare resource
be7a2940f47442229a151c151c281c08 (CC BY 4.0).
