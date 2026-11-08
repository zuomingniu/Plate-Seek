"""ECE253 ALPR robustness study: shared framework.

Modules
-------
config    load YAML experiment configs (supports `extends:`)
data      manifest CSV <-> Sample objects, image I/O
degrade   controlled synthetic degradations (low light; blur and perspective: TODO owners)
registry  method registry; every preprocessing method is registered by name
methods/  the preprocessing methods, one file per artifact owner
ocr       fixed recognizer wrappers (never changed between methods)
metrics   exact match, CER, PSNR/SSIM
pipeline  experiment runner used by scripts/run_experiment.py
"""

__version__ = "0.1.0"
