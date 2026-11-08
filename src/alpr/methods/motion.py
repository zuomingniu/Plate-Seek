"""Motion blur. Owner: Kyna (Hoi-Lam Hui).   Proposal Sec. 3.1 / 5.2

Empty on purpose: write your methods here. Interface (same for every method):

    from alpr.registry import register

    @register("motion.my_method")
    def my_method(image, aux, **params):
        # image: RGB uint8 plate crop (H, W, 3); return RGB uint8 (any size)
        # aux:   aux["source"] always; oracle side info (e.g. a true PSF your
        #        degradation put in side["psf"]) only if the config lists it
        #        under `oracle:`; write anything you want logged as aux["name"]
        #        (bool/int/float values become aux_<name> columns in results.csv)
        ...

Helpers you may use: alpr.degrade.srgb_to_linear / linear_to_srgb / to_float / to_uint8.
Your synthetic degradation goes in alpr/degrade.py (see DEGRADATIONS there).
Your experiment configs: configs/motion.yaml, configs/real_motion.yaml.
"""
