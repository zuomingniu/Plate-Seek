"""Perspective distortion. Owner: Lexie (Yuxin Xie).   Proposal Sec. 3.2 / 5.3

Empty on purpose: write your methods here. Interface (same for every method):

    from alpr.registry import register

    @register("geometry.my_method")
    def my_method(image, aux, **params):
        # image: RGB uint8 plate crop (H, W, 3); return RGB uint8 (any size)
        # aux:   aux["source"] always; aux["corners"] (4x2 float32, TL TR BR BL,
        #        annotated) only if the config lists `oracle: [corners]`
        ...

Shared evaluation already in the pipeline: if a method writes
    aux["pred_corners"]  (4, 2) float32, TL TR BR BL, in INPUT image coordinates
    aux["failed"] = True when it finds no plate
results.csv gets corner_err (mean corner distance / plate diagonal) and failed,
and summary.csv reports their mean and the failure rate.

Your synthetic degradation goes in alpr/degrade.py (see DEGRADATIONS there);
it must update side["corners"] so the true corners follow the warp.
Your experiment configs: configs/geometry.yaml, configs/real_geometry.yaml.
"""
