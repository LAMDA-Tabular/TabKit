from ...estimator import NativeTabEstimator


class LatticeV11Model(NativeTabEstimator):
    model_name = "Lattice-1.1-Small"
    extra = "lattice"
    size = "small"


class LatticeV11TinyModel(LatticeV11Model):
    model_name = "Lattice-1.1-Tiny"
    size = "tiny"
