from ...estimator import NativeTabEstimator


class LatticeModel(NativeTabEstimator):
    model_name = "Lattice"
    supports_distribution = True
    extra = "lattice"
    size = "default"
    context_keys = ("use_amp", "use_fa3")
    config_keys = ("lattice_views",)

    def __init__(self, **options):
        super().__init__(**options)
        if self.options.get("lattice_views"):
            context = self.options.get("context_options", {})
            recipe = self.options.get("recipe", context.get("recipe", "official"))
            if recipe != "official" or self.options.get("preprocessing") is not None:
                raise ValueError("lattice_views requires the native Lattice preprocessing pipeline")


class LatticeTinyModel(LatticeModel):
    model_name = "Lattice-tiny"
    size = "tiny"
