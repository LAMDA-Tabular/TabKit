"""Share fixed-support TabDPT row projections while retaining retrieval for large tables."""

from .._numerical_support import EncodedNumericalSupport


class TabDPTContext(EncodedNumericalSupport):
    @property
    def max_classes(self):
        return self.head.network.n_out

    def _member_forward(self, x, y, **cache):
        return self.head(x, y.to(x), **cache)

    def predict(self, x, **options):
        if self.classes is None and not self.head.supports_distribution:
            return self.predict_point(x)
        return super().predict(x, **options)
