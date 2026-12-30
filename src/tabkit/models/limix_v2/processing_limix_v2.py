"""Distribution decoding for the second-generation LimiX common recipe."""

from .._numerical_support import EncodedNumericalSupport, prepare_family_support


class LimiXV2Support(EncodedNumericalSupport):
    def _restore_statistics(self, stats, *, tensor=False):
        # Keep the release's NumPy precision when undoing target normalization.
        values = stats.double() if tensor else stats.cpu().numpy()
        return values * self.scale + self.center


def prepare_support(head, x, y, categorical_columns):
    return prepare_family_support(head, x, y, categorical_columns, LimiXV2Support)
