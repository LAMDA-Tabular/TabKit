import math

import numpy as np
import torch

from .estimator import TabDPTEstimator


class TabDPTClassifier(TabDPTEstimator):
    mode = "cls"

    @torch.inference_mode()
    def predict_proba(
        self,
        X: np.ndarray,
        temperature: float = 1.,
        context_size: int | None = None,
        batch_size: int | None = None,
        return_logits: bool = False,
        seed: int | None = None,
        class_perm: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict classification output without ensembling, returning class probabilities

        Args:
            X: Input inference instances, `n_instances` x `n_features`	.
            temperature: Temperature scaling applied before softmax, can be used to calibrate probability outputs.
            context_size: Maximum number of train points in the context. Uses all points if `None`, which can lead to
                GPU OOMs. Otherwise reduces context size based on `context_reduction` setting.
            batch_size: Number of inference points to use in each batch. If `None`, defaults to 4096 on CPU and 128k on
                GPU. Can be increased for faster inference, or decreased to prevent OOMs.
            return_logits: If `True`, returns logits without temperature scaling or softmax.
            seed: Seed used for permuting feature/class order during ensembling. If `n_ensembles` is 1, then feature
                permutation will only be done if this is set to a non-`None` value.
            class_perm: An optional permutation of classes to apply before prediction, mainly for ensembling.

        Returns:
            A class probability array of size `n_instances` x `n_classes`.
        """
        prep = self._preprocess(X, context_size=context_size, seed=seed, class_perm=class_perm)
        X_ctx, y_ctx, X_query = prep.X_ctx, prep.y_ctx, prep.X_query

        if context_size is None:
            context_size = np.inf
        if batch_size is None:
            batch_size = self._default_batch_size()

        pred_list = []
        for b in range(math.ceil(len(X) / batch_size)):
            start = b * batch_size
            end = min(len(X), (b + 1) * batch_size)

            if self._uses_stacked_context(context_size):
                X_query_batch = X_query[:, start:end]
                X_ctx_batch = X_ctx
                y_ctx_batch = y_ctx
            else:
                X_query_batch = X_query[start:end]
                X_ctx_batch = X_ctx[prep.indices_nni[start:end]]
                y_ctx_batch = y_ctx[prep.indices_nni[start:end]]

            if self.num_classes <= self.max_num_classes:
                pred = self._forward_network(
                    x_src=torch.cat([X_ctx_batch, X_query_batch], dim=1),
                    y_src=y_ctx_batch,
                    is_cls=True
                )
                pred = torch.nn.functional.log_softmax(pred[..., : self.num_classes].float(), dim=-1)
            else:
                pred = self._predict_large_cls(X_ctx_batch, X_query_batch, y_ctx_batch)

            if not return_logits:
                pred = pred[..., :self.num_classes] / temperature
                pred = torch.nn.functional.softmax(pred.float(), dim=-1)

            if self._uses_stacked_context(context_size):
                pred_list.append(pred.squeeze(1))
            else:
                if not return_logits:
                    # numerical stability - not sure if needed now, but from legacy code
                    pred /= pred.sum(axis=-1, keepdims=True)
                pred_list.append(pred.squeeze(0))

        pred_val = torch.cat(pred_list, dim=0).detach().cpu().float().numpy()

        # Ensure pred_val is always (n_samples, n_classes) even for a single sample.
        if pred_val.ndim == 1:
            pred_val = pred_val[None, :]  # (n_classes,) -> (1, n_classes)
        return pred_val
