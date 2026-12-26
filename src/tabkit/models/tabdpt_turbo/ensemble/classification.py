import math

import numpy as np
import torch

from ..._tabdpt_shared.utils import generate_random_permutation, pad_x
from ..._tabdpt_shared.v2_table import TabDPTEstimator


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
    ):
        train_x, train_y, test_x, query, _ = self._prepare_prediction(X, class_perm=class_perm, seed=seed)

        if context_size is None:
            context_size = np.inf

        if batch_size is None:
            if self.device == "cpu":
                batch_size = 4096
            else:
                batch_size = 128*1024

        if seed is not None:
            feat_perm = generate_random_permutation(train_x.shape[1], seed)
            train_x = train_x[:, feat_perm]
            test_x = test_x[:, feat_perm]

        pred_list = []
        if self._uses_stacked_context(context_size):
            X_ctx, y_ctx = self._prepare_stacked_context(train_x, train_y, query, context_size, seed)
            X_test = pad_x(test_x[None, :, :], self.max_features).to(self.device)

            for b in range(math.ceil(len(query) / batch_size)):
                start = b * batch_size
                end = min(len(query), (b + 1) * batch_size)

                if self.num_classes <= self.max_num_classes:
                    pred = self._forward_network(
                        x_src=torch.cat([X_ctx, X_test[:, start:end]], dim=1),
                        y_src=y_ctx,
                        is_cls=True,
                    )
                    pred = torch.nn.functional.log_softmax(pred[..., : self.num_classes].float(), dim=-1)
                else:
                    pred = self._predict_large_cls(X_ctx, X_test[:, start:end], y_ctx)

                if not return_logits:
                    pred = pred[..., :self.num_classes] / temperature
                    pred = torch.nn.functional.softmax(pred.float(), dim=-1)
                pred_list.append(pred.squeeze(1))
        else:
            for b in range(math.ceil(len(query) / batch_size)):
                start = b * batch_size
                end = min(len(query), (b + 1) * batch_size)

                indices_nni = self._get_context_indices(
                    query[start:end], context_size=context_size, seed=seed
                )
                X_nni = train_x[torch.tensor(indices_nni)]
                y_nni = train_y[torch.tensor(indices_nni)]

                X_nni, y_nni = (
                    pad_x(torch.Tensor(X_nni), self.max_features).to(self.device),
                    torch.Tensor(y_nni).to(self.device),
                )
                X_eval = test_x[start:end]
                X_eval = pad_x(X_eval.unsqueeze(1), self.max_features).to(self.device)

                if self.num_classes <= self.max_num_classes:
                    pred = self._forward_network(
                        x_src=torch.cat([X_nni, X_eval], dim=1),
                        y_src=y_nni,
                        is_cls=True,
                    )
                    pred = torch.nn.functional.log_softmax(pred[..., : self.num_classes].float(), dim=-1)
                else:
                    pred = self._predict_large_cls(X_nni, X_eval, y_nni)

                pred = pred.float()
                if not return_logits:
                    pred = pred[..., :self.num_classes] / temperature
                    pred = torch.nn.functional.softmax(pred, dim=-1)
                    pred /= pred.sum(axis=-1, keepdims=True)  # numerical stability

                pred_list.append(pred.squeeze(dim=0))

        pred_val = torch.cat(pred_list, dim=0).detach().cpu().float().numpy()

        # Ensure pred_val is always (n_samples, n_classes) even for a single sample.
        if pred_val.ndim == 1:
            pred_val = pred_val[None, :]  # (n_classes,) -> (1, n_classes)
        return pred_val
