import math

import numpy as np
import torch

from ..._tabdpt_shared.utils import generate_random_permutation, pad_x
from .estimator import TabDPTEstimator


class TabDPTClassifier(TabDPTEstimator):
    mode = "cls"

    def _predict_large_cls(self, X_train, X_test, y_train):
        num_digits = math.ceil(math.log(self.num_classes, self.max_num_classes))

        digit_preds = []
        for i in range(num_digits):
            y_train_digit = (y_train // (self.max_num_classes**i)) % self.max_num_classes
            pred = self._forward_network(
                x_src=torch.cat([X_train, X_test], dim=1),
                y_src=y_train_digit.unsqueeze(-1),
                task=self.mode,
            )
            digit_preds.append(pred.float())

        full_pred = torch.zeros((X_test.shape[0], X_test.shape[1], self.num_classes), device=X_train.device)
        for class_idx in range(self.num_classes):
            class_pred = torch.zeros_like(digit_preds[0][:, :, 0])
            for digit_idx, digit_pred in enumerate(digit_preds):
                digit_value = (class_idx // (self.max_num_classes**digit_idx)) % self.max_num_classes
                class_pred += digit_pred[:, :, digit_value]
            full_pred[:, :, class_idx] = class_pred.transpose(0, 1)

        return full_pred.transpose(0, 1)

    @torch.no_grad()
    def predict_proba(
        self,
        X: np.ndarray,
        temperature: float = 0.8,
        context_size: int | None = 2048,
        return_logits: bool = False,
        seed: int | None = None,
        class_perm: np.ndarray | None = None,
        *,
        _neighbor_cache=None,
    ):
        train_x, train_y, test_x, query, _ = self._prepare_prediction(X, class_perm=class_perm, seed=seed)

        if context_size is None:
            context_size = np.inf

        if seed is not None:
            feat_perm = generate_random_permutation(train_x.shape[1], seed)
            train_x = train_x[:, feat_perm]
            test_x = test_x[:, feat_perm]

        pred_list = []
        if context_size >= self.n_instances:
            X_train = pad_x(train_x[None, :, :], self.max_features).to(self.device)
            X_test = pad_x(test_x[None, :, :], self.max_features).to(self.device)
            y_train = train_y[None, :].float()

            for b in range(math.ceil(len(query) / self.inf_batch_size)):
                start = b * self.inf_batch_size
                end = min(len(query), (b + 1) * self.inf_batch_size)

                if self.num_classes <= self.max_num_classes:
                    pred = self._forward_network(
                        x_src=torch.cat([X_train, X_test[:, start:end]], dim=1),
                        y_src=y_train.unsqueeze(-1),
                        task=self.mode,
                    )
                else:
                    pred = self._predict_large_cls(X_train, X_test[:, start:end], y_train)

                if not return_logits:
                    pred = pred[..., :self.num_classes] / temperature
                    pred = torch.nn.functional.softmax(pred.float(), dim=-1)
                pred_list.append(pred.squeeze(1))
        else:
            for b in range(math.ceil(len(query) / self.inf_batch_size)):
                start = b * self.inf_batch_size
                end = min(len(query), (b + 1) * self.inf_batch_size)

                indices_nni = torch.from_numpy(self._query_neighbor_indices(
                    query, start, end, context_size, seed, _neighbor_cache
                ))
                X_nni = train_x[indices_nni]
                y_nni = train_y[indices_nni]

                X_nni, y_nni = (
                    pad_x(torch.Tensor(X_nni), self.max_features).to(self.device),
                    torch.Tensor(y_nni).to(self.device),
                )
                X_eval = test_x[start:end]
                X_eval = pad_x(X_eval.unsqueeze(1), self.max_features).to(self.device)

                if self.num_classes <= self.max_num_classes:
                    pred = self._forward_network(
                        x_src=torch.cat([X_nni, X_eval], dim=1),
                        y_src=y_nni.unsqueeze(-1),
                        task=self.mode,
                    )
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
