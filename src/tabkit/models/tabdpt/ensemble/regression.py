import math

import numpy as np
import torch

from ..._tabdpt_shared.ensemble import ensemble_regression
from ..._tabdpt_shared.utils import generate_random_permutation, pad_x
from .estimator import TabDPTEstimator


class TabDPTRegressor(TabDPTEstimator):
    mode = "reg"

    @torch.no_grad()
    def _predict(
        self, X: np.ndarray, context_size: int | None = 2048, seed: int | None = None,
        *, _neighbor_cache=None,
    ):
        train_x, train_y, test_x, query, _ = self._prepare_prediction(X, seed=seed)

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

                pred = self._forward_network(
                    x_src=torch.cat([X_train, X_test[:, start:end]], dim=1),
                    y_src=y_train.unsqueeze(-1),
                    task=self.mode,
                )
                pred_list.append(pred.squeeze(1))

            return torch.cat(pred_list).detach().cpu().float().numpy()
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
                pred = self._forward_network(
                    x_src=torch.cat([X_nni, X_eval], dim=1),
                    y_src=y_nni.unsqueeze(-1),
                    task=self.mode,
                )

                pred_list.append(pred.squeeze(dim=0))

            return torch.cat(pred_list).detach().cpu().float().numpy()

    def predict(
            self,
            X: np.ndarray,
            n_ensembles: int = 8,
            context_size: int | None = 2048,
            seed: int | None = None,
        ):
        return ensemble_regression(
            self, X, n_ensembles, seed, context_size=context_size, _neighbor_cache={}
        )
