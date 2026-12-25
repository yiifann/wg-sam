import numpy as np
import torch
import torch.nn as nn

from importlib import import_module
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
)

from utils.evaluation import calculate_auc
from models.basenet import BaseNet

from models.Helper.utils_SAM import (
    SAM_optimizer,
    disable_running_stats,
    enable_running_stats,
)

from models.WGSAM.utils import (
    compute_present_group_losses,
    fw_lmo_vertex,
    fw_online_update,
)


class WGSAM(BaseNet):
    """
    Online persistent Frank-Wolfe group weighting
    combined with SAM.

    The core algorithm is preserved:

    1. Use beta_t to calculate the SAM perturbation.
    2. Calculate perturbed-point group losses.
    3. Update beta_t to beta_{t+1}.
    4. Use beta_{t+1} for the second SAM gradient.
    """

    def __init__(self, opt, wandb):
        super(WGSAM, self).__init__(
            opt,
            wandb,
        )

        self.beta_reset_every = opt.get(
            "beta_reset_every",
            0,
        )

        # Default 2.0 preserves:
        # gamma_t = 2 / (fw_step + 2)
        #
        # It can later be changed to 10.0 for a
        # less aggressive initial FW update.
        self.fw_gamma_offset = opt.get(
            "fw_gamma_offset",
            2.0,
        )

        # False means scheduler.step() is called
        # once per epoch.
        self.scheduler_step_per_batch = opt.get(
            "scheduler_step_per_batch",
            False,
        )

        self.beta = torch.full(
            (self.sens_classes,),
            1.0 / self.sens_classes,
            device=self.device,
            dtype=torch.float32,
        )

        self.fw_step = 0

        self.criterion = nn.BCEWithLogitsLoss(
            reduction="none"
        )

        self.set_network(opt)
        self.set_optimizer(opt)

    # =========================================================
    # Network
    # =========================================================

    def set_network(self, opt):
        """Define the classification network."""

        if self.is_3d:
            mod = import_module(
                "models.basemodels_3d"
            )

            model_class = getattr(
                mod,
                self.backbone,
            )

            self.network = model_class(
                n_classes=self.output_dim,
                pretrained=self.pretrained,
            ).to(self.device)

        elif self.is_tabular:
            mod = import_module(
                "models.basemodels_mlp"
            )

            model_class = getattr(
                mod,
                self.backbone,
            )

            self.network = model_class(
                n_classes=self.output_dim,
                in_features=self.in_features,
                hidden_features=1024,
            ).to(self.device)

        else:
            mod = import_module(
                "models.basemodels"
            )

            model_class = getattr(
                mod,
                self.backbone,
            )

            self.network = model_class(
                n_classes=self.output_dim,
                pretrained=self.pretrained,
            ).to(self.device)

    # =========================================================
    # Optimizer
    # =========================================================

    def set_optimizer(self, opt):
        optimizer_setting = opt[
            "optimizer_setting"
        ]

        self.base_optimizer = (
            torch.optim.Adam
        )

        self.optimizer = SAM_optimizer(
            params=self.network.parameters(),
            base_optimizer=self.base_optimizer,
            rho=opt["rho"],
            adaptive=opt["adaptive"],
            lr=optimizer_setting["lr"],
            weight_decay=optimizer_setting[
                "weight_decay"
            ],
        )

        self.scheduler = CosineAnnealingLR(
            self.optimizer.base_optimizer,
            T_max=opt["T_max"],
        )

    # =========================================================
    # Loss
    # =========================================================

    def _criterion(
        self,
        output,
        target,
    ):
        return self.criterion(
            output,
            target,
        )

    @staticmethod
    def _group_id_to_int(group_id):
        if torch.is_tensor(group_id):
            return int(group_id.item())

        return int(group_id)

    @staticmethod
    def _assert_finite(
        tensor,
        name,
        batch_index,
    ):
        if not torch.isfinite(
            tensor
        ).all():
            raise RuntimeError(
                f"{name} contains NaN or Inf "
                f"at batch {batch_index}."
            )

    def _get_present_beta(
        self,
        beta,
        group_ids,
    ):
        """
        Extract and safely normalize beta for groups
        present in the current batch.

        Important case:

            beta = [0, 1]
            current batch contains only group 0

        The original implementation calculated 0/0.
        This implementation falls back to uniform
        weights over the present groups.
        """

        if len(group_ids) == 0:
            raise RuntimeError(
                "No sensitive groups were found "
                "in the current batch."
            )

        present_beta = torch.stack([
            beta[
                self._group_id_to_int(
                    group_id
                )
            ]
            for group_id in group_ids
        ])

        beta_sum = present_beta.sum()

        beta_is_finite = (
            torch.isfinite(
                present_beta
            ).all().item()
            and torch.isfinite(
                beta_sum
            ).item()
        )

        if (
            not beta_is_finite
            or beta_sum.item() <= 1e-12
        ):
            # If every present group has zero weight,
            # use equal weights over present groups.
            present_beta = torch.ones_like(
                present_beta
            )

            present_beta = (
                present_beta
                / present_beta.numel()
            )
        else:
            present_beta = (
                present_beta / beta_sum
            )

        return present_beta

    def _weighted_combined_loss(
        self,
        outputs,
        targets,
        sensitive_attr,
        beta,
    ):
        """
        Calculate the weighted mean group loss.

        Beta is safely renormalized over groups
        present in the current batch.
        """

        per_sample_loss = self._criterion(
            outputs,
            targets,
        ).reshape(-1)

        (
            group_ids,
            group_losses,
            group_counts,
        ) = compute_present_group_losses(
            per_sample_loss=per_sample_loss,
            sensitive_attr=sensitive_attr,
            sens_classes=self.sens_classes,
        )

        if len(group_ids) == 0:
            raise RuntimeError(
                "No valid sensitive group was found."
            )

        present_beta = self._get_present_beta(
            beta=beta,
            group_ids=group_ids,
        )

        combined_loss = torch.stack([
            weight * group_loss
            for weight, group_loss
            in zip(
                present_beta,
                group_losses,
            )
        ]).sum()

        return (
            combined_loss,
            group_ids,
            group_losses,
            group_counts,
        )

    # =========================================================
    # Checkpoint
    # =========================================================

    def state_dict(self):
        return {
            "model": (
                self.network.state_dict()
            ),
            "optimizer": (
                self.optimizer.state_dict()
            ),
            "scheduler": (
                self.scheduler.state_dict()
            ),
            "epoch": self.epoch,
            "beta": (
                self.beta
                .detach()
                .clone()
            ),
            "fw_step": self.fw_step,
        }

    # =========================================================
    # Training
    # =========================================================

    def _train(self, loader):
        """
        Train online-FW-weighted SAM for one epoch.
        """

        self.network.train()

        # If beta_reset_every is enabled, reset both
        # beta and fw_step instead of resetting only
        # fw_step.
        if (
            self.beta_reset_every
            and self.beta_reset_every > 0
            and self.epoch > 0
            and (
                self.epoch
                % self.beta_reset_every
                == 0
            )
        ):
            with torch.no_grad():
                self.beta.fill_(
                    1.0
                    / self.sens_classes
                )

            self.fw_step = 0

        total_loss = 0.0
        no_iter = 0
        skipped_fw_batches = 0

        # Accumulate sample-weighted group losses over this epoch.
        # These values are used for reporting only and do not affect training.
        epoch_group_loss_sums = [
            0.0
            for _ in range(self.sens_classes)
        ]
        epoch_group_counts = [
            0
            for _ in range(self.sens_classes)
        ]

        all_probabilities = []
        all_targets = []

        for i, (
            images,
            targets,
            sensitive_attr,
            index,
        ) in enumerate(loader):

            images = images.to(
                self.device
            )
            targets = targets.to(
                self.device
            )
            sensitive_attr = (
                sensitive_attr.to(
                    self.device
                )
            )

            self._assert_finite(
                images,
                "Input images",
                i,
            )

            self.optimizer.zero_grad()

            # =================================================
            # Step 1:
            # Calculate the SAM perturbation using beta_t
            # =================================================

            enable_running_stats(
                self.network
            )

            outputs, _ = self.network(
                images
            )

            self._assert_finite(
                outputs,
                "Clean outputs",
                i,
            )

            (
                combined_loss,
                group_ids,
                group_losses,
                group_counts,
            ) = self._weighted_combined_loss(
                outputs=outputs,
                targets=targets,
                sensitive_attr=sensitive_attr,
                beta=self.beta,
            )

            self._assert_finite(
                combined_loss,
                "Clean combined loss",
                i,
            )

            combined_loss.backward()

            self.optimizer.first_step(
                zero_grad=True
            )

            # =================================================
            # Step 2:
            # Calculate perturbed-point group losses
            # =================================================

            disable_running_stats(
                self.network
            )

            outputs_adv, _ = self.network(
                images
            )

            self._assert_finite(
                outputs_adv,
                "Perturbed outputs",
                i,
            )

            per_sample_loss_adv = (
                self._criterion(
                    outputs_adv,
                    targets,
                ).reshape(-1)
            )

            self._assert_finite(
                per_sample_loss_adv,
                "Perturbed per-sample loss",
                i,
            )

            (
                group_ids_adv,
                group_losses_adv,
                group_counts_adv,
            ) = compute_present_group_losses(
                per_sample_loss=(
                    per_sample_loss_adv
                ),
                sensitive_attr=(
                    sensitive_attr
                ),
                sens_classes=(
                    self.sens_classes
                ),
            )

            # Accumulate each group's perturbed-point loss across the epoch.
            # Weight each batch mean by its group sample count so that the
            # final value is the true per-sample epoch mean for that group.
            for (
                group_id,
                group_loss,
                group_count,
            ) in zip(
                group_ids_adv,
                group_losses_adv,
                group_counts_adv,
            ):
                group_id = self._group_id_to_int(
                    group_id
                )

                if torch.is_tensor(group_count):
                    count_value = int(
                        group_count.item()
                    )
                else:
                    count_value = int(
                        group_count
                    )

                epoch_group_loss_sums[group_id] += (
                    group_loss.detach().item()
                    * count_value
                )
                epoch_group_counts[group_id] += (
                    count_value
                )

            if len(group_ids_adv) == 0:
                raise RuntimeError(
                    "No sensitive group was found "
                    f"at batch {i}."
                )

            # =================================================
            # Step 3:
            # Frank-Wolfe beta update
            # =================================================

            if len(group_ids_adv) >= 2:
                vertex = fw_lmo_vertex(
                    num_groups=(
                        self.sens_classes
                    ),
                    present_group_ids=(
                        group_ids_adv
                    ),
                    present_losses=(
                        group_losses_adv
                    ),
                )

                gamma_t = 2.0 / (
                    self.fw_step
                    + self.fw_gamma_offset
                )

                gamma_t = min(
                    float(gamma_t),
                    1.0,
                )

                with torch.no_grad():
                    self.beta = (
                        fw_online_update(
                            beta=self.beta,
                            vertex=vertex,
                            gamma=gamma_t,
                        ).detach()
                    )

                    # Numerical safety
                    self.beta.clamp_(
                        min=0.0
                    )

                    beta_total = (
                        self.beta.sum()
                    )

                    if (
                        not torch.isfinite(
                            beta_total
                        ).item()
                        or beta_total.item()
                        <= 1e-12
                    ):
                        self.beta.fill_(
                            1.0
                            / self.sens_classes
                        )
                    else:
                        self.beta.div_(
                            beta_total
                        )

                self.fw_step += 1

            else:
                skipped_fw_batches += 1

            # =================================================
            # Step 4:
            # Second SAM gradient using beta_{t+1}
            # =================================================

            present_beta_adv = (
                self._get_present_beta(
                    beta=self.beta,
                    group_ids=(
                        group_ids_adv
                    ),
                )
            )

            combined_loss_adv = torch.stack([
                weight * group_loss
                for weight, group_loss
                in zip(
                    present_beta_adv,
                    group_losses_adv,
                )
            ]).sum()

            self._assert_finite(
                combined_loss_adv,
                "Perturbed combined loss",
                i,
            )

            combined_loss_adv.backward()

            self.optimizer.second_step(
                zero_grad=True
            )

            if self.scheduler_step_per_batch:
                self.scheduler.step()

            # =================================================
            # Metrics
            #
            # Use clean outputs instead of perturbed outputs.
            # =================================================

            probabilities = torch.sigmoid(
                outputs.detach()
            ).reshape(-1)

            self._assert_finite(
                probabilities,
                "Training probabilities",
                i,
            )

            all_probabilities.append(
                probabilities.cpu()
            )

            all_targets.append(
                targets
                .detach()
                .reshape(-1)
                .cpu()
            )

            total_loss += (
                combined_loss.item()
            )
            no_iter += 1

            if (
                self.log_freq
                and i % self.log_freq == 0
            ):
                log_dict = {
                    "Training loss": (
                        total_loss / no_iter
                    )
                }

                for group_id in range(
                    self.sens_classes
                ):
                    log_dict[
                        f"beta_{group_id}"
                    ] = self.beta[
                        group_id
                    ].item()

                self.log_wandb(
                    log_dict
                )

        # T_max is interpreted as number of epochs
        # when scheduler_step_per_batch=False.
        if (
            not self.scheduler_step_per_batch
            and no_iter > 0
        ):
            self.scheduler.step()

        average_loss = (
            total_loss
            / max(no_iter, 1)
        )

        # =====================================================
        # Calculate one AUC over the complete epoch
        # =====================================================

        if all_probabilities:
            probabilities_np = (
                torch.cat(
                    all_probabilities
                ).numpy()
            )

            targets_np = (
                torch.cat(
                    all_targets
                ).numpy()
            )

            if (
                np.unique(
                    targets_np
                ).size >= 2
                and np.isfinite(
                    probabilities_np
                ).all()
            ):
                epoch_auc = calculate_auc(
                    probabilities_np,
                    targets_np,
                )

                average_auc = (
                    100.0 * epoch_auc
                )
            else:
                average_auc = float("nan")
        else:
            average_auc = float("nan")

        print(
            f"Training epoch "
            f"{self.epoch}: "
            f"AUC:{average_auc}"
        )

        print(
            f"Training epoch "
            f"{self.epoch}: "
            f"weighted loss:"
            f"{average_loss}"
        )

        group_name_map = {
            0: "Male",
            1: "Female",
        }

        for group_id in range(
            self.sens_classes
        ):
            group_name = (
                group_name_map.get(
                    group_id,
                    f"Group {group_id}",
                )
            )

            if epoch_group_counts[group_id] > 0:
                epoch_group_loss = (
                    epoch_group_loss_sums[group_id]
                    / epoch_group_counts[group_id]
                )
            else:
                epoch_group_loss = float("nan")

            print(
                f"{group_name}: "
                f"loss={epoch_group_loss:.6f}, "
                f"beta="
                f"{self.beta[group_id].item():.6f}, "
                f"count="
                f"{epoch_group_counts[group_id]}"
            )

        reset_description = (
            self.beta_reset_every
            if self.beta_reset_every
            else "never"
        )

        print(
            f"fw_step: {self.fw_step} "
            f"(resets every "
            f"{reset_description} "
            f"epoch(s))"
        )

        print(
            "Batches skipped for beta update "
            "(fewer than 2 groups present):",
            skipped_fw_batches,
            "/",
            no_iter,
        )

        self.epoch += 1
