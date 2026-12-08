from pathlib import Path
from typing import cast

import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from lightning.pytorch import LightningModule
from torch import Tensor
from torch.optim import AdamW

from flowvecfont.flow.ref.data import TEST_SPLITS
from flowvecfont.flow.ref.model import Flow
from flowvecfont.vae.lit_module import LitVAE
from flowvecfont.vae.model import VAE


class LitFlow(LightningModule):
    def __init__(
        self,
        *,
        vae_checkpoint: str | Path | dict[str, int] | None = None,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        num_references: int,
        lr: float = 1e-4,
        compile_model: bool = True,
        compile_mode: str = "max-autotune",
        num_train_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if vae_checkpoint is None:
            msg = "vae_checkpoint is required unless loading from a checkpoint"
            raise ValueError(msg)
        self.save_hyperparameters(ignore=["compile_model", "compile_mode"])
        if isinstance(vae_checkpoint, dict):
            self.vae = VAE(**vae_checkpoint)
        else:
            self.vae = LitVAE.load_from_checkpoint(
                vae_checkpoint, map_location="cpu", compile_model=False
            ).model
            config = self.vae.encoder.transformer.config
            self.save_hyperparameters(
                {
                    "vae_checkpoint": {
                        "d_model": self.vae.d_model,
                        "nhead": config.num_attention_heads,
                        "dim_feedforward": config.intermediate_size,
                        "num_layers": config.num_hidden_layers,
                        "max_len": self.vae.max_len,
                        "num_latent_tokens": self.vae.num_latent_tokens,
                        "latent_dim": self.vae.latent_dim,
                    },
                },
            )

        self.vae.requires_grad_(requires_grad=False)
        self.vae.eval()

        self.model = Flow(
            latent_dim=self.vae.latent_dim,
            num_latent_tokens=self.vae.num_latent_tokens,
            num_references=num_references,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
        )
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=num_train_timesteps
        )
        self.num_references = num_references
        self.lr = lr
        self.compile_model = compile_model
        self.num_train_timesteps = num_train_timesteps

        if self.compile_model:
            torch.compiler.config.force_cudagraph_gc = True
            self.vae.encoder.compile(fullgraph=True, mode=compile_mode)
            self.vae.decoder.compile(fullgraph=True, mode=compile_mode)
            self.model.compile(fullgraph=True, mode=compile_mode)

    def train(self, mode: bool = True) -> LitFlow:  # noqa: FBT001, FBT002
        super().train(mode)
        self.vae.eval()
        return self

    def forward(
        self,
        sample: Tensor,
        timestep: Tensor,
        style_refs: Tensor,
        char_refs: Tensor,
        *,
        drop_condition: Tensor | None = None,
    ) -> Tensor:
        return self.model(
            sample, timestep, style_refs, char_refs, drop_condition=drop_condition
        )

    def _shared_step(
        self, batch: tuple[Tensor, Tensor, Tensor], stage: str
    ) -> tuple[Tensor, Tensor, Tensor]:
        types, coords, drop_condition = batch
        with torch.no_grad():
            mu, logvar = self.vae.encoder(types.flatten(0, 1), coords.flatten(0, 1))
            mu = mu.unflatten(0, (types.size(0), 1 + 2 * self.num_references))
            logvar = logvar.unflatten(0, (types.size(0), 1 + 2 * self.num_references))
            data = self.vae.sample_posterior(mu[:, 0], logvar[:, 0])
            style_refs, char_refs = mu[:, 1:].split(self.num_references, dim=1)

        noise = torch.randn_like(data)
        sigma = torch.rand(data.size(0), 1, 1, device=data.device)
        noisy_data = torch.lerp(data, noise, sigma.to(data.dtype))

        predicted_velocity = self(
            noisy_data,
            sigma.flatten() * self.num_train_timesteps,
            style_refs,
            char_refs,
            drop_condition=drop_condition,
        )
        loss = torch.nn.functional.mse_loss(predicted_velocity, noise - data)
        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            sync_dist=stage != "train",
            add_dataloader_idx=False,
        )
        return loss, style_refs, char_refs

    def on_train_batch_start(
        self,
        batch: tuple[Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def on_test_batch_start(
        self,
        batch: tuple[Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def training_step(
        self,
        batch: tuple[Tensor, Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> Tensor:
        loss, _, _ = self._shared_step(batch, "train")
        return loss

    def test_step(
        self,
        batch: tuple[Tensor, Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,
    ) -> dict[str, Tensor]:
        _, style_refs, char_refs = self._shared_step(
            batch, f"test/{TEST_SPLITS[dataloader_idx]}"
        )
        types, coords, _ = batch
        latent = self.sample_latents(style_refs, char_refs)
        logits, predicted_coords = self.vae.decoder(latent)
        return {
            "logits": logits,
            "predicted_coords": predicted_coords,
            "types": types[:, 0],
            "coords": coords[:, 0],
        }

    @torch.no_grad()
    def sample_latents(
        self,
        style_refs: Tensor,
        char_refs: Tensor,
        *,
        num_inference_steps: int = 32,
        guidance_scale: float = 3.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        parameter = next(self.model.parameters())
        device, dtype = parameter.device, parameter.dtype
        style_refs = style_refs.to(device=device, dtype=dtype)
        char_refs = char_refs.to(device=device, dtype=dtype)
        batch_size = style_refs.size(0)
        sample = torch.randn(
            batch_size,
            self.model.num_latent_tokens,
            self.model.latent_embedding.in_features,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        self.noise_scheduler.set_timesteps(num_inference_steps, device=device)

        drop_condition = None
        if guidance_scale != 1:
            style_refs = torch.cat([style_refs, style_refs])
            char_refs = torch.cat([char_refs, char_refs])
            drop_condition = torch.cat(
                [
                    torch.ones(batch_size, device=device, dtype=torch.bool),
                    torch.zeros(batch_size, device=device, dtype=torch.bool),
                ]
            )
        was_training = self.model.training
        self.model.eval()
        try:
            for timestep in cast("Tensor", self.noise_scheduler.timesteps):
                model_input = (
                    torch.cat([sample, sample]) if guidance_scale != 1 else sample
                )
                velocity = self(
                    model_input,
                    timestep.expand(model_input.size(0)),
                    style_refs,
                    char_refs,
                    drop_condition=drop_condition,
                )
                if guidance_scale != 1:
                    unconditional, conditional = velocity.chunk(2)
                    velocity = unconditional + guidance_scale * (
                        conditional - unconditional
                    )
                sample = self.noise_scheduler.step(
                    velocity,
                    timestep,
                    sample,  # ty: ignore[invalid-argument-type]
                    return_dict=False,
                )[0]
        finally:
            self.model.train(was_training)
        return sample

    @torch.no_grad()
    def sample(
        self,
        style_ref_types: Tensor,
        style_ref_coords: Tensor,
        char_ref_types: Tensor,
        char_ref_coords: Tensor,
        *,
        num_inference_steps: int = 32,
        guidance_scale: float = 3.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        style_refs, _ = self.vae.encoder(
            style_ref_types.flatten(0, 1), style_ref_coords.flatten(0, 1)
        )
        style_refs = style_refs.unflatten(
            0, (style_ref_types.size(0), self.num_references)
        )
        char_refs, _ = self.vae.encoder(
            char_ref_types.flatten(0, 1), char_ref_coords.flatten(0, 1)
        )
        char_refs = char_refs.unflatten(
            0, (char_ref_types.size(0), self.num_references)
        )

        latent = self.sample_latents(
            style_refs,
            char_refs,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        return self.vae.decoder(latent)

    def configure_optimizers(self) -> AdamW:
        return AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.0, fused=True)
