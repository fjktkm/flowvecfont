from pathlib import Path
from typing import cast

import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from lightning.pytorch import LightningModule
from torch import Tensor
from torch.optim import AdamW

from flowvecfont.flow.cls.data import TEST_SPLITS
from flowvecfont.flow.cls.model import Flow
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
        num_fonts: int,
        num_characters: int,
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
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
            num_fonts=num_fonts,
            num_characters=num_characters,
        )
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=num_train_timesteps
        )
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
        self, sample: Tensor, timestep: Tensor, font_ids: Tensor, char_ids: Tensor
    ) -> Tensor:
        return self.model(sample, timestep, font_ids, char_ids)

    def _shared_step(
        self, batch: tuple[Tensor, Tensor, Tensor, Tensor], stage: str
    ) -> Tensor:
        types, coords, font_ids, char_ids = batch
        with torch.no_grad():
            mu, logvar = self.vae.encoder(types, coords)
            data = self.vae.sample_posterior(mu, logvar)

        noise = torch.randn_like(data)
        sigma = torch.rand(data.size(0), 1, 1, device=data.device)
        noisy_data = torch.lerp(data, noise, sigma.to(data.dtype))

        font_ids = font_ids.masked_fill(font_ids < 0, self.model.num_fonts)
        char_ids = char_ids.masked_fill(char_ids < 0, self.model.num_characters)

        predicted_velocity = self(
            noisy_data, sigma.flatten() * self.num_train_timesteps, font_ids, char_ids
        )
        loss = torch.nn.functional.mse_loss(predicted_velocity, noise - data)
        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            sync_dist=stage != "train",
            add_dataloader_idx=False,
        )
        return loss

    def on_train_batch_start(
        self,
        batch: tuple[Tensor, Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def on_test_batch_start(
        self,
        batch: tuple[Tensor, Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def training_step(
        self,
        batch: tuple[Tensor, Tensor, Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> Tensor:
        return self._shared_step(batch, "train")

    def test_step(
        self,
        batch: tuple[Tensor, Tensor, Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,
    ) -> dict[str, Tensor]:
        self._shared_step(batch, f"test/{TEST_SPLITS[dataloader_idx]}")
        types, coords, font_ids, char_ids = batch
        logits, predicted_coords = self.sample(font_ids, char_ids)
        return {
            "logits": logits,
            "predicted_coords": predicted_coords,
            "types": types,
            "coords": coords,
        }

    @torch.no_grad()
    def sample_latents(
        self,
        font_ids: Tensor,
        char_ids: Tensor,
        *,
        num_inference_steps: int = 32,
        guidance_scale: float = 3.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        parameter = next(self.model.parameters())
        device, dtype = parameter.device, parameter.dtype
        font_ids = font_ids.to(device=device, dtype=torch.long)
        char_ids = char_ids.to(device=device, dtype=torch.long)
        batch_size = font_ids.size(0)
        sample = torch.randn(
            batch_size,
            self.model.num_latent_tokens,
            self.model.latent_embedding.in_features,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        self.noise_scheduler.set_timesteps(num_inference_steps, device=device)

        if guidance_scale != 1:
            null_fonts = torch.full_like(font_ids, self.model.num_fonts)
            null_chars = torch.full_like(char_ids, self.model.num_characters)
            font_ids = torch.cat([null_fonts, font_ids])
            char_ids = torch.cat([null_chars, char_ids])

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
                    font_ids,
                    char_ids,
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
        font_ids: Tensor,
        char_ids: Tensor,
        *,
        num_inference_steps: int = 32,
        guidance_scale: float = 3.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        latent = self.sample_latents(
            font_ids,
            char_ids,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        return self.vae.decoder(latent)

    def configure_optimizers(self) -> AdamW:
        return AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.0, fused=True)
