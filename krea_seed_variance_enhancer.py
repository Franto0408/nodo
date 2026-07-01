import torch
import node_helpers
import logging

# Adapted from SeedVarianceEnhancer v2.2 (ChangeTheConstants), MIT No Attribution License.
# Retuned for Krea 2 Turbo (8-step distilled, guidance_scale=0.0, Qwen3-VL 4B text encoder
# with multi-layer feature aggregation).
#
# Changes vs. the Z-Image build:
#   * auto_strength_factor: noise scale self-calibrates to the measured embedding std, so it
#     works regardless of the encoder's embedding magnitude (Qwen3-VL 4B != Z-Image).
#   * Verbose diagnostics: prints real-token count, effective strength, fraction of values
#     actually noised, and the relative L2 perturbation of the real region. This is the key
#     to debugging "no variation" -- it shows whether noise is actually reaching the prompt.
#   * RNG isolation: global torch RNG state is saved and restored around noise generation,
#     so this node cannot disturb the sampler's own noise.
#   * Tolerant padding detection (near-zero rows, not only exact zeros) + null-std guard.
#   * Robustness fix: "noise on all steps" no longer KeyErrors when SVH_tag is absent.
VERSION = "k2-1.1.1 (base: SVE 2.2)"


class KreaSeedVarianceEnhancer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "randomize_percent": ("FLOAT", {"default": 50.0, "min": 1.0, "max": 100.0, "step": 1, "tooltip": "Percentage of embedding values that receive noise. Higher = more diversity, less prompt adherence."}),
                "auto_strength_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.05, "tooltip": "If > 0, noise scale = measured embedding std * factor (recommended for Krea 2 Turbo). Try 0.5 subtle / 1.0 balanced / 3+ strong. Set to 0 to use the manual 'strength' field instead."}),
                "strength": ("FLOAT", {"default": 20.0, "min": -0xFFFFFFFF, "max": 0xFFFFFFFF, "step": 0.00001, "tooltip": "Absolute noise scale. Only used when auto_strength_factor is 0."}),
                "noise_insert": (["noise on beginning steps", "noise on ending steps", "noise on all steps", "disabled"], {"tooltip": "Where the noisy embedding is used. 'beginning steps' perturbs the structure-deciding early steps, then restores the clean prompt. 'all steps' is strongest but worst for adherence/text."}),
                "steps_switchover_percent": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 99.0, "step": 1, "tooltip": "Where noisy/clean conditioning switch. Formula: (100/TOTAL_STEPS)*SWITCH_STEP. For 8-step Krea 2 Turbo: 25 ~ first 2 steps, 38 ~ first 3 steps."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "IMPORTANT: set this to 'randomize' or 'increment' to get DIFFERENT variations each run. If left 'fixed', every generation gets the SAME embedding noise and outputs stay similar."}),
                "mask_starts_at": (["beginning", "end"], {"tooltip": "Which end of the prompt is protected from noise."}),
                "mask_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 99.0, "step": 1, "tooltip": "Percentage of the prompt protected from noise. 'beginning'+'50' protects the first half."}),
                "log_to_console": ("BOOLEAN", {"default": False, "tooltip": f"Print diagnostics to the ComfyUI console (std, effective strength, real-token count, % values noised, L2 perturbation). Use this to debug weak/no variation. Version {VERSION}."})
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "randomize_conditioning"
    CATEGORY = "advanced/conditioning"

    # ---- padding / statistics helpers -------------------------------------------------

    def tensor_first_null_sequence(self, tensor, eps=1e-6):
        first_null = -1
        last_nonnull = -1
        null_sequences = [0] * tensor.size(1)
        if tensor.dim() == 3:
            for i in range(tensor.size(1)):
                sequence = tensor[:, i, ...]
                is_all_zero = torch.all(sequence.abs() < eps)
                null_sequences[i] = 0 if is_all_zero else 1
                if not is_all_zero:
                    last_nonnull = i
                if is_all_zero and first_null == -1:
                    first_null = i
        return (first_null, last_nonnull, null_sequences)

    def real_slice(self, tensor):
        # returns (slice_obj, real_token_count, has_padding)
        first_null, last_nonnull, _ = self.tensor_first_null_sequence(tensor)
        if last_nonnull != -1 and last_nonnull < tensor.size(1) - 1:
            return (slice(0, last_nonnull + 1), last_nonnull + 1, True)
        return (slice(0, tensor.size(1)), tensor.size(1), False)

    def real_region_std(self, tensor):
        sl, _, _ = self.real_slice(tensor)
        return torch.std(tensor[:, sl, :]).item()

    # ---- main -------------------------------------------------------------------------

    def randomize_conditioning(self, conditioning, randomize_percent, auto_strength_factor, strength,
                               noise_insert, steps_switchover_percent, seed, mask_starts_at, mask_percent, log_to_console):
        steps_switchover_percent = max(1, min(99, steps_switchover_percent)) / 100
        randomize_percent = max(1, min(100, randomize_percent)) / 100
        mask_percent = max(0, min(99, mask_percent)) / 100

        if len(conditioning) < 1 or len(conditioning[0]) < 2 or (len(conditioning) == 2 and len(conditioning[1]) < 2):
            if log_to_console:
                logging.warning("KreaSeedVarianceEnhancer received an empty conditioning. Passing it through unchanged.")
            return (conditioning,)
        if noise_insert == "disabled":
            if log_to_console:
                logging.warning("KreaSeedVarianceEnhancer is disabled (noise_insert=disabled). Passing conditioning through unchanged.")
            return (conditioning,)
        if auto_strength_factor <= 0 and strength == 0:
            if log_to_console:
                logging.warning("KreaSeedVarianceEnhancer is disabled (auto_strength_factor and strength are both 0).")
            return (conditioning,)
        if len(conditioning) > 2 and log_to_console:
            logging.warning("KreaSeedVarianceEnhancer will only use the first two embeddings from this conditioning.")

        # Select the embedding to work with.
        if len(conditioning) == 1:
            t = [conditioning[0][0], conditioning[0][1].copy()]
            t_other = [conditioning[0][0], conditioning[0][1].copy()]
        else:
            if noise_insert == "noise on beginning steps":
                t = [conditioning[0][0], conditioning[0][1].copy()]
                t_other = [conditioning[1][0], conditioning[1][1].copy()]
            elif noise_insert == "noise on ending steps":
                t = [conditioning[1][0], conditioning[1][1].copy()]
                t_other = [conditioning[0][0], conditioning[0][1].copy()]
            else:
                tag0 = conditioning[0][1].get("SVH_tag")
                tag1 = conditioning[1][1].get("SVH_tag")
                if tag0 != "noisy" and tag1 == "noisy":
                    t = [conditioning[1][0], conditioning[1][1].copy()]
                    t_other = [conditioning[1][0], conditioning[1][1].copy()]
                else:
                    t = [conditioning[0][0], conditioning[0][1].copy()]
                    t_other = [conditioning[0][0], conditioning[0][1].copy()]

        if not isinstance(t[0], torch.Tensor):
            if log_to_console:
                logging.warning("KreaSeedVarianceEnhancer received a conditioning with no Tensor. Passing it through untouched.")
            return (conditioning,)

        emb = t[0]
        sl, real_tokens, has_padding = self.real_slice(emb)
        measured_std = torch.std(emb[:, sl, :]).item()

        # Effective noise scale.
        reset_seed = True
        if auto_strength_factor > 0:
            effective_strength = measured_std * auto_strength_factor
        else:
            effective_strength = strength
            if int(effective_strength / 1000000000) == 1:
                effective_strength -= 1000000000
                reset_seed = False

        if measured_std < 1e-4 and log_to_console:
            logging.warning(f"KreaSeedVarianceEnhancer: measured embedding std is near zero ({measured_std:.6g}). "
                            f"Noise will be negligible. Check that a real prompt is connected, or switch to manual strength.")

        # Generate noise with an isolated RNG so the sampler's noise is never disturbed.
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            torch.manual_seed(seed)
            noise = torch.rand_like(emb) * 2 * effective_strength - effective_strength
            if reset_seed:
                torch.manual_seed(seed + 1)
            noise_mask = torch.bernoulli(torch.ones_like(emb) * randomize_percent).bool()
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

        first_null, last_nonnull, null_sequences = self.tensor_first_null_sequence(emb)

        if mask_percent > 0 or has_padding:
            seq_len = real_tokens
            if mask_starts_at == "end":
                mask_start = seq_len - int(seq_len * mask_percent)
                mask_end = emb.size(1)
            else:
                mask_start = 0
                mask_end = int(seq_len * mask_percent)

            prompt_mask = torch.arange(emb.size(1), device=emb.device).view(1, -1, 1).expand(emb.size(0), -1, emb.size(2))
            prompt_mask = (prompt_mask >= mask_start) & (prompt_mask < mask_end)

            if first_null > -1:
                null_mask_tensor = ~torch.tensor(null_sequences, device=emb.device, dtype=torch.bool)
                null_mask_tensor = null_mask_tensor.view(1, -1, 1).expand(emb.size(0), -1, emb.size(2))
                prompt_mask = prompt_mask | null_mask_tensor

            noise_mask = noise_mask & (~prompt_mask)

        modified_noise = noise * noise_mask
        noisy_tensor = emb + modified_noise

        if log_to_console:
            real = emb[:, sl, :]
            real_noise = modified_noise[:, sl, :]
            noised_frac = noise_mask[:, sl, :].float().mean().item()
            base_norm = real.norm().item()
            l2_pct = (real_noise.norm().item() / base_norm * 100.0) if base_norm > 0 else 0.0
            logging.info(f"[KreaSeedVarianceEnhancer {VERSION}]")
            logging.info(f"  shape={tuple(emb.shape)}  real_tokens={real_tokens}/{emb.size(1)}  padding_detected={has_padding}")
            logging.info(f"  embedding_std(real)={measured_std:.6f}  effective_strength={effective_strength:.6f}  "
                         f"(manual range {measured_std/10:.4f}-{measured_std*10:.4f})")
            logging.info(f"  values_noised(real)={noised_frac*100:.1f}%  L2_perturbation(real)={l2_pct:.2f}%  seed={seed}")
            if l2_pct < 1.0:
                logging.warning("  -> L2 perturbation < 1%. Noise is very weak: raise auto_strength_factor (e.g. 3-5).")
            else:
                logging.info("  -> If outputs still do not change, the noised conditioning may not reach the sampler "
                             "(check wiring), or this node's seed is not randomizing between runs.")

        noisy_embedding = [[noisy_tensor, t[1]]]
        other_embedding = [t_other]

        if noise_insert == "noise on beginning steps":
            new_conditioning = node_helpers.conditioning_set_values(noisy_embedding, {"start_percent": 0.0, "end_percent": steps_switchover_percent, "SVH_tag": "noisy"})
            new_conditioning += node_helpers.conditioning_set_values(other_embedding, {"start_percent": steps_switchover_percent, "end_percent": 1.0})
        elif noise_insert == "noise on ending steps":
            new_conditioning = node_helpers.conditioning_set_values(other_embedding, {"start_percent": 0.0, "end_percent": steps_switchover_percent})
            new_conditioning += node_helpers.conditioning_set_values(noisy_embedding, {"start_percent": steps_switchover_percent, "end_percent": 1.0, "SVH_tag": "noisy"})
        else:
            if "start_percent" in noisy_embedding[0][1]:
                del noisy_embedding[0][1]["start_percent"]
            if "end_percent" in noisy_embedding[0][1]:
                del noisy_embedding[0][1]["end_percent"]
            return (noisy_embedding,)

        return (new_conditioning,)


NODE_CLASS_MAPPINGS = {
    "KreaSeedVarianceEnhancer": KreaSeedVarianceEnhancer
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KreaSeedVarianceEnhancer": "Seed Variance Enhancer - Krea 2 Turbo"
}
