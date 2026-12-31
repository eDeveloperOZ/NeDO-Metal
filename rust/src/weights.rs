//! Native safetensors checkpoint loader for the pretrained NeDO optimizer.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use safetensors::{Dtype, SafeTensors};

/// Exact 24 tensor names and shapes in `checkpoints/nedo.safetensors`.
pub const EXPECTED_TENSORS: &[(&str, &[usize])] = &[
    ("input_encoder.0.weight", &[96, 9]),
    ("input_encoder.0.bias", &[96]),
    ("input_encoder.2.weight", &[96, 96]),
    ("input_encoder.2.bias", &[96]),
    ("blocks.0.norm1.weight", &[96]),
    ("blocks.0.norm1.bias", &[96]),
    ("blocks.0.projection.weight", &[96, 96]),
    ("blocks.0.projection.bias", &[96]),
    ("blocks.0.norm2.weight", &[96]),
    ("blocks.0.norm2.bias", &[96]),
    ("blocks.0.mlp.0.weight", &[384, 96]),
    ("blocks.0.mlp.0.bias", &[384]),
    ("blocks.0.mlp.2.weight", &[96, 384]),
    ("blocks.0.mlp.2.bias", &[96]),
    ("output_norm.weight", &[96]),
    ("output_norm.bias", &[96]),
    ("direction_head.0.weight", &[96, 96]),
    ("direction_head.0.bias", &[96]),
    ("direction_head.2.weight", &[3, 96]),
    ("direction_head.2.bias", &[3]),
    ("scale_head.0.weight", &[96, 96]),
    ("scale_head.0.bias", &[96]),
    ("scale_head.2.weight", &[3, 96]),
    ("scale_head.2.bias", &[3]),
];

/// Validated FP32 checkpoint parameters for the 96-channel, single-block NeDO optimizer.
#[derive(Clone, Debug)]
pub struct CheckpointWeights {
    pub tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl CheckpointWeights {
    /// Load and validate all 24 FP32 tensors from `checkpoints/nedo.safetensors`.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read checkpoint {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("Failed to parse safetensors {}", path.display()))?;

        let actual_count = st.len();
        if actual_count != EXPECTED_TENSORS.len() {
            bail!(
                "Expected {} tensors in checkpoint, found {}",
                EXPECTED_TENSORS.len(),
                actual_count
            );
        }

        let mut tensors = HashMap::with_capacity(EXPECTED_TENSORS.len());
        for &(name, expected_shape) in EXPECTED_TENSORS {
            let view = st
                .tensor(name)
                .with_context(|| format!("Missing required tensor '{name}'"))?;
            if view.dtype() != Dtype::F32 {
                bail!(
                    "Tensor '{name}' has dtype {:?}, expected F32",
                    view.dtype()
                );
            }
            if view.shape() != expected_shape {
                bail!(
                    "Tensor '{name}' has shape {:?}, expected {:?}",
                    view.shape(),
                    expected_shape
                );
            }
            let raw = view.data();
            let expected_len: usize = expected_shape.iter().product();
            if raw.len() != expected_len * 4 {
                bail!(
                    "Tensor '{name}' byte length mismatch: got {} bytes, expected {}",
                    raw.len(),
                    expected_len * 4
                );
            }
            // Alignment-independent little-endian F32 decoding (never panics on unaligned tensor offsets).
            let values: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if values.iter().any(|v| !v.is_finite()) {
                bail!("Tensor '{name}' contains non-finite values");
            }
            tensors.insert(name.to_string(), (expected_shape.to_vec(), values));
        }

        Ok(Self { tensors })
    }

    pub fn get_f32(&self, name: &str) -> Result<&[f32]> {
        self.tensors
            .get(name)
            .map(|(_, v)| v.as_slice())
            .ok_or_else(|| anyhow!("Missing tensor '{name}'"))
    }

    pub fn get_f16(&self, name: &str) -> Result<Vec<f16>> {
        let src = self.get_f32(name)?;
        Ok(src.iter().map(|&v| f16::from_f32(v)).collect())
    }

    /// Return a 2D weight matrix `[out_dim, in_dim]` converted to FP16 and transposed to `[in_dim, out_dim]`
    /// row-major so GEMM computes `X[M, K] @ W_t[K, N]` directly.
    pub fn get_f16_transposed(&self, name: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f16>> {
        let src = self.get_f32(name)?;
        assert_eq!(src.len(), out_dim * in_dim);
        let mut dst = vec![f16::ZERO; in_dim * out_dim];
        for o in 0..out_dim {
            for k in 0..in_dim {
                dst[k * out_dim + o] = f16::from_f32(src[o * in_dim + k]);
            }
        }
        Ok(dst)
    }
}

/// Locate `checkpoints/nedo.safetensors` relative to current dir, parent dir, or repo root.
pub fn default_checkpoint_path() -> Result<std::path::PathBuf> {
    let candidates = [
        std::path::PathBuf::from("checkpoints/nedo.safetensors"),
        std::path::PathBuf::from("../checkpoints/nedo.safetensors"),
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../checkpoints/nedo.safetensors"),
    ];
    for p in &candidates {
        if p.is_file() {
            return Ok(p.clone());
        }
    }
    bail!(
        "Could not find checkpoints/nedo.safetensors (checked {:?})",
        candidates
    )
}
