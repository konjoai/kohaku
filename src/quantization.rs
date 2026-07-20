use crate::hypervector::{KohakuError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationScheme {
    Int8,
    Int4,
    Float32,
}

#[derive(Debug, Clone)]
pub struct QuantizedVector {
    data: Vec<u8>,
    scheme: QuantizationScheme,
    element_count: usize,
    scale: f32,
    offset: f32,
}

impl QuantizedVector {
    pub fn quantize(data: &[f32], scheme: QuantizationScheme) -> Result<Self> {
        if data.is_empty() {
            return Err(KohakuError::OperationFailed(
                "Cannot quantize empty data".to_string(),
            ));
        }

        for &val in data {
            if val.is_nan() {
                return Err(KohakuError::OperationFailed(
                    "Cannot quantize data containing NaN values".to_string(),
                ));
            }
            if val.is_infinite() {
                return Err(KohakuError::OperationFailed(
                    "Cannot quantize data containing infinite values".to_string(),
                ));
            }
        }

        let min_val = data
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max_val = data
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);

        let scale = if (max_val - min_val).abs() < 1e-6 {
            1.0
        } else {
            (max_val - min_val) / 255.0
        };

        let quantized_data = match scheme {
            QuantizationScheme::Int8 => data
                .iter()
                .map(|&x| {
                    let scaled = ((x - min_val) / scale.max(1e-6)) as u8;
                    scaled
                })
                .collect(),
            QuantizationScheme::Int4 => {
                let mut result = Vec::new();
                for chunk in data.chunks(2) {
                    let val1 = (((chunk[0] - min_val) / scale.max(1e-6)) as u8) >> 4;
                    let val2 = if chunk.len() > 1 {
                        (((chunk[1] - min_val) / scale.max(1e-6)) as u8) >> 4
                    } else {
                        0
                    };
                    result.push((val1 << 4) | val2);
                }
                result
            }
            QuantizationScheme::Float32 => {
                return Ok(QuantizedVector {
                    data: Vec::new(),
                    scheme,
                    element_count: data.len(),
                    scale: 1.0,
                    offset: 0.0,
                });
            }
        };

        Ok(QuantizedVector {
            data: quantized_data,
            scheme,
            element_count: data.len(),
            scale,
            offset: min_val,
        })
    }

    pub fn dequantize(&self) -> Result<Vec<f32>> {
        match self.scheme {
            QuantizationScheme::Float32 => {
                Ok((0..self.element_count)
                    .map(|i| i as f32)
                    .collect())
            }
            QuantizationScheme::Int8 => {
                Ok(self
                    .data
                    .iter()
                    .map(|&x| self.offset + x as f32 * self.scale)
                    .collect())
            }
            QuantizationScheme::Int4 => {
                let mut result = Vec::new();
                for &byte in &self.data {
                    let val1 = (byte >> 4) as f32;
                    let val2 = (byte & 0x0F) as f32;

                    result.push(self.offset + val1 * self.scale);
                    if result.len() < self.element_count {
                        result.push(self.offset + val2 * self.scale);
                    }
                }
                result.truncate(self.element_count);
                Ok(result)
            }
        }
    }

    pub fn element_count(&self) -> usize {
        self.element_count
    }
}
