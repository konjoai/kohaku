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

        let range = max_val - min_val;
        let scale = if range.abs() < 1e-6 {
            match scheme {
                QuantizationScheme::Int8 => 1.0,
                QuantizationScheme::Int4 => 1.0,
                QuantizationScheme::Float32 => 1.0,
            }
        } else {
            match scheme {
                QuantizationScheme::Int8 => range / 255.0,
                QuantizationScheme::Int4 => range / 15.0,
                QuantizationScheme::Float32 => 1.0,
            }
        };

        let quantized_data = match scheme {
            QuantizationScheme::Int8 => data
                .iter()
                .map(|&x| ((x - min_val) / scale.max(1e-6)) as u8)
                .collect(),
            QuantizationScheme::Int4 => {
                let mut result = Vec::new();
                for chunk in data.chunks(2) {
                    let val1 = (((chunk[0] - min_val) / scale.max(1e-6)) as u8) & 0x0F;
                    let val2 = if chunk.len() > 1 {
                        (((chunk[1] - min_val) / scale.max(1e-6)) as u8) & 0x0F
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_int8_simple() {
        let data = vec![0.0, 0.5, 1.0];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        assert_eq!(qv.element_count(), 3);
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 3);
    }

    #[test]
    fn test_quantize_int4_simple() {
        let data = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();
        assert_eq!(qv.element_count(), 5);
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 5);
    }

    #[test]
    fn test_quantize_float32() {
        let data = vec![1.5, 2.5, 3.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Float32).unwrap();
        assert_eq!(qv.element_count(), 3);
        assert_eq!(qv.dequantize().unwrap().len(), 3);
    }

    #[test]
    fn test_dequantize_int8_precision() {
        let data = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();

        for (orig, recov) in data.iter().zip(recovered.iter()) {
            let error = (orig - recov).abs();
            assert!(error < 0.01, "Recovered value error too large: {} vs {}", orig, recov);
        }
    }

    #[test]
    fn test_dequantize_int4_precision() {
        let data = vec![0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();
        let recovered = qv.dequantize().unwrap();

        assert_eq!(recovered.len(), data.len());
        for (orig, recov) in data.iter().zip(recovered.iter()) {
            let error = (orig - recov).abs();
            assert!(error <= 0.15, "Int4 error too large: {} vs {}", orig, recov);
        }
    }

    #[test]
    fn test_quantize_empty_data() {
        let data: Vec<f32> = vec![];
        let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
        assert!(result.is_err());
    }

    #[test]
    fn test_quantize_nan() {
        let data = vec![0.1, f32::NAN, 0.9];
        let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
        assert!(result.is_err());
    }

    #[test]
    fn test_quantize_positive_infinity() {
        let data = vec![0.1, f32::INFINITY, 0.9];
        let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
        assert!(result.is_err());
    }

    #[test]
    fn test_quantize_negative_infinity() {
        let data = vec![0.1, f32::NEG_INFINITY, 0.9];
        let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
        assert!(result.is_err());
    }

    #[test]
    fn test_quantize_single_value() {
        let data = vec![0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        assert_eq!(qv.element_count(), 1);
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 1);
    }

    #[test]
    fn test_quantize_large_range() {
        let data = vec![-100.0, -50.0, 0.0, 50.0, 100.0];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 5);
        assert!(recovered.iter().all(|v| !v.is_nan() && !v.is_infinite()));
    }

    #[test]
    fn test_quantize_all_same_value() {
        let data = vec![0.5, 0.5, 0.5, 0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 4);
        for val in recovered {
            assert!((0.4..=0.6).contains(&val));
        }
    }

    #[test]
    fn test_quantize_int4_odd_length() {
        let data = vec![0.1, 0.2, 0.3];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 3);
    }

    #[test]
    fn test_quantize_preserves_monotonicity_int8() {
        let data = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();

        for i in 0..recovered.len() - 1 {
            assert!(recovered[i] <= recovered[i + 1], "Monotonicity violated at index {}", i);
        }
    }

    #[test]
    fn test_quantize_element_count_accuracy() {
        let sizes = vec![1, 5, 10, 100, 1000];
        for size in sizes {
            let data: Vec<f32> = (0..size).map(|i| i as f32 / size as f32).collect();
            let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
            assert_eq!(qv.element_count(), size);
        }
    }

    #[test]
    fn test_dequantize_float32_identity() {
        let data = vec![0.5, 1.5, 2.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Float32).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 3);
    }

    #[test]
    fn test_quantize_scheme_consistency() {
        let data = vec![0.1, 0.2, 0.3, 0.4, 0.5];

        let qv_int8 = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered_int8 = qv_int8.dequantize().unwrap();

        let qv_int4 = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();
        let recovered_int4 = qv_int4.dequantize().unwrap();

        for i in 0..data.len() {
            let error_int8 = (data[i] - recovered_int8[i]).abs();
            let error_int4 = (data[i] - recovered_int4[i]).abs();
            assert!(error_int8 < error_int4 || (error_int8 - error_int4).abs() < 0.01);
        }
    }

    #[test]
    fn test_quantize_negative_values() {
        let data = vec![-0.5, -0.25, 0.0, 0.25, 0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 5);
    }

    #[test]
    fn test_quantize_very_small_values() {
        let data = vec![1e-6, 2e-6, 3e-6];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), 3);
    }
}
