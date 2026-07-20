use crate::error::{KohakuError, Result};

/// Quantization scheme for vector compression
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationScheme {
    /// 32-bit float (no quantization)
    Float32,
    /// 8-bit signed integer
    Int8,
    /// 4-bit signed integer (packed 2 per byte)
    Int4,
}

impl QuantizationScheme {
    pub fn bits_per_element(&self) -> usize {
        match self {
            QuantizationScheme::Float32 => 32,
            QuantizationScheme::Int8 => 8,
            QuantizationScheme::Int4 => 4,
        }
    }

    pub fn bytes_for_elements(&self, count: usize) -> usize {
        match self {
            QuantizationScheme::Float32 => count * 4,
            QuantizationScheme::Int8 => count,
            QuantizationScheme::Int4 => (count + 1) / 2,
        }
    }
}

/// Quantized vector with precision tracking
#[derive(Clone, Debug)]
pub struct QuantizedVector {
    /// Quantized data
    data: Vec<u8>,
    /// Original element count
    element_count: usize,
    /// Scheme used
    scheme: QuantizationScheme,
    /// Scale factor for dequantization (original_max - original_min) / quantized_range
    scale: f32,
    /// Zero point for dequantization
    #[allow(dead_code)]
    zero_point: i32,
    /// Expected accuracy loss vs BF16 reference (tracked for precision)
    expected_error: f32,
}

impl QuantizedVector {
    /// Create quantized vector from float data
    pub fn quantize(data: &[f32], scheme: QuantizationScheme) -> Result<Self> {
        if data.is_empty() {
            return Err(KohakuError::InvalidInput(
                "Cannot quantize empty data".to_string(),
            ));
        }

        // Check for NaN/Inf
        for &val in data.iter() {
            if !val.is_finite() {
                return Err(KohakuError::NumericalError(format!(
                    "Found non-finite value: {}",
                    val
                )));
            }
        }

        let element_count = data.len();
        let (quantized_data, scale, zero_point) = match scheme {
            QuantizationScheme::Float32 => {
                let data: Vec<u8> = data
                    .iter()
                    .flat_map(|f| f.to_le_bytes().to_vec())
                    .collect();
                (data, 1.0, 0)
            }
            QuantizationScheme::Int8 => Self::quantize_int8(data)?,
            QuantizationScheme::Int4 => Self::quantize_int4(data)?,
        };

        let expected_error = Self::calculate_expected_error(scheme);

        Ok(QuantizedVector {
            data: quantized_data,
            element_count,
            scheme,
            scale,
            zero_point,
            expected_error,
        })
    }

    /// Quantize to INT8
    fn quantize_int8(data: &[f32]) -> Result<(Vec<u8>, f32, i32)> {
        let min_val = data
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max_val = data
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);

        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 255.0 } else { 1.0 };
        let zero_point = -((min_val / scale).round() as i32);

        let quantized: Vec<u8> = data
            .iter()
            .map(|&v| {
                let q = ((v - min_val) / scale).round() as i32;
                (q.clamp(0, 255)) as u8
            })
            .collect();

        Ok((quantized, scale, zero_point))
    }

    /// Quantize to INT4
    fn quantize_int4(data: &[f32]) -> Result<(Vec<u8>, f32, i32)> {
        let min_val = data
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max_val = data
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);

        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 15.0 } else { 1.0 };
        let zero_point = -((min_val / scale).round() as i32);

        let mut quantized = Vec::with_capacity((data.len() + 1) / 2);
        for chunk in data.chunks(2) {
            let q0 = (((chunk[0] - min_val) / scale).round() as i32).clamp(0, 15) as u8;
            let q1 = if chunk.len() > 1 {
                (((chunk[1] - min_val) / scale).round() as i32).clamp(0, 15) as u8
            } else {
                0
            };
            quantized.push((q0 << 4) | q1);
        }

        Ok((quantized, scale, zero_point))
    }

    /// Dequantize back to float32
    pub fn dequantize(&self) -> Result<Vec<f32>> {
        match self.scheme {
            QuantizationScheme::Float32 => {
                let mut result = Vec::with_capacity(self.element_count);
                for chunk in self.data.chunks(4) {
                    if chunk.len() == 4 {
                        let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
                        result.push(f32::from_le_bytes(bytes));
                    }
                }
                Ok(result)
            }
            QuantizationScheme::Int8 => {
                let min_val = -(self.zero_point as f32) * self.scale;
                let result: Vec<f32> = self
                    .data
                    .iter()
                    .map(|&q| q as f32 * self.scale + min_val)
                    .collect();
                Ok(result)
            }
            QuantizationScheme::Int4 => {
                let min_val = -(self.zero_point as f32) * self.scale;
                let mut result = Vec::with_capacity(self.element_count);
                for &byte in &self.data {
                    let q0 = (byte >> 4) as f32;
                    let q1 = (byte & 0x0F) as f32;
                    result.push(q0 * self.scale + min_val);
                    if result.len() < self.element_count {
                        result.push(q1 * self.scale + min_val);
                    }
                }
                Ok(result)
            }
        }
    }

    /// Calculate expected error vs float32 reference
    fn calculate_expected_error(scheme: QuantizationScheme) -> f32 {
        match scheme {
            QuantizationScheme::Float32 => 0.0,
            QuantizationScheme::Int8 => 0.5 / 255.0,  // half of min unit
            QuantizationScheme::Int4 => 0.5 / 15.0,   // half of min unit
        }
    }

    /// Get memory footprint in bytes
    pub fn memory_bytes(&self) -> usize {
        self.data.len()
    }

    /// Get expected accuracy loss
    pub fn expected_error(&self) -> f32 {
        self.expected_error
    }

    /// Get scheme
    pub fn scheme(&self) -> QuantizationScheme {
        self.scheme
    }

    /// Get element count
    pub fn element_count(&self) -> usize {
        self.element_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantization_int8() {
        let data = vec![0.0, 0.5, 1.0, -0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        assert_eq!(qv.element_count(), 4);
        assert_eq!(qv.scheme(), QuantizationScheme::Int8);
        assert!(qv.memory_bytes() > 0);
    }

    #[test]
    fn test_quantization_int4() {
        let data = vec![0.0, 0.5, 1.0, -0.5];
        let qv = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();
        assert_eq!(qv.element_count(), 4);
        assert_eq!(qv.scheme(), QuantizationScheme::Int4);
    }

    #[test]
    fn test_dequantization_roundtrip() {
        let original = vec![-1.0, 0.0, 1.0];
        let qv = QuantizedVector::quantize(&original, QuantizationScheme::Int8).unwrap();
        let recovered = qv.dequantize().unwrap();
        assert_eq!(recovered.len(), original.len());
        for (o, r) in original.iter().zip(&recovered) {
            // With INT8 quantization, max error is range/255 ≈ 0.008 per unit
            assert!((o - r).abs() < 0.15);
        }
    }

    #[test]
    fn test_nan_detection() {
        let data = vec![0.0, f32::NAN, 1.0];
        let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
        assert!(result.is_err());
    }

    #[test]
    fn test_inf_detection() {
        let data = vec![0.0, f32::INFINITY, 1.0];
        let result = QuantizedVector::quantize(&data, QuantizationScheme::Int8);
        assert!(result.is_err());
    }

    #[test]
    fn test_expected_error_tracking() {
        let data = vec![0.0, 0.5, 1.0];
        let qv_int8 = QuantizedVector::quantize(&data, QuantizationScheme::Int8).unwrap();
        let qv_int4 = QuantizedVector::quantize(&data, QuantizationScheme::Int4).unwrap();

        // INT4 should have larger expected error
        assert!(qv_int4.expected_error() > qv_int8.expected_error());
    }

    #[test]
    fn test_scheme_bytes_calculation() {
        assert_eq!(QuantizationScheme::Float32.bytes_for_elements(10), 40);
        assert_eq!(QuantizationScheme::Int8.bytes_for_elements(10), 10);
        assert_eq!(QuantizationScheme::Int4.bytes_for_elements(10), 5);
    }
}
