use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum KohakuError {
    InvalidDimensions(String),
    DimensionMismatch(String),
    OperationFailed(String),
}

impl fmt::Display for KohakuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KohakuError::InvalidDimensions(msg) => write!(f, "Invalid dimension: {}", msg),
            KohakuError::DimensionMismatch(msg) => write!(f, "Dimension mismatch: {}", msg),
            KohakuError::OperationFailed(msg) => write!(f, "Operation failed: {}", msg),
        }
    }
}

impl std::error::Error for KohakuError {}

pub type Result<T> = std::result::Result<T, KohakuError>;

#[derive(Debug, Clone)]
pub struct Hypervector {
    data: Vec<u64>,
    dimensions: usize,
}

impl Hypervector {
    pub fn new(dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions < 64 || (dimensions % 64 != 0 && dimensions != 128) {
            return Err(KohakuError::InvalidDimensions(
                format!("Dimensions must be multiple of 64, got {}", dimensions),
            ));
        }

        let chunks = (dimensions + 63) / 64;
        Ok(Hypervector {
            data: vec![0; chunks],
            dimensions,
        })
    }

    pub fn from_bits(bits: Vec<u64>, dimensions: usize) -> Result<Self> {
        if dimensions == 0 || dimensions < 64 || (dimensions % 64 != 0 && dimensions != 128) {
            return Err(KohakuError::InvalidDimensions(
                format!("Dimensions must be multiple of 64, got {}", dimensions),
            ));
        }

        let required_chunks = (dimensions + 63) / 64;
        if bits.len() != required_chunks {
            return Err(KohakuError::InvalidDimensions(
                format!("Bit vector length mismatch"),
            ));
        }

        Ok(Hypervector {
            data: bits,
            dimensions,
        })
    }

    pub fn bind(&self, other: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot bind vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let bound_data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| a ^ b)
            .collect();

        Ok(Hypervector {
            data: bound_data,
            dimensions: self.dimensions,
        })
    }

    pub fn bundle(&self, other: &Hypervector) -> Result<Hypervector> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot bundle vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let bundled_data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| a | b)
            .collect();

        Ok(Hypervector {
            data: bundled_data,
            dimensions: self.dimensions,
        })
    }

    pub fn dot_product(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute dot product for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let overlap: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a & b).count_ones())
            .sum();

        Ok(overlap as f32 / self.dimensions as f32)
    }

    pub fn cosine_similarity(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute cosine similarity for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let dot = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a & b).count_ones() as f32)
            .sum::<f32>();

        let mag_a: f32 = self.data.iter().map(|x| x.count_ones() as f32).sum::<f32>().sqrt();
        let mag_b: f32 = other
            .data
            .iter()
            .map(|x| x.count_ones() as f32)
            .sum::<f32>()
            .sqrt();

        if mag_a == 0.0 || mag_b == 0.0 {
            return Ok(0.0);
        }

        Ok(dot / (mag_a * mag_b))
    }

    pub fn jaccard_similarity(&self, other: &Hypervector) -> Result<f32> {
        if self.dimensions != other.dimensions {
            return Err(KohakuError::DimensionMismatch(
                format!(
                    "Cannot compute Jaccard similarity for vectors with dimensions {} and {}",
                    self.dimensions, other.dimensions
                ),
            ));
        }

        let intersection: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a & b).count_ones())
            .sum();

        let union: u32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a | b).count_ones())
            .sum();

        if union == 0 {
            return Ok(1.0);
        }

        Ok(intersection as f32 / union as f32)
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }
}
