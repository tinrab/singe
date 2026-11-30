use serde::Serialize;

/// A mesh with a color for each vertex, in [0, 1] and linear.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[i64; 3]>,
    pub colors: Vec<[f32; 3]>,
}
