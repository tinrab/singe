//! Writes a loaded model for one task in a form that runs without Singe: [`cuda`] as CUDA C++ programs, and [`onnx`] as an ONNX file.

#[cfg(feature = "cuda_13_4")]
pub mod cuda;
#[cfg(feature = "onnx")]
pub mod onnx;
#[cfg(feature = "onnx")]
pub mod rewrite;

#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
use singe::shape::spatial::{Spatial2d, Spatial2dI64};
#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
use singe::{DataType, Tensor};

#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
use crate::{
    error::{Error, Result},
    processor::image::{ImagePreprocessor, Resize},
};

#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
#[derive(Debug)]
struct Compared {
    line: String,
    matched: bool,
}

// Floating outputs match within a share of their largest value, 16-bit ones also by each row's cosine, as the verifications compare features, and integer outputs, such as the tokens a step chose, only exactly.
#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
fn compare(label: &str, want: &Tensor, have: &Tensor) -> Result<Compared> {
    let data_type = want.data_type();
    if !data_type.is_float() {
        let want = want.cast(DataType::I64)?.to_vec::<i64>()?;
        let have = have.cast(DataType::I64)?.to_vec::<i64>()?;
        let differing = want
            .iter()
            .zip(&have)
            .filter(|(want, have)| want != have)
            .count();
        return Ok(Compared {
            line: format!("{label}: {differing} of {} values differ", want.len()),
            matched: want.len() == have.len() && differing == 0,
        });
    }

    let width = match want.shape().dimensions().last() {
        Some(&width) if width > 1 => usize::try_from(width).unwrap_or(1),
        _ => want.shape().element_count().max(1),
    };
    let want = want.cast(DataType::F32)?.to_vec::<f32>()?;
    let have = have.cast(DataType::F32)?.to_vec::<f32>()?;
    let scale = want
        .iter()
        .fold(0.0_f32, |scale, value| scale.max(value.abs()));
    let difference = want
        .iter()
        .zip(&have)
        .fold(0.0_f32, |largest, (want, have)| {
            let difference = (want - have).abs();
            if difference.is_nan() {
                f32::INFINITY
            } else {
                largest.max(difference)
            }
        });
    let line = format!("{label}: largest difference {difference:.3e}, values up to {scale:.3e}");
    let lengths_match = want.len() == have.len();
    let within = |share: f32| lengths_match && difference <= share * scale.max(1.0);
    if data_type == DataType::F32 {
        return Ok(Compared {
            line,
            matched: within(1e-2),
        });
    }

    // Rounding to 16 bits compounds through a deep model, so a few values can drift past that share while every row keeps its direction.
    let cosines = want
        .chunks(width)
        .zip(have.chunks(width))
        .map(|(want, have)| cosine(want, have))
        .collect::<Vec<_>>();
    let mean = cosines.iter().sum::<f64>() / cosines.len().max(1) as f64;
    let lowest = cosines.iter().copied().fold(1.0_f64, f64::min);
    Ok(Compared {
        line: format!("{line}, rows' mean cosine {mean:.6}, lowest {lowest:.6}"),
        matched: within(5e-2)
            || (lengths_match && difference.is_finite() && mean >= 0.999 && lowest >= 0.99),
    })
}

#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
fn cosine(want: &[f32], have: &[f32]) -> f64 {
    let (mut product, mut want_norm, mut have_norm) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&want, &have) in want.iter().zip(have) {
        let (want, have) = (f64::from(want), f64::from(have));
        product += want * have;
        want_norm += want * want;
        have_norm += have * have;
    }

    if want_norm <= 0.0 || have_norm <= 0.0 {
        return if want_norm <= 0.0 && have_norm <= 0.0 {
            1.0
        } else {
            0.0
        };
    }

    product / (want_norm.sqrt() * have_norm.sqrt())
}

// Chosen tokens match where they agree, or where Singe's logits put the program's choice within its type's tolerance of Singe's, as rounding swaps near ties.
#[cfg(feature = "cuda_13_4")]
fn compare_choices(label: &str, want: &Tensor, have: &Tensor, logits: &Tensor) -> Result<Compared> {
    let tolerance = match logits.data_type() {
        DataType::F32 => 1e-2,
        _ => 5e-2,
    };
    let want = want.cast(DataType::I64)?.to_vec::<i64>()?;
    let have = have.cast(DataType::I64)?.to_vec::<i64>()?;
    let logits = logits.cast(DataType::F32)?.to_vec::<f32>()?;
    if want.len() != have.len() || want.is_empty() || logits.len() % want.len() != 0 {
        return Ok(Compared {
            line: format!(
                "{label}: {} chosen tokens, where Singe chose {}",
                have.len(),
                want.len()
            ),
            matched: false,
        });
    }

    let rows = logits.chunks(logits.len() / want.len());
    let mut differing = 0_usize;
    let mut near = 0_usize;
    for ((&want, &have), row) in want.iter().zip(&have).zip(rows) {
        if want == have {
            continue;
        }

        differing += 1;
        let logit = |token: i64| {
            usize::try_from(token)
                .ok()
                .and_then(|index| row.get(index))
                .copied()
        };
        let scale = row
            .iter()
            .fold(0.0_f32, |scale, value| scale.max(value.abs()));
        if let (Some(chosen), Some(other)) = (logit(want), logit(have))
            && chosen - other <= tolerance * scale.max(1.0)
        {
            near += 1;
        }
    }
    Ok(Compared {
        line: format!(
            "{label}: {differing} of {} values differ, {near} of them near ties in Singe's logits",
            want.len()
        ),
        matched: differing == near,
    })
}

#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
fn matched_lines(comparisons: Vec<Compared>) -> Result<Vec<String>> {
    let failures = comparisons
        .iter()
        .filter(|compared| !compared.matched)
        .map(|compared| compared.line.as_str())
        .collect::<Vec<_>>();
    if !failures.is_empty() {
        return Err(Error::invalid(format!(
            "outputs that differ from Singe's: {}",
            failures.join("; ")
        )));
    }
    Ok(comparisons
        .into_iter()
        .map(|compared| compared.line)
        .collect())
}

/// Returns the size an image processor gives every image, which an image encoder's program reads.
#[cfg(any(feature = "onnx", feature = "cuda_13_4"))]
fn image_size(processor: &ImagePreprocessor) -> Result<Spatial2dI64> {
    match (processor.crop, processor.resize) {
        (Some(crop), _) => Ok(crop),
        (None, Some(Resize::Exact { height, width })) => Ok(Spatial2d::new(height, width)),
        _ => Err(Error::unsupported(
            "exporting an image encoder whose processor keeps the aspect ratio",
        )),
    }
}
