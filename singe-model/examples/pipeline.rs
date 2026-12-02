//! Runs any task's pipeline on JSON inputs and prints one JSON output per line, as `transformers.pipeline(task)(inputs, **parameters)` returns them.
//!
//! `--task ID --snapshot DIR` with the inputs as positional JSON values, or `--inputs JSON` for one value or an array; a positional value that is not JSON is read as a string.
//! A string naming an existing file or directory is replaced by its contents, as [`file_value`](singe_model::processor::base64::file_value) reads them, so images, clips, and frames are given as paths; chat messages take `{"role", "content"}` with text or `[{"type": "image", "image": PATH}, {"type": "text", "text": …}]`.
//! `--parameters JSON` sets the pipeline's parameters, `--type f32|f16|bf16` the weights' type, F32 by default, `--quantize fp8|int8|int4` what a dense checkpoint's decoder weights are rounded to, and `--cpu` runs on the host.
//! `--device cuda:0,cuda:1` splits a text generation model over the devices listed, each holding a share of its weights and cache, by its tensors or experts where it can and by layers otherwise, and `--split layers` by layers always.
//! `--experts host:SIZE` keeps a mixture of experts' routed experts in host memory behind a device cache of `SIZE`, such as `4GiB`, and `--experts file:SIZE` leaves them in the checkpoint's files, and prints the cache's hits, misses, and bytes copied to standard error after a text generation run.
//! For text generation, `--tune` compiles the decoder's steps with the records tuning measures, with the settings `support::Arguments::tuning` reads, saved to `--save-tune-records PATH`; `--tune-records PATH` reads records instead.
//! For example: `--task text-generation --snapshot DIR "The capital of France is" --parameters '{"max_new_tokens": 24}'`.

mod support;

use std::path::Path;

use anyhow::{Result, bail};
use bytesize::ByteSize;
use serde_json::Value;
use singe::DataType;
use singe_model::{
    Source,
    processor::base64::file_value,
    task::{self, AnyPipeline, Pipeline as _, Task, text::text_generation::TextGenerationPipeline},
};

use crate::support::Arguments;

fn main() -> Result<()> {
    // `SINGE_EMULATOR=gpu:N` splits the GPU into N virtual ones, which `--device` can list.
    singe_cuda_emulator::install_from_env()?;
    let arguments = Arguments::parse(&["tune", "tune-self-comparisons"])?;
    let task = Task::from_id(arguments.required("task")?)?;
    let data_type = arguments.data_type(DataType::F32)?;
    let inputs = match arguments.value("inputs") {
        Some(inputs) => serde_json::from_str(inputs)?,
        None => Value::Array(
            arguments
                .positional()
                .iter()
                .map(|input| {
                    serde_json::from_str(input).unwrap_or_else(|_| Value::String(input.clone()))
                })
                .collect(),
        ),
    };
    let parameters = arguments
        .value("parameters")
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or(Value::Null);
    let inputs = files(inputs)?;
    let source = Source::open(arguments.snapshot())?;
    let options = arguments.load_options(data_type)?;
    let tuning = arguments.tuning()?;
    let mut experts = None;
    let pipeline: Box<dyn AnyPipeline> = if task == Task::TextGeneration {
        let pipeline = TextGenerationPipeline::load(&source, options)?.with_tuning(tuning);
        experts = pipeline.expert_cache().cloned();
        Box::new(pipeline)
    } else if tuning.is_some() {
        bail!(
            "tuning a {} model, where tuning applies to the compiled steps of text generation",
            task.id()
        );
    } else {
        task::load(task, &source, options)?
    };
    match pipeline.run_json(&inputs, &parameters)? {
        Value::Array(outputs) if inputs.is_array() => {
            for output in outputs {
                println!("{output}");
            }
        }
        output => println!("{output}"),
    }

    if let Some(cache) = experts {
        let statistics = cache.get_statistics()?;
        eprintln!(
            "expert cache: {} slots, {} hits, {} misses, {} copied",
            statistics.slots,
            statistics.hits,
            statistics.misses,
            ByteSize::b(statistics.bytes_copied),
        );
    }
    Ok(())
}

/// Replaces each string naming an existing file or directory with its contents.
fn files(value: Value) -> Result<Value> {
    Ok(match value {
        Value::String(text) if Path::new(&text).exists() => file_value(Path::new(&text))?,
        Value::Array(items) => Value::Array(items.into_iter().map(files).collect::<Result<_>>()?),
        Value::Object(fields) => Value::Object(
            fields
                .into_iter()
                .map(|(key, value)| Ok((key, files(value)?)))
                .collect::<Result<_>>()?,
        ),
        other => other,
    })
}
