use crate::{
    data_type::DataType,
    distributed::GroupId,
    error::{Error, Result},
    graph::capture,
    nn::{
        Activation, Layer, Linear, ModelState, QuantizedWeight, StateKey,
        layers::linear::joined_forward,
    },
    tensor::Tensor,
};

// A feed-forward layer: `down(activation(up(x)))`.
#[derive(Debug, Clone)]
pub struct Mlp {
    up: Linear,
    down: Linear,
    activation: Activation,
}

impl Mlp {
    #[must_use]
    pub const fn new(up: Linear, down: Linear, activation: Activation) -> Self {
        Self {
            up,
            down,
            activation,
        }
    }
}

impl Layer for Mlp {
    fn forward(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        input
            .apply(&self.up, state)?
            .apply(&self.activation, state)?
            .apply(&self.down, state)
    }
}

// A gated feed-forward layer: `down(activation(gate(x)) * up(x))`.
#[derive(Debug, Clone)]
pub struct GatedMlp {
    gate: Linear,
    up: Linear,
    down: Linear,
    activation: Activation,
}

impl GatedMlp {
    // Stores the three projections and the gate's activation.
    #[must_use]
    pub const fn new(gate: Linear, up: Linear, down: Linear, activation: Activation) -> Self {
        Self {
            gate,
            up,
            down,
            activation,
        }
    }

    #[must_use]
    pub const fn siblings(&self) -> [&Linear; 2] {
        [&self.gate, &self.up]
    }

    #[must_use]
    pub fn into_partial(self) -> Self {
        Self {
            down: self.down.into_partial(),
            ..self
        }
    }
}

impl Layer for GatedMlp {
    fn forward(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        let [gate, up] = if let Some(joined) = joined_forward(&self.siblings(), input, state)? {
            joined
        } else {
            [
                input.apply(&self.gate, state)?,
                input.apply(&self.up, state)?,
            ]
        };
        // SiLU's gate and the product run as one kernel.
        let gated = if matches!(self.activation, Activation::Silu) {
            up.swiglu(&gate)?
        } else {
            gate.apply(&self.activation, state)?.mul(&up)?
        };
        gated.apply(&self.down, state)
    }
}

// How a mixture-of-experts layer chooses experts for a token.
#[derive(Debug, Clone)]
pub enum MoeRouting {
    Grouped {
        bias: StateKey,
        groups: i64,
        kept_groups: i64,
        top_k: i64,
        scale: f64,
    },
    Softmax {
        top_k: i64,
        scale: f64,
    },
}

// The state a mixture-of-experts layer reads.
#[derive(Debug, Clone)]
pub struct MoeLayers {
    // The router's weight `[E, H]`.
    pub router: StateKey,
    // Every expert's gate and up projections, `[E, 2I, H]`, gate first, and down projection, `[E, H, I]`, unless the state's expert cache holds them under the name of `gate_up`'s first part.
    pub gate_up: ExpertWeight,
    pub down: ExpertWeight,
    // What every token also passes through, scaled by the sigmoid of `shared_gate`, `[H]` to one, if given.
    pub shared: GatedMlp,
    pub shared_gate: Option<Box<Linear>>,
}

#[derive(Debug, Clone)]
pub enum ExpertWeight {
    Dense(StateKey),
    Quantized(Box<QuantizedWeight>),
}

impl ExpertWeight {
    #[must_use]
    pub fn keys(&self) -> Vec<&StateKey> {
        match self {
            Self::Dense(weight) => vec![weight],
            Self::Quantized(weight) => weight.keys(),
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Dense(weight) => weight.name(),
            Self::Quantized(weight) => weight.values.name(),
        }
    }

    fn tensor(&self, state: &ModelState, data_type: DataType) -> Result<Tensor> {
        match self {
            Self::Dense(weight) => Ok(state.tensor(weight)?.clone()),
            Self::Quantized(weight) => weight.tensor(state, data_type),
        }
    }

    fn banked(&self, parts: &[Tensor], data_type: DataType) -> Result<Tensor> {
        match (self, parts) {
            (Self::Dense(_), [weight]) => Ok(weight.clone()),
            (Self::Quantized(weight), [values, scale, zero_point @ ..]) => {
                QuantizedWeight::dequantized(
                    values,
                    scale,
                    zero_point.first(),
                    weight.packed,
                    data_type,
                )
            }
            _ => Err(Error::missing_input("an expert weight's stored parts")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPart {
    pub group: GroupId,
    pub start: i64,
    pub length: i64,
}

impl ExpertPart {
    fn local(self, experts: &Tensor) -> Result<Tensor> {
        // An expert another rank holds maps to one past this part's last, which sorts after every group of `moe`, so it gives that expert's routes no rows.
        let device = experts.device();
        let data_type = experts.data_type();
        let zero = capture::scalar(device, 0_i64)?.cast(data_type)?;
        let length = capture::scalar(device, self.length)?.cast(data_type)?;
        let local = experts.sub_scalar(self.start)?;
        let inside = local
            .greater_equal(&zero)?
            .logical_and(&local.less(&length)?)?;
        Tensor::where_select(&inside, &local, &length)
    }
}

// A mixture-of-experts layer over `[T, H]` tokens, whose experts' gates are SiLU.
// Each token goes through the experts a router chooses for it, weighted, and through a shared expert.
// Split over ranks, each rank runs every token through its part of the experts and of the shared expert, and one all-reduce sums them.
#[derive(Debug, Clone)]
pub struct MixtureOfExperts {
    layers: MoeLayers,
    routing: MoeRouting,
    part: Option<ExpertPart>,
}

impl MixtureOfExperts {
    #[must_use]
    pub const fn new(layers: MoeLayers, routing: MoeRouting) -> Self {
        Self {
            layers,
            routing,
            part: None,
        }
    }

    #[must_use]
    pub const fn with_part(mut self, part: ExpertPart) -> Self {
        self.part = Some(part);
        self
    }
}

impl Layer for MixtureOfExperts {
    fn forward(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        let MoeLayers {
            router,
            gate_up,
            down,
            shared,
            shared_gate,
        } = &self.layers;
        let router = state.tensor(router)?.transpose(0, 1)?;
        let (experts, weights) = match &self.routing {
            // DeepSeek's routing runs in `F32` whatever the model's type, as the references do.
            MoeRouting::Grouped {
                bias,
                groups,
                kept_groups,
                top_k,
                scale,
            } => input
                .cast(DataType::F32)?
                .matmul(&router.cast(DataType::F32)?)?
                .grouped_topk_routing(state.tensor(bias)?, *groups, *kept_groups, *top_k, *scale)?,
            MoeRouting::Softmax { top_k, scale } => {
                let (experts, weights) = input.matmul(&router)?.softmax_topk_routing(*top_k)?;
                let weights = if *scale == 1.0 {
                    weights
                } else {
                    weights.mul_scalar(*scale)?
                };
                (experts, weights.cast(input.data_type())?)
            }
        };
        let experts = match self.part {
            Some(part) => part.local(&experts)?,
            None => experts,
        };
        let mut shared_output = input.apply(shared, state)?;
        if let Some(gate) = shared_gate {
            shared_output = shared_output.mul(&input.apply(gate.as_ref(), state)?.sigmoid()?)?;
        }

        let data_type = input.data_type();
        let routed = match state
            .expert_cache()
            .filter(|cache| cache.has_layer(gate_up.name()))
        {
            Some(cache) => cache.run(gate_up.name(), &experts, |slots, banks| {
                let (gate_up_parts, down_parts) = banks
                    .split_at_checked(gate_up.keys().len())
                    .ok_or_else(|| Error::missing_input("an expert cache's banks"))?;
                input.moe(
                    slots,
                    &weights,
                    &gate_up.banked(gate_up_parts, data_type)?,
                    &down.banked(down_parts, data_type)?,
                )
            })?,
            None => input.moe(
                &experts,
                &weights,
                &gate_up.tensor(state, data_type)?,
                &down.tensor(state, data_type)?,
            )?,
        };
        let output = routed.add(&shared_output)?;
        match self.part {
            Some(part) => output.all_reduce(part.group),
            None => Ok(output),
        }
    }
}

// The feed-forward layer of a decoder whose layers differ, dense in some and MoE in others.
#[derive(Debug, Clone)]
pub enum DecoderFeedForward {
    Dense(GatedMlp),
    Moe(MixtureOfExperts),
}

impl Layer for DecoderFeedForward {
    fn forward(&self, input: &Tensor, state: &ModelState) -> Result<Tensor> {
        match self {
            Self::Dense(layer) => layer.forward(input, state),
            Self::Moe(layer) => layer.forward(input, state),
        }
    }
}
