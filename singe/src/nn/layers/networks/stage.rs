use crate::{
    data_type::DataType,
    distributed::GroupId,
    error::{Error, Result},
    nn::{DecodeStep, Linear},
    shape::Shape,
    tensor::Tensor,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageLink {
    pub group: GroupId,
    pub peer: usize,
    pub width: i64,
    pub data_type: DataType,
}

impl StageLink {
    pub fn receive(self, step: &DecodeStep) -> Result<Tensor> {
        let tokens = step.tokens();
        let &[rows] = tokens.shape().dimensions() else {
            return Err(Error::invalid_argument(
                "a decode step's tokens of other than one axis",
            ));
        };
        let shape = Shape::create([rows, self.width])?;
        Tensor::receive(
            self.group,
            self.peer,
            tokens.device(),
            self.data_type,
            shape,
        )
    }

    pub fn send(self, hidden: &Tensor) -> Result<()> {
        hidden.cast(self.data_type)?.send(self.group, self.peer)
    }
}

#[derive(Debug)]
pub enum StageInput<E> {
    Embedded(E),
    Received(StageLink),
}

impl<E> StageInput<E> {
    pub fn embedded(&self) -> Result<&E> {
        match self {
            Self::Embedded(embedding) => Ok(embedding),
            Self::Received(_) => Err(Error::unsupported_operation(
                "embedding tokens on a pipeline stage after the first",
            )),
        }
    }
}

#[derive(Debug)]
pub enum StageOutput<H> {
    Head(H),
    Sent(StageLink),
}

impl<H> StageOutput<H> {
    pub fn head(&self) -> Result<&H> {
        match self {
            Self::Head(head) => Ok(head),
            Self::Sent(_) => Err(Error::unsupported_operation(
                "the output head of a pipeline stage before the last",
            )),
        }
    }
}

#[derive(Debug)]
pub struct LogitHead<N> {
    pub norm: N,
    pub head: Linear,
}
