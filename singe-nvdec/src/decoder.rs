//! The NVDEC bitstream parser and decoder, the pictures they display, and mapped picture surfaces.

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    ffi::c_void,
    fmt::{self, Debug, Formatter},
    mem,
    panic::{self, AssertUnwindSafe},
    ptr::{self, NonNull},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use singe_core::report_cleanup_failure;
use singe_cuda::{
    context::Context as CudaContext,
    memory::{DeviceMemory, MemoryCopyKind},
    stream::Stream,
    sys::driver,
};
use singe_nvdec_sys as sys;

use crate::{
    error::{Error, Result, try_ffi},
    types::{Codec, DecoderCaps, SequenceFormat, SurfaceFormat},
    utility::{checked_add, checked_mul, to_i16, to_i32, to_u32, to_usize},
};

const EXTRA_DECODE_SURFACES: u32 = 4;

const OUTPUT_SURFACES: u32 = 2;

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// A picture the parser displayed, ready for [`Decoder::map`].
///
/// Pictures arrive in display order from [`Decoder::take_displayed`].
/// A picture names a decode surface that later pictures reuse, so map it before more than four further pictures are displayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Picture {
    index: i32,
    generation: u64,
    timestamp: i64,
    is_progressive: bool,
    is_top_field_first: bool,
    repeat_first_field: i32,
}

impl Picture {
    /// Returns the timestamp of the packet the picture came from, as passed to [`Decoder::decode`].
    #[must_use]
    pub const fn timestamp(&self) -> i64 {
        self.timestamp
    }

    /// Returns whether the picture is a progressive frame rather than two interlaced fields.
    #[must_use]
    pub const fn is_progressive(&self) -> bool {
        self.is_progressive
    }

    /// Returns whether an interlaced picture shows its top field first.
    #[must_use]
    pub const fn is_top_field_first(&self) -> bool {
        self.is_top_field_first
    }
}

/// An NVDEC parser and decoder for one elementary stream.
///
/// The decoder takes a codec's bitstream, such as H.264 or HEVC in Annex B form, in packets of any size.
/// The parser reads the sequence header, creates a hardware decoder that fits it, and recreates it when a later header changes the format.
/// Decoded pictures come out in display order through [`take_displayed`](Self::take_displayed), and [`map`](Self::map) exposes each as a device surface.
///
/// A decoder retains its CUDA context and binds it for every call.
/// It is `Send` but not `Sync`.
/// [`decode`](Self::decode) takes `&mut self` and mapping borrows `&self`, so no packet is parsed while a picture is mapped.
pub struct Decoder {
    parser: sys::CUvideoparser,
    state: NonNull<State>,
}

// SAFETY: NVDEC's parser and decoder are not tied to the thread that created them.
// Every call binds the decoder's CUDA context first, the decoder is created with a context lock, and the state the parser's callbacks reach is only accessed through this owner.
unsafe impl Send for Decoder {}

struct State {
    decoder: RefCell<Option<VideoDecoder>>,
    lock: ContextLock,
    context: Arc<CudaContext>,
    format: Cell<Option<SequenceFormat>>,
    generation: Cell<u64>,
    displayed: RefCell<VecDeque<Picture>>,
    error: RefCell<Option<Error>>,
}

struct ContextLock {
    handle: sys::CUvideoctxlock,
    context: Arc<CudaContext>,
}

struct VideoDecoder {
    handle: sys::CUvideodecoder,
    context: Arc<CudaContext>,
}

impl Decoder {
    /// Creates a parser for a `codec` bitstream on the GPU of `context`.
    ///
    /// The hardware decoder is created later, when the parser reads the first sequence header.
    ///
    /// # Errors
    ///
    /// Returns an error if the context cannot be bound, or NVDEC cannot create the context lock or the parser.
    pub fn create(context: &Arc<CudaContext>, codec: Codec) -> Result<Self> {
        let lock = ContextLock::create(context)?;
        let state = NonNull::from(Box::leak(Box::new(State {
            decoder: RefCell::new(None),
            lock,
            context: Arc::clone(context),
            format: Cell::new(None),
            generation: Cell::new(0),
            displayed: RefCell::new(VecDeque::new()),
            error: RefCell::new(None),
        })));
        let mut parameters = sys::CUVIDPARSERPARAMS {
            CodecType: codec.into(),
            ulMaxNumDecodeSurfaces: 1,
            ulMaxDisplayDelay: 0,
            pUserData: state.as_ptr().cast::<c_void>(),
            pfnSequenceCallback: Some(on_sequence),
            pfnDecodePicture: Some(on_decode),
            pfnDisplayPicture: Some(on_display),
            ..Default::default()
        };
        let mut parser = ptr::null_mut();
        // SAFETY: `parameters` lives through the call, and its user data is the leaked state, which stays allocated until `drop` destroys the parser.
        let created = unsafe {
            try_ffi!(sys::cuvidCreateVideoParser(
                &raw mut parser,
                &raw mut parameters
            ))
        }
        .and_then(|()| {
            if parser.is_null() {
                Err(Error::NullHandle)
            } else {
                Ok(())
            }
        });
        if let Err(error) = created {
            // SAFETY: `Box::leak` allocated the state above, and no parser holds it.
            drop(unsafe { Box::from_raw(state.as_ptr()) });
            return Err(error);
        }

        Ok(Self { parser, state })
    }

    /// Returns the CUDA context the decoder runs in.
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.state().context
    }

    /// Returns the format of the current sequence, or `None` before the parser reads a sequence header.
    #[must_use]
    pub fn format(&self) -> Option<SequenceFormat> {
        self.state().format.get()
    }

    /// Parses `packet` and decodes the pictures it completes, which then wait in [`take_displayed`](Self::take_displayed).
    ///
    /// Each picture the packet starts carries `timestamp`.
    /// A packet can hold any part of the bitstream.
    /// One access unit per packet keeps the timestamps exact.
    /// The call blocks while NVDEC decodes.
    ///
    /// # Errors
    ///
    /// Returns an error if the context cannot be bound, the packet is longer than `u32::MAX` bytes, the stream's format is one this crate or the GPU does not decode, a parser callback panics, or NVDEC fails to parse or decode.
    pub fn decode(&mut self, packet: &[u8], timestamp: i64) -> Result<()> {
        self.parse(
            packet,
            timestamp,
            sys::CUvideopacketflags::CUVID_PKT_TIMESTAMP,
        )
    }

    /// Ends the stream, so the parser displays the pictures it still holds.
    ///
    /// # Errors
    ///
    /// Returns an error if the context cannot be bound, a parser callback panics, or NVDEC fails to decode the remaining pictures.
    pub fn finish(&mut self) -> Result<()> {
        self.parse(&[], 0, sys::CUvideopacketflags::CUVID_PKT_ENDOFSTREAM)
    }

    /// Removes and returns the pictures displayed since the last call, in display order.
    pub fn take_displayed(&mut self) -> Vec<Picture> {
        self.state().displayed.borrow_mut().drain(..).collect()
    }

    /// Maps `picture`'s surface for reading, with NVDEC's post-processing enqueued on `stream`.
    ///
    /// At most two pictures are mapped at a time.
    /// The surface is unmapped when the [`MappedFrame`] drops.
    ///
    /// # Errors
    ///
    /// Returns an error if `stream` belongs to another CUDA context or is being captured, `picture` came from another decoder or an earlier sequence, the context cannot be bound, or NVDEC fails to map the surface.
    pub fn map<'a>(&'a self, picture: &Picture, stream: &'a Stream) -> Result<MappedFrame<'a>> {
        let state = self.state();
        if stream.context() != &state.context {
            return Err(Error::StreamContextMismatch);
        }

        stream.ensure_not_capturing()?;
        let decoder = state.decoder.borrow();
        let (Some(decoder), Some(format)) = (decoder.as_ref(), state.format.get()) else {
            return Err(Error::StalePicture);
        };
        if picture.generation != state.generation.get() {
            return Err(Error::StalePicture);
        }

        state.context.bind()?;
        let mut parameters = sys::CUVIDPROCPARAMS {
            progressive_frame: i32::from(picture.is_progressive),
            second_field: picture.repeat_first_field + 1,
            top_field_first: i32::from(picture.is_top_field_first),
            unpaired_field: i32::from(picture.repeat_first_field < 0),
            output_stream: stream.as_raw().cast(),
            ..Default::default()
        };
        let (mut address, mut pitch) = (0, 0);
        // SAFETY: the decoder is live, the picture's generation matches it, the context is current, and the call writes the surface's address and pitch into the locals.
        unsafe {
            try_ffi!(sys::cuvidMapVideoFrame64(
                decoder.handle,
                picture.index,
                &raw mut address,
                &raw mut pitch,
                &raw mut parameters,
            ))?;
        }
        Ok(MappedFrame {
            decoder: self,
            stream,
            handle: decoder.handle,
            address,
            pitch,
            width: format.display.width,
            height: format.display.height,
            surface_format: format.surface_format()?,
        })
    }

    fn state(&self) -> &State {
        // SAFETY: the state stays allocated until `drop`, and only shared references to it are ever created.
        unsafe { self.state.as_ref() }
    }

    fn parse(
        &mut self,
        packet: &[u8],
        timestamp: i64,
        flags: sys::CUvideopacketflags,
    ) -> Result<()> {
        let state = self.state();
        state.context.bind()?;
        let mut data = sys::CUVIDSOURCEDATAPACKET {
            flags: flags.0.into(),
            payload_size: to_u32(packet.len(), "packet size")?.into(),
            payload: packet.as_ptr(),
            timestamp,
        };
        // SAFETY: the parser is live, the context is current, and `data` points into `packet`, which outlives the call.
        // The callbacks the call runs reach the state only through shared references.
        let status = unsafe { try_ffi!(sys::cuvidParseVideoData(self.parser, &raw mut data)) };
        if let Some(error) = state.error.take() {
            return Err(error);
        }

        status
    }
}

impl Debug for Decoder {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("format", &self.format())
            .finish_non_exhaustive()
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Err(error) = self.state().context.bind() {
            report_cleanup_failure("bind the cuda context to destroy", "nvdec parser", &error);
            return;
        }

        // SAFETY: the parser is live, its context is current, and it is destroyed once, before the state its callbacks reach.
        unsafe {
            if let Err(error) = try_ffi!(sys::cuvidDestroyVideoParser(self.parser)) {
                report_cleanup_failure("destroy", "nvdec parser", &error);
            }
        }

        // SAFETY: `create` leaked this box, no parser reaches it any more, and no reference to it outlives `self`.
        drop(unsafe { Box::from_raw(self.state.as_ptr()) });
    }
}

impl ContextLock {
    fn create(context: &Arc<CudaContext>) -> Result<Self> {
        context.bind()?;
        let mut handle = ptr::null_mut();
        // SAFETY: the call writes the new lock into the local, for the live context.
        unsafe {
            try_ffi!(sys::cuvidCtxLockCreate(&raw mut handle, context.as_raw()))?;
        }

        if handle.is_null() {
            return Err(Error::NullHandle);
        }

        Ok(Self {
            handle,
            context: Arc::clone(context),
        })
    }
}

impl Drop for ContextLock {
    fn drop(&mut self) {
        if let Err(error) = self.context.bind() {
            report_cleanup_failure(
                "bind the cuda context to destroy",
                "nvdec context lock",
                &error,
            );
            return;
        }

        // SAFETY: the lock is live, `State` drops the decoder that used it first, and the lock is destroyed once.
        unsafe {
            if let Err(error) = try_ffi!(sys::cuvidCtxLockDestroy(self.handle)) {
                report_cleanup_failure("destroy", "nvdec context lock", &error);
            }
        }
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        if let Err(error) = self.context.bind() {
            report_cleanup_failure("bind the cuda context to destroy", "nvdec decoder", &error);
            return;
        }

        // SAFETY: the decoder is live, no frame of it is mapped since a `MappedFrame` borrows the `Decoder` that holds it, and it is destroyed once.
        unsafe {
            if let Err(error) = try_ffi!(sys::cuvidDestroyDecoder(self.handle)) {
                report_cleanup_failure("destroy", "nvdec decoder", &error);
            }
        }
    }
}

/// A decoded picture's surface, mapped for reading until it drops.
///
/// The surface holds the displayed area of the picture in its [`SurfaceFormat`], with rows [`pitch`](Self::pitch) bytes apart.
#[derive(Debug)]
pub struct MappedFrame<'a> {
    decoder: &'a Decoder,
    stream: &'a Stream,
    handle: sys::CUvideodecoder,
    address: driver::CUdeviceptr,
    pitch: u32,
    width: u32,
    height: u32,
    surface_format: SurfaceFormat,
}

impl MappedFrame<'_> {
    /// Returns the picture's displayed width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the picture's displayed height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the layout of the surface's planes.
    #[must_use]
    pub const fn surface_format(&self) -> SurfaceFormat {
        self.surface_format
    }

    /// Returns the bytes between the starts of consecutive surface rows.
    #[must_use]
    pub const fn pitch(&self) -> u32 {
        self.pitch
    }

    /// Returns the device address of the surface's first plane, valid until the frame drops.
    ///
    /// Each further plane starts the picture's height, rounded up to even, times [`pitch`](Self::pitch) bytes after the previous one.
    #[must_use]
    pub const fn as_raw(&self) -> driver::CUdeviceptr {
        self.address
    }

    /// Copies the surface's planes to host memory on the frame's stream, and waits for the copy.
    ///
    /// The planes follow one another without padding.
    /// For [`Nv12`](SurfaceFormat::Nv12) and [`P016`](SurfaceFormat::P016), the luma rows come first, then half as many rows, rounded up, of interleaved chroma pairs at the width rounded up to even.
    /// For [`Yuv444`](SurfaceFormat::Yuv444) and [`Yuv444_16Bit`](SurfaceFormat::Yuv444_16Bit), the Y, U, and V planes each take the full height.
    /// Each row holds its width in samples times [`bytes_per_sample`](SurfaceFormat::bytes_per_sample) bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the stream is being captured, the planes' size overflows, or CUDA fails the copy or the wait.
    pub fn copy_to_host(&self) -> Result<Vec<u8>> {
        let planes = self.surface_format.planes(self.width, self.height)?;
        let pitch = to_usize(self.pitch, "pitch")?;
        let base = to_usize(self.address, "surface address")?;
        let mut total = 0;
        for plane in &planes {
            let bytes = checked_mul(plane.row_bytes, plane.rows, "plane bytes")?;
            total = checked_add(total, bytes, "frame bytes")?;
        }

        let mut bytes = vec![0_u8; total];
        self.stream.complete(|| {
            let mut rest = bytes.as_mut_slice();
            for plane in &planes {
                let (destination, tail) =
                    mem::take(&mut rest).split_at_mut(plane.row_bytes * plane.rows);
                let offset = checked_mul(plane.first_row, pitch, "plane offset")?;
                let source =
                    ptr::without_provenance::<u8>(checked_add(base, offset, "plane address")?);
                // SAFETY: the surface stays mapped while `self` lives and holds `plane.rows` rows of `pitch` bytes from `source`, `destination` holds the plane's rows packed, and `complete` waits for the copy on every path.
                unsafe {
                    DeviceMemory::<u8>::copy_2d_async(
                        destination.as_mut_ptr(),
                        plane.row_bytes,
                        source,
                        pitch,
                        plane.row_bytes,
                        plane.rows,
                        MemoryCopyKind::DeviceToHost,
                        self.stream,
                    )?;
                }

                rest = tail;
            }
            Ok::<(), Error>(())
        })?;
        Ok(bytes)
    }
}

impl Drop for MappedFrame<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.decoder.state().context.bind() {
            report_cleanup_failure("bind the cuda context to unmap", "nvdec frame", &error);
            return;
        }

        // SAFETY: the surface was mapped from this live decoder, which cannot be replaced while the frame borrows its owner, and it is unmapped once.
        unsafe {
            if let Err(error) = try_ffi!(sys::cuvidUnmapVideoFrame64(self.handle, self.address)) {
                report_cleanup_failure("unmap", "nvdec frame", &error);
            }
        }
    }
}

fn guarded(user: *mut c_void, name: &'static str, body: impl FnOnce(&State) -> Result<i32>) -> i32 {
    // SAFETY: the parser passes back the state `Decoder::create` gave it, which stays allocated while the parser runs, and only shared references to it are created.
    let state = unsafe { &*user.cast::<State>() };
    // Unwinding must not reach NVDEC, and a callback returns 0 to stop the parse, which then reports the stored error.
    match panic::catch_unwind(AssertUnwindSafe(|| body(state))) {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            state.error.replace(Some(error));
            0
        }
        Err(_) => {
            state
                .error
                .replace(Some(Error::CallbackPanicked { name: name.into() }));
            0
        }
    }
}

unsafe extern "C" fn on_sequence(user: *mut c_void, format: *mut sys::CUVIDEOFORMAT) -> i32 {
    guarded(user, "sequence", |state| {
        // SAFETY: the parser passes a format valid for the call.
        let format = unsafe { &*format };
        let surfaces = state.configure(format)?;
        to_i32(surfaces, "decode surfaces")
    })
}

unsafe extern "C" fn on_decode(user: *mut c_void, picture: *mut sys::CUVIDPICPARAMS) -> i32 {
    guarded(user, "decode", |state| {
        let decoder = state.decoder.borrow();
        let decoder = decoder
            .as_ref()
            .ok_or_else(|| Error::unsupported("a picture before its sequence header"))?;
        // SAFETY: the decoder is live, its context is current during the parse, and the parser's picture parameters are valid for the call.
        unsafe {
            try_ffi!(sys::cuvidDecodePicture(decoder.handle, picture))?;
        }
        Ok(1)
    })
}

unsafe extern "C" fn on_display(user: *mut c_void, info: *mut sys::CUVIDPARSERDISPINFO) -> i32 {
    guarded(user, "display", |state| {
        // The parser signals the end of the stream with no picture.
        if info.is_null() {
            return Ok(1);
        }

        // SAFETY: a non-null display info is valid for the call.
        let info = unsafe { &*info };
        state.displayed.borrow_mut().push_back(Picture {
            index: info.picture_index,
            generation: state.generation.get(),
            timestamp: info.timestamp,
            is_progressive: info.progressive_frame != 0,
            is_top_field_first: info.top_field_first != 0,
            repeat_first_field: info.repeat_first_field,
        });
        Ok(1)
    })
}

impl State {
    fn configure(&self, raw: &sys::CUVIDEOFORMAT) -> Result<u32> {
        let format = SequenceFormat::from_raw(raw)?;
        let surface_format = format.surface_format()?;
        let surfaces = u32::from(format.min_decode_surfaces) + EXTRA_DECODE_SURFACES;
        if self.format.get() == Some(format) && self.decoder.borrow().is_some() {
            return Ok(surfaces);
        }

        let caps = DecoderCaps::query(
            &self.context,
            format.codec,
            format.chroma_format,
            format.bit_depth,
        )?;
        if !caps.is_size_supported(format.coded_width, format.coded_height) {
            return Err(Error::unsupported(format!(
                "{} at {}x{} on this gpu",
                format.codec, format.coded_width, format.coded_height
            )));
        }

        if !caps.output_formats.contains(&surface_format) {
            return Err(Error::unsupported(format!(
                "{surface_format} output of {} on this gpu",
                format.codec
            )));
        }

        self.decoder.replace(None);
        let display = raw.display_area;
        let mut info = sys::CUVIDDECODECREATEINFO {
            ulWidth: format.coded_width.into(),
            ulHeight: format.coded_height.into(),
            ulNumDecodeSurfaces: surfaces.into(),
            CodecType: format.codec.into(),
            ChromaFormat: format.chroma_format.into(),
            ulCreationFlags: sys::cudaVideoCreateFlags::cudaVideoCreate_PreferCUVID
                .0
                .into(),
            bitDepthMinus8: u32::from(format.bit_depth - 8).into(),
            ulMaxWidth: format.coded_width.into(),
            ulMaxHeight: format.coded_height.into(),
            display_area: sys::_CUVIDDECODECREATEINFO__bindgen_ty_1 {
                left: to_i16(display.left, "display left")?,
                top: to_i16(display.top, "display top")?,
                right: to_i16(display.right, "display right")?,
                bottom: to_i16(display.bottom, "display bottom")?,
            },
            OutputFormat: surface_format.into(),
            DeinterlaceMode: if format.is_progressive {
                sys::cudaVideoDeinterlaceMode::cudaVideoDeinterlaceMode_Weave
            } else {
                sys::cudaVideoDeinterlaceMode::cudaVideoDeinterlaceMode_Adaptive
            },
            ulTargetWidth: format.display.width.into(),
            ulTargetHeight: format.display.height.into(),
            ulNumOutputSurfaces: OUTPUT_SURFACES.into(),
            vidLock: self.lock.handle,
            ..Default::default()
        };
        let mut handle = ptr::null_mut();
        // SAFETY: `info` lives through the call and names this state's live context lock, the context is current during the parse, and the call writes the new decoder into the local.
        unsafe {
            try_ffi!(sys::cuvidCreateDecoder(&raw mut handle, &raw mut info))?;
        }

        if handle.is_null() {
            return Err(Error::NullHandle);
        }

        self.decoder.replace(Some(VideoDecoder {
            handle,
            context: Arc::clone(&self.context),
        }));
        self.format.set(Some(format));
        self.generation
            .set(NEXT_GENERATION.fetch_add(1, Ordering::Relaxed));
        Ok(surfaces)
    }
}
