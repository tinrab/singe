use std::{
    error::Error as StdError,
    fmt::{Display, Formatter, Result as FmtResult},
    io::ErrorKind,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use axum::http::StatusCode;
use reqwest::{
    Client, Url,
    dns::{Addrs, Name, Resolve, Resolving},
    redirect::{Attempt, Policy},
};
use singe_model::processor::{audio::Audio, base64, image::Image, video::VideoDecoder};
use tokio::{fs, net};

use crate::{
    api::chat::ContentPart,
    config::MediaConfig,
    error::{ApiError, ApiResult},
    handler::blocking,
    media::{MAX_PIXELS, decode_image},
};

const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

impl MediaKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Image => "an image",
            Self::Video => "a video",
            Self::Audio => "an audio clip",
        }
    }
}

#[derive(Debug)]
pub enum FetchedPart {
    Text(String),
    Image(Image),
    Video(Vec<u8>),
    Audio(Audio),
}

#[derive(Debug, Clone)]
pub struct MediaFetcher {
    client: Client,
    policy: Arc<MediaConfig>,
}

#[derive(Debug)]
struct RefusedAddress(IpAddr);

impl Display for RefusedAddress {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        write!(formatter, "a host at the private address {}", self.0)
    }
}

impl StdError for RefusedAddress {}

#[derive(Debug)]
struct RefusedHost(String);

impl Display for RefusedHost {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        write!(formatter, "a host {} outside the allowed domains", self.0)
    }
}

impl StdError for RefusedHost {}

struct CheckedResolver {
    policy: Arc<MediaConfig>,
}

impl Resolve for CheckedResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let policy = Arc::clone(&self.policy);
        let host = name.as_str().to_owned();
        Box::pin(async move {
            let addresses = net::lookup_host((host.as_str(), 0))
                .await?
                .collect::<Vec<SocketAddr>>();
            if !policy.allow_private_addresses
                && let Some(address) = addresses.iter().find(|address| !is_public(address.ip()))
            {
                return Err(
                    Box::new(RefusedAddress(address.ip())) as Box<dyn StdError + Send + Sync>
                );
            }
            Ok(Box::new(addresses.into_iter()) as Addrs)
        })
    }
}

impl MediaFetcher {
    pub fn new(policy: MediaConfig) -> ApiResult<Self> {
        let policy = Arc::new(policy);
        let redirects = Arc::clone(&policy);
        let client = Client::builder()
            .no_proxy()
            .dns_resolver(CheckedResolver {
                policy: Arc::clone(&policy),
            })
            .redirect(Policy::custom(move |attempt: Attempt<'_>| {
                if attempt.previous().len() >= MAX_REDIRECTS {
                    return attempt.error(format!("more than {MAX_REDIRECTS} redirects"));
                }
                match checked_url(&redirects, attempt.url()) {
                    Ok(()) => attempt.follow(),
                    Err(error) => attempt.error(error),
                }
            }))
            .build()
            .map_err(|error| {
                ApiError::internal(format!("failed to build an http client: {error}"))
            })?;
        Ok(Self { client, policy })
    }

    #[must_use]
    pub fn video_decoder(&self) -> VideoDecoder {
        self.policy.video_decoder
    }

    pub async fn fetch(&self, url: &str, kind: MediaKind) -> ApiResult<Vec<u8>> {
        if let Some(data) = url.strip_prefix("data:") {
            return data_url(data);
        }

        let parsed = Url::parse(url)
            .map_err(|error| ApiError::invalid(format!("a malformed media url: {error}")))?;
        match parsed.scheme() {
            "http" | "https" => self.remote(parsed, kind).await,
            "file" => self.local(&parsed).await,
            other => Err(ApiError::invalid(format!(
                "a media url of the scheme {other}, rather than http, https, file, or data"
            ))),
        }
    }

    pub async fn part(&self, part: &ContentPart) -> ApiResult<FetchedPart> {
        match part {
            ContentPart::Text { text } => Ok(FetchedPart::Text(text.clone())),
            ContentPart::ImageUrl { image_url } => {
                let bytes = self.fetch(&image_url.url, MediaKind::Image).await?;
                Ok(FetchedPart::Image(
                    blocking(move || decode_image(&bytes, MAX_PIXELS)).await?,
                ))
            }
            ContentPart::VideoUrl { video_url } => Ok(FetchedPart::Video(
                self.fetch(&video_url.url, MediaKind::Video).await?,
            )),
            ContentPart::AudioUrl { audio_url } => {
                let bytes = self.fetch(&audio_url.url, MediaKind::Audio).await?;
                Ok(FetchedPart::Audio(decoded_audio(bytes).await?))
            }
            ContentPart::InputAudio { input_audio } => {
                let bytes = base64::decode(&input_audio.data)
                    .ok_or_else(|| ApiError::invalid("input audio whose base64 does not decode"))?;
                Ok(FetchedPart::Audio(decoded_audio(bytes).await?))
            }
        }
    }

    async fn remote(&self, url: Url, kind: MediaKind) -> ApiResult<Vec<u8>> {
        checked_url(&self.policy, &url).map_err(|error| ApiError::invalid(error.to_string()))?;
        let timeout = self.policy.timeout(kind);
        let sent = self.client.get(url).timeout(timeout).send().await;
        let mut response = sent.map_err(|error| request_error(&error, kind))?;
        let status = response.status();
        if !status.is_success() {
            return Err(ApiError::new(
                StatusCode::BAD_GATEWAY,
                format!("{} whose host answered {status}", kind.name()),
            ));
        }

        let limit = self.policy.max_size;
        if response
            .content_length()
            .is_some_and(|length| length > limit as u64)
        {
            return Err(too_large(kind, limit));
        }

        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| request_error(&error, kind))?
        {
            if body.len() + chunk.len() > limit {
                return Err(too_large(kind, limit));
            }

            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }

    async fn local(&self, url: &Url) -> ApiResult<Vec<u8>> {
        let Some(allowed) = &self.policy.allowed_local_path else {
            return Err(ApiError::invalid(
                "a file url, which the server's media policy does not allow",
            ));
        };
        let path = url
            .to_file_path()
            .map_err(|()| ApiError::invalid("a file url without a local path"))?;
        let resolved = canonical(&path).await?;
        let root = canonical(allowed).await?;
        if !resolved.starts_with(&root) {
            return Err(ApiError::invalid(
                "a file outside the directory the media policy allows",
            ));
        }

        let metadata = fs::metadata(&resolved)
            .await
            .map_err(|error| ApiError::invalid(format!("a file that cannot be read: {error}")))?;
        if metadata.len() > self.policy.max_size as u64 {
            return Err(ApiError::too_large(format!(
                "a file of more than {} bytes",
                self.policy.max_size
            )));
        }
        fs::read(&resolved)
            .await
            .map_err(|error| ApiError::invalid(format!("a file that cannot be read: {error}")))
    }
}

async fn decoded_audio(bytes: Vec<u8>) -> ApiResult<Audio> {
    blocking(move || {
        Audio::decode(&bytes).map_err(|error| ApiError::unsupported_media(error.to_string()))
    })
    .await
}

async fn canonical(path: &Path) -> ApiResult<PathBuf> {
    fs::canonicalize(path).await.map_err(|error| {
        if error.kind() == ErrorKind::NotFound {
            ApiError::invalid("a file url to a missing file")
        } else {
            ApiError::invalid(format!("a file that cannot be read: {error}"))
        }
    })
}

fn too_large(kind: MediaKind, limit: usize) -> ApiError {
    ApiError::too_large(format!("{} of more than {limit} bytes", kind.name()))
}

fn request_error(error: &reqwest::Error, kind: MediaKind) -> ApiError {
    let mut source: Option<&(dyn StdError + 'static)> = Some(error);
    while let Some(current) = source {
        if current.is::<RefusedAddress>() || current.is::<RefusedHost>() {
            return ApiError::invalid(current.to_string());
        }

        source = current.source();
    }

    if error.is_timeout() {
        return ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            format!("{} whose fetch timed out", kind.name()),
        );
    }

    ApiError::new(
        StatusCode::BAD_GATEWAY,
        format!("{} whose fetch failed: {error}", kind.name()),
    )
}

fn checked_url(policy: &MediaConfig, url: &Url) -> Result<(), Box<dyn StdError + Send + Sync>> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!("a redirect to the scheme {}", url.scheme()).into());
    }

    let Some(host) = url.host_str() else {
        return Err("a media url without a host".into());
    };
    let name = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    // A literal address skips the resolver, so it is checked here.
    if let Ok(address) = name.parse::<IpAddr>() {
        check_address(policy, address)?;
    }

    let allowed = policy.allowed_domains.is_empty()
        || policy.allowed_domains.iter().any(|domain| {
            let domain = domain.trim_start_matches('.').to_ascii_lowercase();
            name == domain || name.ends_with(&format!(".{domain}"))
        });
    if allowed {
        Ok(())
    } else {
        Err(Box::new(RefusedHost(name)))
    }
}

fn check_address(
    policy: &MediaConfig,
    address: IpAddr,
) -> Result<(), Box<dyn StdError + Send + Sync>> {
    if policy.allow_private_addresses || is_public(address) {
        Ok(())
    } else {
        Err(Box::new(RefusedAddress(address)))
    }
}

fn is_public(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => is_public_v4(address),
        IpAddr::V6(address) => address
            .to_ipv4_mapped()
            .map_or_else(|| is_public_v6(address), is_public_v4),
    }
}

fn is_public_v4(address: Ipv4Addr) -> bool {
    let [first, second, ..] = address.octets();
    // 0.0.0.0/8 is "this network", and 100.64.0.0/10 is carrier-grade NAT's shared space.
    let is_reserved = first == 0 || (first == 100 && (64..128).contains(&second));
    !(address.is_loopback()
        || address.is_private()
        || address.is_link_local()
        || address.is_multicast()
        || address.is_broadcast()
        || address.is_unspecified()
        || is_reserved)
}

fn is_public_v6(address: Ipv6Addr) -> bool {
    let first = address.segments()[0];
    let is_unique_local = first & 0xfe00 == 0xfc00;
    let is_link_local = first & 0xffc0 == 0xfe80;
    !(address.is_loopback()
        || address.is_unspecified()
        || address.is_multicast()
        || is_unique_local
        || is_link_local)
}

fn data_url(data: &str) -> ApiResult<Vec<u8>> {
    let (header, payload) = data
        .split_once(',')
        .ok_or_else(|| ApiError::invalid("a data url without a comma"))?;
    if header.ends_with(";base64") {
        base64::decode(payload)
            .ok_or_else(|| ApiError::invalid("a data url whose base64 does not decode"))
    } else {
        Ok(payload.as_bytes().to_vec())
    }
}

impl MediaConfig {
    fn timeout(&self, kind: MediaKind) -> Duration {
        Duration::from_secs(match kind {
            MediaKind::Image => self.image_timeout_seconds,
            MediaKind::Video => self.video_timeout_seconds,
            MediaKind::Audio => self.audio_timeout_seconds,
        })
    }
}
