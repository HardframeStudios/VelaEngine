//! Files over the network. A [`Loading`] starts at the call and can be awaited while the
//! application opens, or asked once per frame while it runs.
//!
//! ```ignore
//! // Both download at the same time.
//! let (floor, sky) = (fetch::asset("floor.vela"), fetch::asset("sky.vela"));
//! let (floor, sky) = (floor.await?, sky.await?);
//!
//! // In `update`: nothing waits, and a failure arrives as a value.
//! match self.upstairs.as_mut().and_then(Loading::take) {
//!     Some(Ok(asset)) => self.show(asset),
//!     Some(Err(error)) => self.say(error),
//!     None => {}
//! }
//! ```
use crate::{Result, WebError, dom, error::js_text};
use js_sys::{Reflect, Uint8Array};
use std::{
    cell::{Cell, RefCell},
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, Waker},
};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{AbortController, ReadableStreamDefaultReader, RequestInit, Response, ResponseType};

/// Bytes of the file so far. `total` is missing when the server does not name it, or
/// compresses the transfer: then it counts other bytes than the ones that arrive. Who knows
/// the length says it: [`Loading::sized`].
///
/// From another origin nothing tells a compressed transfer before more bytes arrive than it has.
/// `total` goes missing then, and is never less than `received`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Progress {
    pub received: usize,
    pub total: Option<usize>,
}

impl Progress {
    /// From 0 to 1.
    pub fn fraction(self) -> Option<f32> {
        let total = self.total.filter(|total| *total > 0)?;
        Some((self.received as f32 / total as f32).min(1.))
    }
}

/// Where a transfer and its [`Loading`] meet.
pub struct Slot<T> {
    pub result: RefCell<Option<Result<T>>>,
    pub progress: Rc<Cell<Progress>>,
    pub waker: Cell<Option<Waker>>,
}

/// A file on its way. Dropping it cancels the transfer.
pub struct Loading<T> {
    pub url: String,
    pub slot: Rc<Slot<T>>,
    pub abort: Option<AbortController>,
}

impl<T: 'static> Loading<T> {
    /// Download `url` and turn it into `T`.
    pub fn new(url: &str, decode: impl FnOnce(Vec<u8>) -> Result<T> + 'static) -> Self {
        Self::sized(url, None, decode)
    }

    /// [`Self::new`] of a file that has `length` bytes, unpacked. A compressed transfer does
    /// not name them: without a length its buffer grows by doubling, and the memory of a
    /// WebAssembly program never shrinks again. A wrong length costs only that growth.
    pub fn sized(
        url: &str,
        length: Option<usize>,
        decode: impl FnOnce(Vec<u8>) -> Result<T> + 'static,
    ) -> Self {
        let abort = AbortController::new().ok();
        let slot = Rc::new(Slot {
            result: RefCell::new(None),
            progress: Rc::default(),
            waker: Cell::new(None),
        });
        let (sent, asked, signal) = (Rc::downgrade(&slot), url.to_owned(), abort.clone());
        let progress = Rc::clone(&slot.progress);
        spawn_local(async move {
            let bytes = download(&asked, signal.as_ref(), &progress, length).await;
            // Nobody waits for it any more, so do not decode it either.
            let Some(slot) = sent.upgrade() else { return };
            slot.result.replace(Some(bytes.and_then(decode)));
            if let Some(waker) = slot.waker.take() {
                waker.wake();
            }
        });
        Self {
            url: url.to_owned(),
            slot,
            abort,
        }
    }

    /// The outcome, once: `None` before the end and after it was taken.
    pub fn take(&mut self) -> Option<Result<T>> {
        self.slot.result.take()
    }

    pub fn is_ready(&self) -> bool {
        self.slot.result.borrow().is_some()
    }

    pub fn progress(&self) -> Progress {
        self.slot.progress.get()
    }
}

impl<T: 'static> Future for Loading<T> {
    type Output = Result<T>;
    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        match self.take() {
            Some(result) => Poll::Ready(result),
            None => {
                self.slot.waker.set(Some(context.waker().clone()));
                Poll::Pending
            }
        }
    }
}

impl<T> Drop for Loading<T> {
    fn drop(&mut self) {
        // Does nothing to a transfer that has ended.
        if let Some(abort) = &self.abort {
            abort.abort();
        }
    }
}

/// The bytes of a file.
pub fn bytes(url: &str) -> Loading<Vec<u8>> {
    Loading::new(url, Ok)
}

/// [`bytes`] of a file whose unpacked length is known: [`Loading::sized`].
pub fn bytes_sized(url: &str, length: usize) -> Loading<Vec<u8>> {
    Loading::sized(url, Some(length), Ok)
}

/// A `.vela` file. The asset owns its bytes, and they are freed with it.
#[cfg(feature = "asset")]
pub fn asset(url: &str) -> Loading<vela::asset::cache::CachedAsset> {
    asset_with(url, Rc::default())
}

/// [`asset`], sharing equal textures and meshes with the other files of `cache`.
#[cfg(feature = "asset")]
pub fn asset_with(
    url: &str,
    cache: Rc<vela::asset::cache::ResourceCache>,
) -> Loading<vela::asset::cache::CachedAsset> {
    let named = url.to_owned();
    Loading::new(url, move |bytes| {
        cache
            .decode(bytes)
            .map_err(|error| WebError::Asset { url: named, error })
    })
}

/// Parse a server-declared `Content-Length` when the response body is uncompressed
/// (`Content-Encoding` absent or `identity`).
pub fn expected_content_length(
    content_length: Option<&str>,
    content_encoding: Option<&str>,
) -> Option<usize> {
    let uncompressed =
        content_encoding.is_none_or(|encoding| encoding.trim().eq_ignore_ascii_case("identity"));
    uncompressed
        .then(|| content_length.and_then(|value| value.trim().parse().ok()))
        .flatten()
}

/// Reject truncated or mismatched uncompressed downloads when `Content-Length` was declared.
pub fn validate_downloaded_len(url: &str, received: usize, expected: Option<usize>) -> Result<()> {
    if let Some(expected) = expected
        && received != expected
    {
        return Err(WebError::Network {
            url: url.to_owned(),
            message: format!("incomplete transfer: received {received} of {expected} bytes"),
        });
    }
    Ok(())
}

/// Fetch `url` whole and count what arrives in `progress`. `length`: its bytes, for a transfer
/// that does not name them.
pub async fn download(
    url: &str,
    abort: Option<&AbortController>,
    progress: &Cell<Progress>,
    length: Option<usize>,
) -> Result<Vec<u8>> {
    let network = |error: JsValue| WebError::Network {
        url: url.to_owned(),
        message: js_text(&error),
    };
    let options = RequestInit::new();
    if let Some(abort) = abort {
        options.set_signal(Some(&abort.signal()));
    }
    let response: Response = JsFuture::from(dom::window()?.fetch_with_str_and_init(url, &options))
        .await
        .map_err(network)?
        .unchecked_into();
    if !response.ok() {
        return Err(WebError::Http {
            url: url.to_owned(),
            status: response.status(),
        });
    }
    let header = |name| response.headers().get(name).ok().flatten();
    let encoding = header("content-encoding");
    let expected_len =
        expected_content_length(header("content-length").as_deref(), encoding.as_deref());
    // Another origin shows its `Content-Length` but hides its `Content-Encoding`: the length may
    // be that of a packed file, and says nothing of the bytes that arrive. The browser itself
    // fails a transfer that ends early.
    let maybe_packed = response.type_() == ResponseType::Cors && encoding.is_none();
    let checked = expected_len.filter(|_| !maybe_packed);
    let mut total = checked.or(length).or(expected_len);
    progress.set(Progress { received: 0, total });
    let Some(body) = response.body() else {
        validate_downloaded_len(url, 0, checked)?;
        return Ok(Vec::new());
    };
    let reader: ReadableStreamDefaultReader = body.get_reader().unchecked_into();
    let mut bytes = Vec::new();
    // The length is only what the server claims.
    bytes
        .try_reserve_exact(total.unwrap_or(0))
        .map_err(|error| WebError::Network {
            url: url.to_owned(),
            message: error.to_string(),
        })?;
    loop {
        let read = JsFuture::from(reader.read()).await.map_err(network)?;
        let field = |name: &str| Reflect::get(&read, &name.into()).map_err(network);
        if field("done")?.is_truthy() {
            validate_downloaded_len(url, bytes.len(), checked)?;
            // What asks how much of a file it uses goes by the capacity.
            bytes.shrink_to_fit();
            return Ok(bytes);
        }
        let chunk: Uint8Array = field("value")?.unchecked_into();
        let length = chunk.length() as usize;
        bytes.reserve(length);
        chunk.copy_to_uninit(&mut bytes.spare_capacity_mut()[..length]);
        // SAFETY: `reserve` made room for `length` more bytes, and `copy_to_uninit` has
        // just written every one of them. It throws if the lengths differ.
        unsafe { bytes.set_len(bytes.len() + length) };
        total = total.filter(|total| !maybe_packed || bytes.len() <= *total);
        progress.set(Progress {
            received: bytes.len(),
            total,
        });
    }
}
