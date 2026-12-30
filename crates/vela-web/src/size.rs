//! How many pixels a canvas really covers.
use crate::{
    Result, WebError,
    dom::{self, Listener},
    rest::Waker,
};
use js_sys::{Array, Function, Reflect};
use std::{cell::Cell, rc::Rc};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{
    HtmlCanvasElement, ResizeObserver, ResizeObserverBoxOptions, ResizeObserverEntry,
    ResizeObserverOptions, ResizeObserverSize,
};

/// The size the page gives the canvas.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Layout {
    /// In CSS pixels.
    pub css: [f64; 2],
    /// In pixels of the screen, exactly, where the browser tells (Safari does not).
    pub device: Option<[f64; 2]>,
}

/// A canvas that starts and ends inside a pixel can cover one more or one less.
pub const ROUNDING: f64 = 1.;

/// Around the pixel ratio, for a browser that rounds it in a media query.
pub const RATIO_MARGIN: f64 = 0.001;

impl Layout {
    /// The size to draw at, and the pixels drawn per CSS pixel. At most `max_ratio` of
    /// them, and no side above `max_side`. A hidden or collapsed canvas has size zero.
    pub fn pixels(self, device_ratio: f64, max_ratio: f32, max_side: u32) -> ([u32; 2], f32) {
        let [width, height] = self.css;
        // `!(a > 0)` also catches what is not a number.
        if !(width > 0. && height > 0.) {
            return ([0; 2], 0.);
        }
        let expected = self.css.map(|side| side * device_ratio);
        // The exact size only settles how the browser rounds. While DevTools plays another
        // screen it stays that of the real one.
        let full = self
            .device
            .filter(|exact| {
                let mut sides = exact.iter().zip(expected);
                sides.all(|(exact, expected)| (exact - expected).abs() <= ROUNDING)
            })
            .unwrap_or(expected);
        let ratio = full[0] / width;
        let largest = full[0].max(full[1]);
        let scale = (f64::from(max_ratio) / ratio)
            .min(f64::from(max_side) / largest)
            .min(1.);
        let size = full.map(|side| ((side * scale).round() as u32).clamp(1, max_side));
        (size, (ratio * scale) as f32)
    }
}

/// Follows the size of a canvas without asking the page for its layout every frame.
pub struct CanvasSize {
    pub canvas: HtmlCanvasElement,
    pub layout: Rc<Cell<Layout>>,
    pub observer: ResizeObserver,
    pub changed: Closure<dyn FnMut(Array)>,
    /// Has the host draw at the new size.
    pub waker: Waker,
    /// The pixel ratio that is watched, see [`Self::watch_ratio`].
    pub ratio: Option<(f64, Listener)>,
}

impl CanvasSize {
    pub fn observe(canvas: &HtmlCanvasElement) -> Result<Self> {
        pin_size(canvas)?;
        let layout = Rc::new(Cell::new(Layout {
            css: [canvas.client_width(), canvas.client_height()].map(f64::from),
            device: None,
        }));
        let waker = Waker::default();
        let (seen, wakes) = (Rc::clone(&layout), waker.clone());
        let changed = Closure::<dyn FnMut(Array)>::new(move |entries: Array| {
            // Only the last entry still holds.
            let entry: ResizeObserverEntry = entries.get(entries.length() - 1).unchecked_into();
            seen.set(measure(&entry));
            wakes.wake();
        });
        let observer =
            ResizeObserver::new(changed.as_ref().unchecked_ref()).map_err(WebError::js)?;
        let options = ResizeObserverOptions::new();
        options.set_box(ResizeObserverBoxOptions::DevicePixelContentBox);
        // A browser throws on a box it does not know. The bindings do not catch that, a
        // plain call does.
        let exact = Reflect::get(&observer, &"observe".into())
            .and_then(|observe| observe.dyn_into::<Function>())
            .and_then(|observe| observe.call2(&observer, canvas, &options));
        if exact.is_err() {
            observer.observe(canvas);
        }
        Ok(Self {
            canvas: canvas.clone(),
            layout,
            observer,
            changed,
            waker,
            ratio: None,
        })
    }

    /// See [`Layout::pixels`].
    pub fn pixels(&self, max_ratio: f32, max_side: u32) -> Result<([u32; 2], f32)> {
        let ratio = dom::window()?.device_pixel_ratio();
        Ok(self.layout.get().pixels(ratio, max_ratio, max_side))
    }

    /// Wake the host when the window gets another pixel ratio: zoom, or another screen. Where
    /// a browser does not measure in pixels of the screen, the observer misses that. A media
    /// query names one ratio, so this is due again after each change.
    pub fn watch_ratio(&mut self) -> Result<()> {
        let window = dom::window()?;
        let ratio = window.device_pixel_ratio();
        if self
            .ratio
            .as_ref()
            .is_some_and(|(watched, _)| *watched == ratio)
        {
            return Ok(());
        }
        let [least, most] = [1. - RATIO_MARGIN, 1. + RATIO_MARGIN].map(|share| ratio * share);
        let query = format!("(min-resolution: {least}dppx) and (max-resolution: {most}dppx)");
        if let Some(query) = window.match_media(&query).map_err(WebError::js)? {
            let waker = self.waker.clone();
            let listener = Listener::new(&query, "change", move |_: web_sys::Event| waker.wake())?;
            self.ratio = Some((ratio, listener));
        }
        Ok(())
    }
}

impl Drop for CanvasSize {
    fn drop(&mut self) {
        self.observer.disconnect();
    }
}

pub fn measure(entry: &ResizeObserverEntry) -> Layout {
    let rect = entry.content_rect();
    let device = Reflect::get(entry, &"devicePixelContentBoxSize".into())
        .ok()
        .and_then(|sizes| sizes.dyn_into::<Array>().ok())
        .map(|sizes| sizes.get(0))
        .filter(JsValue::is_object)
        .map(|size| {
            let size: ResizeObserverSize = size.unchecked_into();
            [size.inline_size(), size.block_size()]
        });
    Layout {
        css: [rect.width(), rect.height()],
        device,
    }
}

/// Without a size from CSS a canvas is as large as the picture in it: it would grow by the
/// pixel ratio with every resize, for ever. Give such a side the size it has now.
pub fn pin_size(canvas: &HtmlCanvasElement) -> Result<()> {
    let (width, height) = (canvas.width(), canvas.height());
    let before = [canvas.client_width(), canvas.client_height()];
    canvas.set_width(width + 1);
    canvas.set_height(height + 1);
    let after = [canvas.client_width(), canvas.client_height()];
    canvas.set_width(width);
    canvas.set_height(height);
    for ((name, before), after) in ["width", "height"].into_iter().zip(before).zip(after) {
        if before != after {
            canvas
                .style()
                .set_property(name, &format!("{before}px"))
                .map_err(WebError::js)?;
        }
    }
    Ok(())
}
