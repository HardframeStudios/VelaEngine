//! A page that draws nothing while nothing on it changes, and what makes it draw again.
//!
//! See [`crate::WebApp::rests`].
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};

/// The loop of a host, whatever its application is.
pub trait Loop {
    /// Draw the next frame, also if the application rests.
    fn wake(&self);
    /// Look at the device and ask the application again whether it rests.
    fn look(&self);
}

/// Has one host draw a frame, from anywhere on the page: a timer, a socket, a promise. Does
/// nothing before the first frame and after the host stopped.
#[derive(Clone, Default)]
pub struct Waker {
    pub host: Rc<RefCell<Option<Weak<dyn Loop>>>>,
}

impl Waker {
    pub fn wake(&self) {
        let host = self.host.borrow().as_ref().and_then(Weak::upgrade);
        if let Some(host) = host {
            host.wake();
        }
    }
}

thread_local! {
    /// Every running host of the page, for what does not know its own.
    pub static HOSTS: RefCell<Vec<Weak<dyn Loop>>> = const { RefCell::new(Vec::new()) };
}

pub fn add_host(host: Weak<dyn Loop>) {
    HOSTS.with_borrow_mut(|hosts| {
        hosts.retain(|host| host.strong_count() > 0);
        hosts.push(host);
    });
}

/// The hosts that still run. A copy, so that a call into one of them may start another.
pub fn hosts() -> Vec<Rc<dyn Loop>> {
    HOSTS.with_borrow(|hosts| hosts.iter().filter_map(Weak::upgrade).collect())
}

/// [`Waker::wake`] for every host of the page. A file that has arrived calls it.
pub fn wake_all() {
    for host in hosts() {
        host.wake();
    }
}

/// [`Loop::look`] for every host of the page. A device that reports something calls it.
pub fn look_all() {
    for host in hosts() {
        host.look();
    }
}
